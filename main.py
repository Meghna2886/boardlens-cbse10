#!/usr/bin/env python3
"""Command-line entry point for BoardLens CBSE-10.

Usage:
  # 1. Run deterministic offline demo over synthetic mocks (no API key required)
  python3 main.py --demo

  # 2. Transcribe scanned PDF or image answer sheets via v1 Gemini Vision OCR
  python3 main.py --ocr-only private_mocks/page1.jpg private_mocks/page2.jpg

  # 3. Run the live Google ADK multi-agent runner (requires google-adk + API key)
  python3 main.py --prompt "Evaluate data/sample_mocks/mock_01_science_synthetic.json"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from typing import Any

from boardlens_agent.config import get_gemini_api_key, get_settings
from boardlens_agent.observability import configure_logging
from boardlens_agent.tools.coaching import (
    fetch_cross_mock_trends,
    generate_parent_coaching_brief,
    persist_mock_attempt,
)
from boardlens_agent.tools.evaluation import (
    apply_error_carried_over,
    audit_cover_grid_and_totals,
    validate_and_score_question,
)
from boardlens_agent.tools.ocr_intake import (
    load_structured_mock_paper,
    review_low_confidence_ocr,
    run_media_transcription,
)

REPO_ROOT = Path(__file__).resolve().parent


def _evaluate_synthetic_fixture(
    fixture_path: Path, db_path: Path
) -> dict[str, Any]:
  """Runs deterministic CBSE scoring, AHE audit, persistence, and coaching."""
  loaded = load_structured_mock_paper(str(fixture_path))
  if loaded["status"] != "ok":
    raise RuntimeError(f"Failed to load {fixture_path}: {loaded}")

  payload = loaded["payload"]
  mode = payload["mode"]
  evaluations: list[dict[str, Any]] = []
  expected_qnums: list[str] = []

  for q in payload["questions"]:
    expected_qnums.append(q["question_number"])
    steps = q["demo_steps"]
    if "demo_eco" in q:
      eco_res = apply_error_carried_over(
          steps=steps,
          first_error_step_id=q["demo_eco"]["first_error_step_id"],
          downstream_logically_correct_step_ids=q["demo_eco"][
              "downstream_logically_correct_step_ids"
          ],
      )
      if eco_res["status"] != "ok":
        raise RuntimeError(f"E.C.O. failed on Q{q['question_number']}: {eco_res}")
      steps = eco_res["steps"]

    scored = validate_and_score_question(
        question_number=q["question_number"],
        max_marks=q["max_marks"],
        steps=steps,
        section=q.get("section", ""),
        topic=q.get("topic", ""),
        mode=mode,
        human_evaluator_marks=q.get("human_evaluator_marks"),
    )
    if scored["status"] != "ok":
      raise RuntimeError(
          f"Validation failed on Q{q['question_number']}: {scored}"
      )
    evaluations.append(scored["evaluation"])

  audited = audit_cover_grid_and_totals(
      student_alias=payload["student_alias"],
      subject=payload["subject"],
      paper_id=payload["paper_id"],
      mode=mode,
      evaluations=evaluations,
      expected_question_numbers=expected_qnums,
      cover_grid_section_totals=payload.get("cover_grid_section_totals"),
      cover_grid_grand_total=payload.get("cover_grid_grand_total"),
  )
  if audited["status"] != "ok":
    raise RuntimeError(f"AHE audit failed: {audited}")

  report = audited["report"]
  save_res = persist_mock_attempt(
      report=report,
      db_path=db_path,
      require_confirmation=False,
  )
  if save_res["status"] != "ok" and save_res["status"] != "saved":
    raise RuntimeError(f"Save failed: {save_res}")

  trends_res = fetch_cross_mock_trends(
      student_alias=payload["student_alias"],
      subject=payload["subject"],
      db_path=db_path,
  )
  brief_res = generate_parent_coaching_brief(
      report=report,
      trends=trends_res["trends"],
  )
  return {
      "report": report,
      "save": save_res,
      "trends": trends_res["trends"],
      "consolidated_memory": trends_res["consolidated_memory"],
      "brief": brief_res["markdown_brief"],
  }


def run_demo(db_path: Path) -> int:
  """Executes the two-paper offline demo plus a simulated OCR HITL check."""
  mock_01 = REPO_ROOT / "data" / "sample_mocks" / "mock_01_science_synthetic.json"
  mock_02 = (
      REPO_ROOT
      / "data"
      / "sample_mocks"
      / "mock_02_science_audit_synthetic.json"
  )

  print("=" * 72)
  print("BoardLens CBSE-10 — Deterministic Offline Demo (100% Synthetic Data)")
  print("=" * 72)

  res_1 = _evaluate_synthetic_fixture(mock_01, db_path)
  print(f"\n[1/2] Home Mock Complete (memory: {res_1['save']['memory_consolidation']})")
  print(res_1["brief"])

  res_2 = _evaluate_synthetic_fixture(mock_02, db_path)
  print("\n" + "-" * 72)
  print(f"[2/2] Teacher Audit Complete (memory: {res_2['save']['memory_consolidation']})")
  print(res_2["brief"])

  if res_2["report"]["cover_grid_discrepancies"]:
    print("\nCover-Grid Discrepancies Caught by AHE Auditor:")
    for item in res_2["report"]["cover_grid_discrepancies"]:
      print(f"  - {item}")

  mem = res_2["consolidated_memory"]
  if mem:
    print("\nConsolidated Longitudinal Memory:")
    print(f"  {mem['summary_text']}")

  hitl_preview = review_low_confidence_ocr([
      {
          "question_number": "7",
          "ocr_confidence": 0.64,
          "ambiguity_reason": "Handwritten digit '2.0' vs '2.4' slightly smudged.",
          "transcribed_text": "Rp = 2.0 ohm",
      }
  ])
  print("\nSimulated v1 OCR HITL Gate (no ToolContext attached):")
  print(f"  status={hitl_preview['status']} | {hitl_preview['message']}")
  print("=" * 72)
  return 0


def run_ocr_only(args: argparse.Namespace) -> int:
  """Runs v1 Gemini Vision OCR directly on one or more PDF/image files."""
  result = run_media_transcription(
      file_paths=args.ocr_only,
      mode=args.mode,
      subject=args.subject,
      paper_id=args.paper_id,
      student_alias=args.student_alias,
      section_filter=args.section,
      page_range=args.page_range,
      escalate_low_confidence=not args.no_escalate,
  )
  print(json.dumps(result, indent=2))
  return 0 if result["status"] == "ok" else 1


async def run_live_agent(prompt: str, user_id: str, session_id: str) -> int:
  """Executes the Google ADK `app` with persistent SQLite session storage."""
  try:
    from google.adk.runners import Runner  # pylint: disable=import-outside-toplevel
    from google.adk.sessions import DatabaseSessionService  # pylint: disable=import-outside-toplevel
    from google.genai import types  # pylint: disable=import-outside-toplevel
    from boardlens_agent.agent import app  # pylint: disable=import-outside-toplevel
  except ImportError as exc:
    print(
        f"Live agent mode requires Google ADK dependencies ({exc}).\n"
        "Install with: pip install -r requirements.txt\n"
        "Or run the offline demo: python3 main.py --demo",
        file=sys.stderr,
    )
    return 1

  settings = get_settings()
  if not settings.use_vertexai:
    api_key = get_gemini_api_key(settings)
    if not api_key:
      print(
          "GEMINI_API_KEY is not set (and Vertex AI is disabled). "
          "Copy .env.example to .env and add your key, or set "
          "BOARDLENS_GEMINI_SECRET_ID with GOOGLE_CLOUD_PROJECT.",
          file=sys.stderr,
      )
      return 1
    os.environ["GEMINI_API_KEY"] = api_key

  session_service = DatabaseSessionService(db_url=settings.session_db_url)
  existing = await session_service.get_session(
      app_name=app.name, user_id=user_id, session_id=session_id
  )
  if existing is None:
    await session_service.create_session(
        app_name=app.name, user_id=user_id, session_id=session_id
    )

  runner = Runner(app=app, session_service=session_service)
  content = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])

  async for event in runner.run_async(
      user_id=user_id, session_id=session_id, new_message=content
  ):
    if event.content and event.content.parts:
      for part in event.content.parts:
        text = getattr(part, "text", None)
        if text:
          print(text)
  return 0


def build_parser() -> argparse.ArgumentParser:
  """Creates the CLI argument parser."""
  parser = argparse.ArgumentParser(
      prog="boardlens",
      description="BoardLens CBSE-10 — Mock-paper evaluator & parent coach.",
  )
  parser.add_argument(
      "--demo",
      action="store_true",
      help="Run deterministic offline demo over the two synthetic Science mocks.",
  )
  parser.add_argument(
      "--db-path",
      default=None,
      help="Override SQLite mock-history DB path for --demo.",
  )
  parser.add_argument(
      "--ocr-only",
      nargs="+",
      metavar="FILE",
      help="Transcribe one or more PDF/PNG/JPG/WEBP answer sheets and print JSON.",
  )
  parser.add_argument(
      "--mode",
      choices=["home_mock", "teacher_audit"],
      default="home_mock",
      help="Evaluation mode for --ocr-only (default: home_mock).",
  )
  parser.add_argument("--subject", default="Science")
  parser.add_argument("--paper-id", default="mock_01")
  parser.add_argument("--student-alias", default="student_demo_01")
  parser.add_argument("--section", default="")
  parser.add_argument("--page-range", default="")
  parser.add_argument(
      "--no-escalate",
      action="store_true",
      help="Disable automatic Flash -> Pro OCR escalation on low confidence.",
  )
  parser.add_argument(
      "--prompt",
      default=None,
      help="Single prompt to run through the live Google ADK agent.",
  )
  parser.add_argument("--user-id", default="parent_demo")
  parser.add_argument("--session-id", default="session_demo_01")
  parser.add_argument(
      "--log-level",
      default=None,
      help="Override structured JSON log level (e.g., WARNING, INFO, DEBUG).",
  )
  return parser


def main(argv: list[str] | None = None) -> int:
  parser = build_parser()
  args = parser.parse_args(argv)
  settings = get_settings()
  configure_logging(args.log_level or ("WARNING" if args.demo else settings.log_level))

  if args.demo:
    db_path = Path(args.db_path) if args.db_path else settings.history_db_path
    return run_demo(db_path)

  if args.ocr_only:
    return run_ocr_only(args)

  if args.prompt:
    return asyncio.run(
        run_live_agent(args.prompt, args.user_id, args.session_id)
    )

  parser.print_help()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
