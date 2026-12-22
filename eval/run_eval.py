#!/usr/bin/env python3
"""Automated deterministic evaluation harness for BoardLens CBSE-10.

Runs against `eval/golden_dataset.json` plus the two synthetic mock papers to
verify rounding, E.C.O., bias detection, AHE triggers, OCR chunk stitching,
low-confidence HITL flagging, and PII redaction without requiring live API keys.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from boardlens_agent.config import Settings  # noqa: E402
from boardlens_agent.observability import configure_logging, redact_pii  # noqa: E402
from boardlens_agent.schemas import (  # noqa: E402
    ExtractedAnswer,
    ExtractedAnswerSheet,
)
from boardlens_agent.tools.evaluation import (  # noqa: E402
    apply_error_carried_over,
    audit_cover_grid_and_totals,
    cbse_round_total,
    classify_evaluator_bias,
    validate_and_score_question,
)
from boardlens_agent.tools.ocr_intake import (  # noqa: E402
    parse_page_range,
    run_media_transcription,
)
from main import _evaluate_synthetic_fixture  # noqa: E402


@dataclass
class EvalResult:
  case_id: str
  passed: bool
  detail: str


def run_suite() -> list[EvalResult]:
  configure_logging("ERROR")
  golden_path = REPO_ROOT / "eval" / "golden_dataset.json"
  golden = json.loads(golden_path.read_text(encoding="utf-8"))
  results: list[EvalResult] = []

  for case in golden["rounding_cases"]:
    got = cbse_round_total(case["raw"])
    ok = got == case["expected"]
    results.append(EvalResult(case["id"], ok, f"got={got}, expected={case['expected']}"))

  for case in golden["bias_cases"]:
    flag, _ = classify_evaluator_bias(case["audited"], case["human"])
    ok = flag == case["expected_flag"]
    results.append(EvalResult(case["id"], ok, f"got={flag}, expected={case['expected_flag']}"))

  for case in golden["ahe_threshold_cases"]:
    scored = validate_and_score_question(
        question_number="1",
        max_marks=case["max"],
        steps=[{
            "step_id": "s1",
            "description": "Synthetic total",
            "max_marks": case["max"],
            "awarded_marks": case["awarded"],
            "is_correct": case["awarded"] == case["max"],
            "error_bucket": "none" if case["awarded"] == case["max"] else "concept_or_graph_error",
        }],
        section="A",
    )
    audit = audit_cover_grid_and_totals(
        student_alias="student_demo_01",
        subject="Science",
        paper_id=case["id"],
        mode="home_mock",
        evaluations=[scored["evaluation"]],
    )
    report = audit["report"]
    joined = " | ".join(report["ahe_trigger_reasons"])
    ok = report["ahe_audit_triggered"] == case["expect_triggered"] and (
        not case["expect_substring"] or case["expect_substring"] in joined
    )
    results.append(
        EvalResult(
            case["id"],
            ok,
            f"triggered={report['ahe_audit_triggered']}, reasons={joined or 'none'}",
        )
    )

  for case in golden["page_range_cases"]:
    got = parse_page_range(case["spec"], case["total"])
    ok = got == case["expected"]
    results.append(EvalResult(case["id"], ok, f"got={got}, expected={case['expected']}"))

  for case in golden["pii_cases"]:
    cleaned = redact_pii(case["input"])
    forbidden_hits = [s for s in case.get("must_not_contain", []) if s in cleaned]
    missing_hits = [s for s in case.get("must_contain", []) if s not in cleaned]
    ok = not forbidden_hits and not missing_hits
    results.append(
        EvalResult(
            case["id"],
            ok,
            f"forbidden_hits={forbidden_hits}, missing_hits={missing_hits}",
        )
    )

  # E.C.O. protection check
  eco_steps = [
      {"step_id": "s1", "description": "Formula", "max_marks": 0.5, "awarded_marks": 0.5, "is_correct": True},
      {"step_id": "s2", "description": "Arithmetic", "max_marks": 0.5, "awarded_marks": 0.0, "is_correct": False, "error_bucket": "missing_step_or_unit"},
      {"step_id": "s3", "description": "Downstream", "max_marks": 1.0, "awarded_marks": 0.0, "is_correct": False, "error_bucket": "concept_or_graph_error"},
  ]
  eco_res = apply_error_carried_over(eco_steps, "s2", ["s3"])
  results.append(
      EvalResult(
          "eco_downstream_protection",
          eco_res["status"] == "ok" and eco_res["total_awarded"] == 1.5 and eco_res["eco_protected_steps"] == ["s3"],
          f"total={eco_res.get('total_awarded')}, protected={eco_res.get('eco_protected_steps')}",
      )
  )

  # End-to-end synthetic fixtures + longitudinal delta
  with tempfile.TemporaryDirectory() as tmpdir:
    tmp = Path(tmpdir)
    db_path = tmp / "eval.db"
    m1 = _evaluate_synthetic_fixture(
        REPO_ROOT / "data/sample_mocks/mock_01_science_synthetic.json", db_path
    )
    m2 = _evaluate_synthetic_fixture(
        REPO_ROOT / "data/sample_mocks/mock_02_science_audit_synthetic.json",
        db_path,
    )
    results.append(
        EvalResult(
            "e2e_mock_01_score_and_rounding",
            m1["report"]["raw_audited_total"] == 16.5 and m1["report"]["rounded_audited_total"] == 17,
            f"raw={m1['report']['raw_audited_total']}, rounded={m1['report']['rounded_audited_total']}",
        )
    )
    flags = {e["question_number"]: e["bias_flag"] for e in m2["report"]["evaluations"]}
    results.append(
        EvalResult(
            "e2e_mock_02_audit_and_trend",
            (
                m2["report"]["rounded_audited_total"] == 18
                and flags["2"] == "lenient_bias"
                and flags["7"] == "strict_bias"
                and bool(m2["report"]["cover_grid_discrepancies"])
                and m2["trends"]["percentage_delta"] == 5.0
            ),
            f"rounded={m2['report']['rounded_audited_total']}, q2={flags['2']}, q7={flags['7']}, delta={m2['trends']['percentage_delta']}",
        )
    )

    # OCR cross-page stitching + Flash->Pro escalation + HITL flagging
    p1 = tmp / "page1.png"
    p2 = tmp / "page2.png"
    p1.write_bytes(b"\x89PNG\r\n\x1a\npage1")
    p2.write_bytes(b"\x89PNG\r\n\x1a\npage2")
    models_seen: list[str] = []

    def fake_ocr(*, page_hint, model_name, **_kwargs):
      models_seen.append(model_name)
      if page_hint == [1]:
        return ExtractedAnswerSheet(
            source_type="image",
            answers=[ExtractedAnswer(question_number="7", page_numbers=[1], transcribed_text="1/Rp = 1/4 + 1/6", ocr_confidence=0.92)],
        )
      # Page 2 stays low-confidence even after Pro fallback to test HITL flag.
      return ExtractedAnswerSheet(
          source_type="image",
          answers=[ExtractedAnswer(question_number="7", page_numbers=[2], transcribed_text="Rp = 2.0 ohm", ocr_confidence=0.72, ambiguity_reason="Smudged digit")],
      )

    ocr_res = run_media_transcription(
        file_paths=[str(p1), str(p2)],
        settings=Settings(ocr_confidence_threshold=0.80),
        ocr_fn=fake_ocr,
    )
    stitched = ocr_res["extracted_sheet"]["answers"]
    ok_ocr = (
        ocr_res["status"] == "ok"
        and len(stitched) == 1
        and stitched[0]["page_numbers"] == [1, 2]
        and ocr_res["escalated_to_pro_chunks"] == 1
        and ocr_res["needs_parent_hitl"] is True
        and "gemini-3.8-flash" in models_seen
    )
    results.append(
        EvalResult(
            "ocr_stitch_escalate_hitl",
            ok_ocr,
            f"answers={len(stitched)}, escalated={ocr_res.get('escalated_to_pro_chunks')}, hitl={ocr_res.get('needs_parent_hitl')}",
        )
    )

  return results


def main() -> int:
  results = run_suite()
  passed = sum(1 for r in results if r.passed)
  total = len(results)
  print(f"BoardLens CBSE-10 Golden Evaluation: {passed}/{total} passed")
  for r in results:
    mark = "PASS" if r.passed else "FAIL"
    print(f"  [{mark}] {r.case_id}: {r.detail}")
  return 0 if passed == total else 1


if __name__ == "__main__":
  raise SystemExit(main())
