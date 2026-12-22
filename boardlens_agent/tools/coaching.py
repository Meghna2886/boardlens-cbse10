"""Parent coaching tools, cross-mock analytics, and HITL-gated persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from pydantic import ValidationError

from boardlens_agent.config import get_settings
from boardlens_agent.memory import MockHistoryStore, schedule_memory_consolidation
from boardlens_agent.observability import trace_intent_and_outcome
from boardlens_agent.schemas import MockPaperReport

try:
  from google.adk.tools.tool_context import ToolContext
except ImportError:  # pragma: no cover - optional when ADK is not installed
  ToolContext = Any  # type: ignore[misc,assignment]

_BUCKET_COACHING_LABELS: dict[str, tuple[str, str]] = {
    "missing_keyword": (
        "Missing mandatory CBSE keywords",
        "Keep a 1-page keyword flashcard per chapter and underline key terms "
        "in the final 5 minutes before submitting.",
    ),
    "missing_step_or_unit": (
        "Missing steps, formulas, or SI units",
        "Write Formula -> Substitution -> Answer + Unit on every numerical and "
        "re-count atoms on both sides of chemical equations.",
    ),
    "incomplete_diagram": (
        "Incomplete diagrams or missing labels",
        "Remember CBSE awards 0.5 for the outline and 1.0 for neat labels and "
        "directional arrows (e.g., light rays and current direction).",
    ),
    "concept_or_graph_error": (
        "Concept or graph interpretation gaps",
        "Re-check graph axes first (e.g., V-I vs I-V) and practice 3 targeted "
        "short-answer questions on this chapter tomorrow.",
    ),
    "skipped_subpart": (
        "Skipped or blank sub-parts",
        "Use a quick margin checklist so every (a)/(b)/(i)/(ii) sub-part gets "
        "attempted — even writing the relevant formula earns step marks.",
    ),
    "language_accuracy_slab": (
        "Language format or accuracy slab deductions",
        "Double-check required headings/boxes and reserve 3 minutes to proofread "
        "tense and spelling.",
    ),
}


def _get_store(db_path: str | Path | None = None) -> MockHistoryStore:
  return MockHistoryStore(db_path or get_settings().history_db_path)


def _resolve_report(
    report: dict[str, Any] | None,
    tool_context: ToolContext | None,
) -> tuple[MockPaperReport | None, str | None]:
  """Validates `report` or falls back to `tool_context.state['latest_audited_report']`.

  Returns `(parsed_report, error_message)` without ever raising an unhandled
  `ValidationError` so downstream ADK tools always return guided error dicts.
  """
  primary_error: str | None = None
  if report:
    try:
      return (MockPaperReport.model_validate(report), None)
    except ValidationError as exc:
      primary_error = str(exc)

  state = getattr(tool_context, "state", None)
  if state is not None and hasattr(state, "get"):
    cached = state.get("latest_audited_report")
    if cached:
      try:
        return (MockPaperReport.model_validate(cached), None)
      except ValidationError as exc:
        if primary_error is None:
          primary_error = str(exc)

  return (
      None,
      primary_error
      or "No validated MockPaperReport provided and none found in session state.",
  )


def persist_mock_attempt(
    report: dict[str, Any] | None = None,
    tool_context: ToolContext | None = None,
    db_path: str | Path | None = None,
    require_confirmation: bool = True,
) -> dict[str, Any]:
  """Internal helper persisting a validated mock report with optional HITL.

  Kept separate from `save_mock_attempt_with_confirmation` so the LLM tool
  cannot pass `require_confirmation=False` or override the SQLite file path.
  """
  paper_attr = (
      report.get("paper_id", "unknown") if isinstance(report, dict) else "state"
  )
  with trace_intent_and_outcome(
      "save_mock_attempt_with_confirmation",
      "Persist approved mock-paper report and trigger async memory update",
      attributes={"paper_id": paper_attr},
  ) as outcome:
    parsed, err_msg = _resolve_report(report, tool_context)
    if parsed is None:
      outcome["status"] = "error"
      return {
          "status": "error",
          "error_code": "INVALID_REPORT",
          "message": err_msg or "Invalid MockPaperReport payload.",
          "recovery_hint": (
              "Run audit_cover_grid_and_totals first, then pass its exact "
              "unmodified report object (or omit report to read from session state)."
          ),
      }

    if require_confirmation:
      if tool_context is not None and hasattr(
          tool_context, "request_confirmation"
      ):
        confirmation = getattr(tool_context, "tool_confirmation", None)
        if confirmation is None:
          tool_context.request_confirmation(
              hint=(
                  f"Approve saving {parsed.subject} '{parsed.paper_id}' for "
                  f"{parsed.student_alias}: {parsed.rounded_audited_total}/"
                  f"{parsed.max_total:g} (raw {parsed.raw_audited_total:g})?"
              ),
              payload={
                  "paper_id": parsed.paper_id,
                  "rounded_audited_total": parsed.rounded_audited_total,
                  "max_total": parsed.max_total,
                  "ahe_audit_triggered": parsed.ahe_audit_triggered,
              },
          )
          outcome["status"] = "pending_confirmation"
          return {
              "status": "pending_confirmation",
              "message": "Awaiting parent approval before saving to history.",
          }
        if not getattr(confirmation, "confirmed", False):
          outcome["status"] = "rejected"
          return {
              "status": "rejected",
              "message": "Parent declined saving this mock attempt.",
          }
      else:
        outcome["status"] = "pending_confirmation"
        return {
            "status": "pending_confirmation",
            "message": (
                "No confirmation object present. Ask the parent to approve the "
                "score before committing."
            ),
        }

    store = _get_store(db_path)
    saved_meta = store.save_attempt(parsed)
    task = schedule_memory_consolidation(
        store, parsed.student_alias, parsed.subject
    )
    outcome["saved"] = True
    outcome["async_task_scheduled"] = task is not None
    return {
        "status": "saved",
        "record": saved_meta,
        "memory_consolidation": (
            "scheduled_async" if task is not None else "completed"
        ),
    }


def save_mock_attempt_with_confirmation(
    report: dict[str, Any] | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
  """Saves a finalized mock report to SQLite only after parent HITL approval.

  Triggers asynchronous memory consolidation after saving so recurring
  mark-loss patterns update without blocking the parent's coaching summary.

  Args:
    report: Optional validated `MockPaperReport` dictionary. If omitted, reads
      the authoritative report stored in session state by
      `audit_cover_grid_and_totals`.
    tool_context: ADK `ToolContext` injected by the runtime (not provided by
      the model) exposing `request_confirmation` and `tool_confirmation`.

  Returns:
    Status dictionary (`saved`, `pending_confirmation`, `rejected`, or `error`).
  """
  return persist_mock_attempt(
      report=report,
      tool_context=tool_context,
      require_confirmation=True,
  )


def fetch_cross_mock_trends(
    student_alias: str,
    subject: str = "Science",
    db_path: str | Path | None = None,
) -> dict[str, Any]:
  """Internal helper fetching longitudinal trends from a specified SQLite DB."""
  with trace_intent_and_outcome(
      "get_cross_mock_coaching_trends",
      f"Fetch longitudinal {subject} mock trends for {student_alias}",
      attributes={"student_alias": student_alias, "subject": subject},
  ) as outcome:
    store = _get_store(db_path)
    trends = store.compute_trends(student_alias, subject)
    memory = store.get_consolidated_memory(student_alias, subject)
    outcome["attempt_count"] = trends["attempt_count"]
    return {
        "status": "ok",
        "trends": trends,
        "consolidated_memory": memory,
    }


def get_cross_mock_coaching_trends(
    student_alias: str,
    subject: str = "Science",
) -> dict[str, Any]:
  """Retrieves longitudinal score trends and recurring mark-loss patterns.

  Args:
    student_alias: Anonymized student identifier (e.g., `'student_demo_01'`).
    subject: Subject name (e.g., `'Science'`).

  Returns:
    Dictionary containing score history, delta, top error buckets, recurring
    missing keywords, weak topics, and consolidated memory summary (if present).
  """
  return fetch_cross_mock_trends(student_alias=student_alias, subject=subject)


def generate_parent_coaching_brief(
    report: dict[str, Any] | None = None,
    trends: dict[str, Any] | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
  """Builds a concise, encouraging Markdown coaching brief for a parent.

  Highlights the 'Easiest Quick-Win Marks' recoverable on the next mock paper
  without re-studying whole chapters, separates strict vs. lenient evaluator
  bias in `teacher_audit` mode, and renders a 10-minute conversation script.

  Args:
    report: Optional validated `MockPaperReport` dictionary. If omitted, reads
      the authoritative report stored in session state by
      `audit_cover_grid_and_totals`.
    trends: Optional trends dict returned by `get_cross_mock_coaching_trends`.
    tool_context: ADK `ToolContext` injected by the runtime (not provided by
      the model).

  Returns:
    Dictionary containing `markdown_brief`, `quick_win_marks`, and
    `top_actions` (or a guided error dict if no valid report is available).
  """
  paper_attr = (
      report.get("paper_id", "unknown") if isinstance(report, dict) else "state"
  )
  with trace_intent_and_outcome(
      "generate_parent_coaching_brief",
      "Format parent-friendly coaching brief and quick-win marks summary",
      attributes={"paper_id": paper_attr},
  ) as outcome:
    parsed, err_msg = _resolve_report(report, tool_context)
    if parsed is None:
      outcome["status"] = "error"
      return {
          "status": "error",
          "error_code": "INVALID_REPORT",
          "message": err_msg or "Invalid MockPaperReport payload.",
          "recovery_hint": (
              "Run audit_cover_grid_and_totals first, then pass its exact "
              "unmodified report object (or omit report to read from session state)."
          ),
      }
    quick_win_buckets = (
        "missing_keyword",
        "missing_step_or_unit",
        "incomplete_diagram",
    )
    quick_win_marks = round(
        sum(
            parsed.error_bucket_marks_lost.get(b, 0.0)
            for b in quick_win_buckets
        ),
        2,
    )

    sorted_buckets = sorted(
        parsed.error_bucket_marks_lost.items(),
        key=lambda item: item[1],
        reverse=True,
    )
    top_actions: list[str] = []
    for bucket, lost in sorted_buckets[:3]:
      label, advice = _BUCKET_COACHING_LABELS.get(
          bucket, (bucket, "Review the missed value points together.")
      )
      top_actions.append(f"**{label} (-{lost:g} marks):** {advice}")

    lines = [
        f"## {parsed.subject} Mock Coaching Brief — `{parsed.paper_id}`",
        (
            f"**Audited Score:** **{parsed.rounded_audited_total} / "
            f"{parsed.max_total:g}** (raw `{parsed.raw_audited_total:g}`, "
            f"`{parsed.percentage:.1f}%`)"
        ),
    ]
    if parsed.human_evaluator_total is not None:
      lines.append(
          f"**Human Evaluator Total:** `{parsed.human_evaluator_total:g} / "
          f"{parsed.max_total:g}`"
      )
    if trends and trends.get("attempt_count", 0) >= 2:
      lines.append(
          f"**Trend vs. Previous Mock:** `{trends['percentage_delta']:+.1f}%` "
          f"across `{trends['attempt_count']}` saved attempts"
      )

    lines.append("")
    lines.append("### Section Scorecard")
    for sec, vals in parsed.section_totals.items():
      row = f"- **Section {sec}:** {vals['audited']:g} / {vals['max']:g}"
      if "human" in vals:
        row += f" (human evaluator: {vals['human']:g})"
      lines.append(row)

    if parsed.ahe_audit_triggered:
      lines.append("")
      lines.append("### AHE Oversight Check")
      for reason in parsed.ahe_trigger_reasons:
        lines.append(f"- {reason}")

    if parsed.mode == "teacher_audit":
      strict = [e for e in parsed.evaluations if e.bias_flag == "strict_bias"]
      lenient = [e for e in parsed.evaluations if e.bias_flag == "lenient_bias"]
      if strict or lenient:
        lines.append("")
        lines.append("### Bias & Calibration Highlights")
        for e in strict:
          lines.append(f"- **Strict bias (Q{e.question_number}):** {e.bias_note}")
        for e in lenient:
          lines.append(
              f"- **Lenient bias — watch for boards (Q{e.question_number}):** "
              f"{e.bias_note}"
          )

    lines.append("")
    lines.append(f"### Easiest Quick-Win Marks: +{quick_win_marks:g}")
    if top_actions:
      for action in top_actions:
        lines.append(f"- {action}")
    else:
      lines.append("- Clean execution! Zero marks lost in this mock paper.")

    lines.append("")
    lines.append("### 10-Minute Parent Conversation Starter")
    lines.append(
        "> Start by celebrating what went right — your core understanding is "
        f"already strong ({parsed.percentage:.1f}%). Before the next sample "
        f"paper, let's focus only on recovering the **+{quick_win_marks:g} "
        "easy step/keyword/diagram marks** above instead of re-reading every "
        "chapter."
    )

    brief = "\n".join(lines)
    outcome["quick_win_marks"] = quick_win_marks
    return {
        "status": "ok",
        "quick_win_marks": quick_win_marks,
        "top_actions": top_actions,
        "markdown_brief": brief,
    }
