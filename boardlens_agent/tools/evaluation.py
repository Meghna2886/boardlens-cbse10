"""Deterministic CBSE Class 10 step-marking, E.C.O., rounding, and audit tools.

All arithmetic, 0.5-mark enforcement, Error Carried Over (E.C.O.) protection,
bias classification, and cover-grid reconciliation run deterministically in
Python so the LLM never produces totaling errors or invalid fractions.
"""

from __future__ import annotations

import math
from typing import Any
from pydantic import ValidationError

from boardlens_agent.observability import trace_intent_and_outcome
from boardlens_agent.schemas import BiasFlag, EvaluationMode, MockPaperReport, QuestionEvaluation, ValuePointScore

try:
  from google.adk.tools.tool_context import ToolContext
except ImportError:  # pragma: no cover - optional when ADK is not installed
  ToolContext = Any  # type: ignore[misc,assignment]


def cbse_round_total(raw_total: float) -> int:
  """Rounds a CBSE final paper total using half-up semantics (e.g., 66.5 -> 67).

  Python's built-in `round()` uses banker's rounding (`round(66.5) == 66`),
  which under-credits students on half-mark CBSE totals.

  Args:
    raw_total: Sum of audited marks across all sections (in 0.5 increments).

  Returns:
    Rounded integer total.
  """
  if raw_total < 0:
    raise ValueError(f"raw_total must be >= 0, got {raw_total}.")
  return int(math.floor(raw_total + 0.5 + 1e-9))


def classify_evaluator_bias(
    audited_marks: float,
    human_evaluator_marks: float | None,
    tolerance: float = 0.25,
) -> tuple[BiasFlag, str]:
  """Classifies alignment between human evaluator marks and CBSE audited marks.

  Args:
    audited_marks: Value-point audited score under CBSE rules.
    human_evaluator_marks: Optional score awarded by a human evaluator (None if
      unassessed or in `home_mock` mode).
    tolerance: Maximum absolute difference still treated as aligned.

  Returns:
    Tuple of `(BiasFlag, explanation_note)`.
  """
  if human_evaluator_marks is None:
    return ("unassessed_by_human", "No human evaluator mark recorded.")
  delta = round(audited_marks - human_evaluator_marks, 2)
  if abs(delta) <= tolerance:
    return ("aligned", "Human evaluator mark matches CBSE value-point score.")
  if delta > 0:
    return (
        "strict_bias",
        f"Human evaluator awarded {delta:g} mark(s) less than CBSE value-point "
        "credit (possible overly strict penalty).",
    )
  return (
      "lenient_bias",
      f"Human evaluator awarded {abs(delta):g} mark(s) more than CBSE "
      "value-point credit (hidden risk: board examiner may deduct here).",
  )


def apply_error_carried_over(
    steps: list[dict[str, Any]],
    first_error_step_id: str,
    downstream_logically_correct_step_ids: list[str],
) -> dict[str, Any]:
  """Applies the CBSE Error Carried Over (E.C.O.) principle to a step list.

  Ensures an early arithmetic or balancing slip only deducts credit on the
  failing step while downstream steps that follow correctly from the
  intermediate result retain full step marks (`eco_protected=True`).

  Args:
    steps: List of `ValuePointScore`-shaped step dicts.
    first_error_step_id: `step_id` where the initial clerical slip occurred.
    downstream_logically_correct_step_ids: `step_id`s after the slip that are
      methodologically consistent with the incorrect intermediate figure.

  Returns:
    Dictionary with updated `steps`, `total_awarded`, and `eco_protected_steps`
    (or a guided error dict if any `step_id` is unknown).
  """
  with trace_intent_and_outcome(
      "apply_error_carried_over",
      "Protect downstream step marks under CBSE E.C.O. principle",
      attributes={"first_error_step_id": first_error_step_id},
  ) as outcome:
    step_ids = {s.get("step_id") for s in steps}
    missing = [
        sid
        for sid in [first_error_step_id, *downstream_logically_correct_step_ids]
        if sid not in step_ids
    ]
    if missing:
      outcome["status"] = "error"
      return {
          "status": "error",
          "error_code": "UNKNOWN_STEP_ID",
          "message": f"Step ID(s) not found: {missing}",
          "recovery_hint": (
              f"Choose only from existing step_ids: {sorted(str(x) for x in step_ids)}."
          ),
      }

    updated: list[dict[str, Any]] = []
    protected: list[str] = []
    downstream_set = set(downstream_logically_correct_step_ids)
    for raw_step in steps:
      step = dict(raw_step)
      sid = step["step_id"]
      if sid in downstream_set and sid != first_error_step_id:
        step["awarded_marks"] = step["max_marks"]
        step["is_correct"] = True
        step["eco_protected"] = True
        step["error_bucket"] = "none"
        note = (
            "Full credit retained under CBSE Error Carried Over (E.C.O.) "
            f"after slip in '{first_error_step_id}'."
        )
        step["rationale"] = (
            f"{step.get('rationale', '').strip()} {note}".strip()
        )
        protected.append(sid)
      updated.append(step)

    total = round(sum(float(s["awarded_marks"]) for s in updated) * 2) / 2.0
    outcome["eco_protected_count"] = len(protected)
    return {
        "status": "ok",
        "eco_applied": bool(protected),
        "eco_protected_steps": protected,
        "total_awarded": total,
        "steps": updated,
    }


def validate_and_score_question(
    question_number: str,
    max_marks: float,
    steps: list[dict[str, Any]],
    section: str = "",
    topic: str = "",
    mode: EvaluationMode = "home_mock",
    human_evaluator_marks: float | None = None,
    parent_coaching_tip: str = "",
) -> dict[str, Any]:
  """Validates step marks against CBSE rules and computes the question score.

  Checks that every step mark is a multiple of 0.5, that awarded marks do not
  exceed step max marks, that step max marks sum cleanly to `max_marks`, and
  classifies evaluator bias when `mode == 'teacher_audit'`.

  Args:
    question_number: Question identifier (e.g., `'38(d)'`).
    max_marks: Maximum marks allocated to this question/sub-part.
    steps: List of granular value-point dicts matching `ValuePointScore`.
    section: Section identifier (e.g., `'A'`, `'B'`, `'C'`).
    topic: Chapter or concept name (e.g., `'Electricity'`, `'Optics'`).
    mode: `'home_mock'` or `'teacher_audit'`.
    human_evaluator_marks: Optional mark assigned by a human evaluator.
    parent_coaching_tip: Concise, constructive coaching note for the parent.

  Returns:
    Dictionary with validated `evaluation` JSON (or a guided error dict).
  """
  with trace_intent_and_outcome(
      "validate_and_score_question",
      f"Validate CBSE value-point scoring for Q{question_number}",
      attributes={"question_number": question_number, "max_marks": max_marks},
  ) as outcome:
    if not steps:
      outcome["status"] = "error"
      return {
          "status": "error",
          "error_code": "EMPTY_STEPS",
          "message": f"Q{question_number} requires at least one value-point step.",
          "recovery_hint": (
              "Provide discrete 0.5-mark or 1.0-mark steps summing to "
              f"{max_marks} (use awarded_marks=0.0 for blank answers)."
          ),
      }

    try:
      parsed_steps = [ValuePointScore.model_validate(s) for s in steps]
      awarded = round(sum(s.awarded_marks for s in parsed_steps) * 2) / 2.0
      if mode == "teacher_audit":
        bias_flag, bias_note = classify_evaluator_bias(
            awarded, human_evaluator_marks
        )
      else:
        bias_flag, bias_note = ("aligned", "")

      evaluation = QuestionEvaluation(
          question_number=question_number,
          section=section,
          topic=topic,
          max_marks=max_marks,
          steps=parsed_steps,
          awarded_marks=awarded,
          human_evaluator_marks=human_evaluator_marks,
          bias_flag=bias_flag,
          bias_note=bias_note,
          eco_applied=any(s.eco_protected for s in parsed_steps),
          alternative_method_credited=any(
              s.alternative_method_used for s in parsed_steps
          ),
          parent_coaching_tip=parent_coaching_tip,
      )
    except ValidationError as exc:
      outcome["status"] = "error"
      return {
          "status": "error",
          "error_code": "INVALID_STEP_MARKING",
          "message": f"Validation failed for Q{question_number}: {exc.errors()}",
          "recovery_hint": (
              "Ensure every step uses 0.5-mark increments, awarded_marks <= "
              f"max_marks, and sum(step.max_marks) == {max_marks}."
          ),
      }

    outcome["awarded_marks"] = evaluation.awarded_marks
    outcome["bias_flag"] = evaluation.bias_flag
    return {"status": "ok", "evaluation": evaluation.model_dump(mode="json")}


def audit_cover_grid_and_totals(
    student_alias: str,
    subject: str,
    paper_id: str,
    mode: EvaluationMode,
    evaluations: list[dict[str, Any]],
    expected_question_numbers: list[str] | None = None,
    cover_grid_section_totals: dict[str, float] | None = None,
    cover_grid_grand_total: float | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
  """Runs the Assistant Head Examiner (AHE) audit over all scored questions.

  Verifies:
    1. No expected question was left unassessed.
    2. Section totals and grand total match internal question sums.
    3. Optional cover-page grid totals match internal sums (detects transfer
       or totaling clerical errors).
    4. CBSE half-up rounding is applied to the grand total.
    5. AHE oversight escalation fires for scores >= 90%, <= 33%, or any
       human-vs-audited bias >= 0.5 marks.

  Args:
    student_alias: Anonymized student identifier.
    subject: Subject name (e.g., `'Science'`).
    paper_id: Mock paper identifier.
    mode: `'home_mock'` or `'teacher_audit'`.
    evaluations: List of validated `QuestionEvaluation` dicts.
    expected_question_numbers: Optional full question list to verify nothing was
      skipped.
    cover_grid_section_totals: Optional section sums from the cover page.
    cover_grid_grand_total: Optional grand total written on the cover page.

  Returns:
    Dictionary with validated `report` (`MockPaperReport`) or guided error dict.
  """
  with trace_intent_and_outcome(
      "audit_cover_grid_and_totals",
      f"Run AHE total, rounding, and bias audit for {paper_id}",
      attributes={"paper_id": paper_id, "question_count": len(evaluations)},
  ) as outcome:
    if not evaluations:
      outcome["status"] = "error"
      return {
          "status": "error",
          "error_code": "NO_EVALUATIONS",
          "message": "Cannot audit an empty evaluations list.",
          "recovery_hint": (
              "Evaluate every question via validate_and_score_question before "
              "calling audit_cover_grid_and_totals."
          ),
      }

    try:
      parsed = [QuestionEvaluation.model_validate(e) for e in evaluations]
    except ValidationError as exc:
      outcome["status"] = "error"
      return {
          "status": "error",
          "error_code": "INVALID_EVALUATION_RECORD",
          "message": str(exc),
          "recovery_hint": (
              "Re-validate the malformed question with "
              "validate_and_score_question."
          ),
      }

    seen_keys = {e.question_number.strip().upper() for e in parsed}
    unassessed = [
        q
        for q in (expected_question_numbers or [])
        if q.strip().upper() not in seen_keys
    ]

    section_totals: dict[str, dict[str, float]] = {}
    error_buckets: dict[str, float] = {}
    bias_questions: list[str] = []
    human_sum = 0.0
    has_any_human = False

    for ev in parsed:
      sec = ev.section.strip() or "General"
      bucket_entry = section_totals.setdefault(
          sec, {"max": 0.0, "audited": 0.0, "human": 0.0}
      )
      bucket_entry["max"] = round(bucket_entry["max"] + ev.max_marks, 2)
      bucket_entry["audited"] = round(
          bucket_entry["audited"] + ev.awarded_marks, 2
      )
      if ev.human_evaluator_marks is not None:
        has_any_human = True
        human_sum = round(human_sum + ev.human_evaluator_marks, 2)
        bucket_entry["human"] = round(
            bucket_entry["human"] + ev.human_evaluator_marks, 2
        )
      if ev.bias_flag in {"strict_bias", "lenient_bias", "unassessed_by_human"}:
        if mode == "teacher_audit":
          bias_questions.append(ev.question_number)

      for step in ev.steps:
        lost = round(step.max_marks - step.awarded_marks, 2)
        if lost > 0:
          bname = step.error_bucket if step.error_bucket != "none" else "concept_or_graph_error"
          error_buckets[bname] = round(error_buckets.get(bname, 0.0) + lost, 2)

    if not has_any_human:
      for vals in section_totals.values():
        vals.pop("human", None)

    max_total = round(sum(e.max_marks for e in parsed) * 2) / 2.0
    raw_total = round(sum(e.awarded_marks for e in parsed) * 2) / 2.0
    rounded_total = cbse_round_total(raw_total)
    pct = round((raw_total / max_total) * 100.0, 2) if max_total > 0 else 0.0

    discrepancies: list[str] = []
    for sec, expected_sec in (cover_grid_section_totals or {}).items():
      if sec not in section_totals:
        discrepancies.append(f"Cover grid section '{sec}' missing in script.")
        continue
      actual = (
          section_totals[sec].get("human", section_totals[sec]["audited"])
          if has_any_human
          else section_totals[sec]["audited"]
      )
      if abs(actual - expected_sec) > 1e-6:
        discrepancies.append(
            f"Section {sec}: cover grid={expected_sec:g} vs "
            f"internal sum={actual:g}."
        )

    if cover_grid_grand_total is not None:
      compare_total = human_sum if has_any_human else raw_total
      if abs(compare_total - cover_grid_grand_total) > 1e-6:
        discrepancies.append(
            f"Grand total: cover grid={cover_grid_grand_total:g} vs "
            f"internal sum={compare_total:g}."
        )

    ahe_reasons: list[str] = []
    if pct >= 90.0:
      ahe_reasons.append(f"High-score CBSE AHE threshold reached ({pct:.1f}% >= 90%).")
    if pct <= 33.0:
      ahe_reasons.append(f"Borderline CBSE AHE threshold reached ({pct:.1f}% <= 33%).")
    if unassessed:
      ahe_reasons.append(f"Unassessed question(s) detected: {', '.join(unassessed)}.")
    if discrepancies:
      ahe_reasons.append("Cover-grid totaling discrepancy detected.")
    if bias_questions:
      ahe_reasons.append(
          f"Human-vs-audited variance on Q{', Q'.join(bias_questions)}."
      )

    report = MockPaperReport(
        student_alias=student_alias,
        subject=subject,
        paper_id=paper_id,
        mode=mode,
        max_total=max_total,
        raw_audited_total=raw_total,
        rounded_audited_total=rounded_total,
        percentage=pct,
        ahe_audit_triggered=bool(ahe_reasons),
        ahe_trigger_reasons=ahe_reasons,
        unassessed_questions=unassessed,
        cover_grid_discrepancies=discrepancies,
        human_evaluator_total=human_sum if has_any_human else None,
        section_totals=section_totals,
        error_bucket_marks_lost=error_buckets,
        evaluations=parsed,
    )
    report_dict = report.model_dump(mode="json")
    if tool_context is not None and hasattr(tool_context, "state"):
      tool_context.state["latest_audited_report"] = report_dict
    outcome["rounded_total"] = rounded_total
    outcome["ahe_triggered"] = report.ahe_audit_triggered
    return {"status": "ok", "report": report_dict}
