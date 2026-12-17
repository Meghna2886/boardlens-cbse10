"""Unit tests for CBSE step-marking, rounding, E.C.O., and AHE audit tools."""

from __future__ import annotations

import unittest

from boardlens_agent.observability import configure_logging
from boardlens_agent.tools.evaluation import (
    apply_error_carried_over,
    audit_cover_grid_and_totals,
    cbse_round_total,
    classify_evaluator_bias,
    validate_and_score_question,
)


class EvaluationTests(unittest.TestCase):

  @classmethod
  def setUpClass(cls) -> None:
    configure_logging("ERROR")

  def test_cbse_round_total_half_up(self) -> None:
    # Even-half values must round UP (unlike Python's banker's rounding).
    self.assertEqual(cbse_round_total(66.5), 67)
    self.assertEqual(cbse_round_total(16.5), 17)
    self.assertEqual(cbse_round_total(0.5), 1)
    self.assertEqual(cbse_round_total(0.0), 0)
    self.assertEqual(cbse_round_total(79.5), 80)
    with self.assertRaises(ValueError):
      cbse_round_total(-0.5)

  def test_classify_evaluator_bias(self) -> None:
    self.assertEqual(classify_evaluator_bias(2.0, 2.0)[0], "aligned")
    self.assertEqual(classify_evaluator_bias(1.5, 0.5)[0], "strict_bias")
    self.assertEqual(classify_evaluator_bias(1.5, 2.0)[0], "lenient_bias")
    self.assertEqual(classify_evaluator_bias(1.0, None)[0], "unassessed_by_human")

  def test_apply_error_carried_over(self) -> None:
    steps = [
        {"step_id": "a", "description": "Formula", "max_marks": 0.5, "awarded_marks": 0.5, "is_correct": True},
        {"step_id": "b", "description": "Slip", "max_marks": 0.5, "awarded_marks": 0.0, "is_correct": False, "error_bucket": "missing_step_or_unit"},
        {"step_id": "c", "description": "Follow-up", "max_marks": 1.0, "awarded_marks": 0.0, "is_correct": False, "error_bucket": "concept_or_graph_error"},
    ]
    res = apply_error_carried_over(steps, "b", ["c"])
    self.assertEqual(res["status"], "ok")
    self.assertEqual(res["total_awarded"], 1.5)
    self.assertEqual(res["eco_protected_steps"], ["c"])
    self.assertTrue(res["steps"][2]["eco_protected"])
    self.assertEqual(res["steps"][2]["error_bucket"], "none")
    self.assertEqual(res["steps"][1]["awarded_marks"], 0.0)

    bad = apply_error_carried_over(steps, "missing_id", ["c"])
    self.assertEqual(bad["status"], "error")
    self.assertEqual(bad["error_code"], "UNKNOWN_STEP_ID")

  def test_validate_and_score_question_constraints(self) -> None:
    empty = validate_and_score_question("1", 1.0, [])
    self.assertEqual(empty["error_code"], "EMPTY_STEPS")

    bad_frac = validate_and_score_question(
        "1",
        1.0,
        [{"step_id": "s", "description": "x", "max_marks": 1.0, "awarded_marks": 0.3, "is_correct": False}],
    )
    self.assertEqual(bad_frac["error_code"], "INVALID_STEP_MARKING")

    over_max = validate_and_score_question(
        "1",
        1.0,
        [{"step_id": "s", "description": "x", "max_marks": 1.0, "awarded_marks": 1.5, "is_correct": True}],
    )
    self.assertEqual(over_max["error_code"], "INVALID_STEP_MARKING")

    sum_mismatch = validate_and_score_question(
        "1",
        2.0,
        [{"step_id": "s", "description": "x", "max_marks": 1.0, "awarded_marks": 1.0, "is_correct": True}],
    )
    self.assertEqual(sum_mismatch["error_code"], "INVALID_STEP_MARKING")

    ok = validate_and_score_question(
        "8",
        2.0,
        [
            {"step_id": "s1", "description": "Alt", "max_marks": 1.5, "awarded_marks": 1.5, "is_correct": True, "alternative_method_used": True},
            {"step_id": "s2", "description": "Unit", "max_marks": 0.5, "awarded_marks": 0.0, "is_correct": False, "error_bucket": "missing_step_or_unit"},
        ],
        section="C",
        topic="Electricity",
        mode="teacher_audit",
        human_evaluator_marks=0.5,
    )
    self.assertEqual(ok["status"], "ok")
    self.assertEqual(ok["evaluation"]["bias_flag"], "strict_bias")
    self.assertTrue(ok["evaluation"]["alternative_method_credited"])

  def test_audit_cover_grid_unassessed_and_thresholds(self) -> None:
    empty = audit_cover_grid_and_totals("s", "Science", "p", "home_mock", [])
    self.assertEqual(empty["error_code"], "NO_EVALUATIONS")

    ev1 = validate_and_score_question(
        "1",
        2.0,
        [{"step_id": "s", "description": "x", "max_marks": 2.0, "awarded_marks": 2.0, "is_correct": True}],
        section="A",
        mode="teacher_audit",
        human_evaluator_marks=2.0,
    )["evaluation"]
    ev2 = validate_and_score_question(
        "2",
        2.0,
        [{"step_id": "s", "description": "x", "max_marks": 2.0, "awarded_marks": 1.5, "is_correct": False, "error_bucket": "missing_keyword"}],
        section="B",
        mode="teacher_audit",
        human_evaluator_marks=2.0,
    )["evaluation"]

    res = audit_cover_grid_and_totals(
        student_alias="student_demo_01",
        subject="Science",
        paper_id="audit_1",
        mode="teacher_audit",
        evaluations=[ev1, ev2],
        expected_question_numbers=["1", "2", "3"],
        cover_grid_section_totals={"A": 2.0, "B": 1.5},
        cover_grid_grand_total=3.5,
    )
    self.assertEqual(res["status"], "ok")
    report = res["report"]
    self.assertEqual(report["raw_audited_total"], 3.5)
    self.assertEqual(report["rounded_audited_total"], 4)
    self.assertEqual(report["unassessed_questions"], ["3"])
    self.assertEqual(len(report["cover_grid_discrepancies"]), 2)
    self.assertTrue(report["ahe_audit_triggered"])


if __name__ == "__main__":
  unittest.main()
