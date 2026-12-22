"""Strict Pydantic v2 schemas for CBSE Class 10 OCR, evaluation, and coaching.

All mark fields enforce valid CBSE 0.5-mark increments and non-negative bounds
so malformed LLM outputs fail validation loudly and trigger guided retries.
"""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, field_validator, model_validator

ErrorBucket = Literal[
    "none",
    "missing_keyword",
    "missing_step_or_unit",
    "incomplete_diagram",
    "concept_or_graph_error",
    "skipped_subpart",
    "language_accuracy_slab",
]

BiasFlag = Literal[
    "aligned",
    "strict_bias",
    "lenient_bias",
    "unassessed_by_human",
]

EvaluationMode = Literal["home_mock", "teacher_audit"]

QuestionFormat = Literal[
    "mcq",
    "assertion_reason",
    "vsa",
    "sa",
    "case_based",
    "la",
    "diagram",
    "language_writing",
]


def _assert_half_mark(value: float, field_name: str) -> float:
  """Ensures a mark value is a non-negative multiple of 0.5."""
  if value < 0:
    raise ValueError(f"{field_name} must be >= 0, got {value}.")
  scaled = round(value * 2)
  if abs(value * 2 - scaled) > 1e-6:
    raise ValueError(
        f"{field_name} must be a multiple of 0.5 (CBSE rule), got {value}."
    )
  return scaled / 2.0


# ---------------------------------------------------------------------------
# Multimodal OCR & Answer-Sheet Intake Schemas (v1)
# ---------------------------------------------------------------------------


class DiagramAssessment(BaseModel):
  """Structured visual description of a student-drawn scientific diagram."""

  has_diagram: bool = Field(
      default=False,
      description="True if the student drew a diagram, ray path, or circuit.",
  )
  outline_description: str = Field(
      default="",
      description="Brief objective description of the drawn structure/outline.",
  )
  labels_found: list[str] = Field(
      default_factory=list,
      description="Readable text labels written on the diagram.",
  )
  arrows_present: bool | None = Field(
      default=None,
      description=(
          "Whether directional arrows (e.g., light rays, current) are drawn; "
          "None when not applicable."
      ),
  )
  missing_or_illegible_labels: list[str] = Field(
      default_factory=list,
      description="Labels that appear smudged, cropped, or missing.",
  )


class ExtractedAnswer(BaseModel):
  """Single question or sub-part extracted from an image/PDF or text sheet."""

  question_number: str = Field(
      description=(
          "Question label from the left columnar margin, including sub-part "
          "(e.g., '17', '25(a)', '38(d)', '39(b)(i)')."
      )
  )
  section: str = Field(
      default="",
      description="Optional section label such as 'A', 'B', or 'C'.",
  )
  page_numbers: list[int] = Field(
      default_factory=list,
      description="1-based page numbers where this answer appears.",
  )
  transcribed_text: str = Field(
      description=(
          "Verbatim transcription of the student's active answer. Ignore "
          "crossed-out rough work, and do NOT silently fix grammar, units, or "
          "missing keywords."
      )
  )
  formulas_latex: list[str] = Field(
      default_factory=list,
      description="Extracted mathematical or chemical equations in LaTeX.",
  )
  diagram: DiagramAssessment = Field(default_factory=DiagramAssessment)
  is_blank: bool = Field(
      default=False,
      description="True if the student wrote the question number with no work.",
  )
  evaluator_red_ink_marks: float | None = Field(
      default=None,
      description="Human evaluator mark in red ink (Audit Mode only).",
  )
  evaluator_margin_notes: str | None = Field(
      default=None,
      description="Optional red-ink remark written by a human evaluator.",
  )
  ocr_confidence: float = Field(
      ge=0.0,
      le=1.0,
      default=1.0,
      description="Confidence score (0.0 to 1.0) in the transcription accuracy.",
  )
  ambiguity_reason: str | None = Field(
      default=None,
      description=(
          "Reason why a parent should verify this entry against the notebook "
          "(e.g., overwritten digit '3' vs '5', smudged chemical subscript)."
      ),
  )

  @field_validator("evaluator_red_ink_marks")
  @classmethod
  def _check_red_ink(cls, value: float | None) -> float | None:
    if value is None:
      return None
    return _assert_half_mark(value, "evaluator_red_ink_marks")


class SectionCoverTotal(BaseModel):
  """Single section-total entry transcribed from an answer-book cover grid."""

  section: str = Field(description="Section label such as 'A', 'B', or 'C'.")
  marks: float = Field(description="Section total printed on the cover grid.")


class CoverPageMetadata(BaseModel):
  """Optional cover-page totals (all personal identifiers are redacted)."""

  student_alias: str = Field(
      default="student_demo_01",
      description="Anonymized synthetic student identifier (never a real name).",
  )
  subject: str = Field(default="Science")
  paper_id: str = Field(default="mock_01")
  cover_grid_section_totals: list[SectionCoverTotal] = Field(
      default_factory=list,
      description=(
          "Optional section totals printed on the cover grid, represented as "
          "SectionCoverTotal items."
      ),
  )
  cover_grid_grand_total: float | None = Field(
      default=None,
      description="Optional grand total transcribed on the cover grid.",
  )

  @field_validator("cover_grid_section_totals", mode="before")
  @classmethod
  def _coerce_section_totals(cls, value: object) -> object:
    if isinstance(value, dict):
      return [
          {"section": str(sec), "marks": float(marks)}
          for sec, marks in value.items()
      ]
    return value

  def section_totals_dict(self) -> dict[str, float]:
    """Returns cover-grid section totals as a `{section: marks}` mapping."""
    return {entry.section: entry.marks for entry in self.cover_grid_section_totals}


class ExtractedAnswerSheet(BaseModel):
  """Complete extracted answer sheet produced by OCR or JSON/text intake."""

  source_type: Literal["pdf", "image", "json", "text"]
  source_files: list[str] = Field(default_factory=list)
  mode: EvaluationMode = "home_mock"
  metadata: CoverPageMetadata = Field(default_factory=CoverPageMetadata)
  answers: list[ExtractedAnswer] = Field(default_factory=list)
  extraction_warnings: list[str] = Field(default_factory=list)

  def flagged_for_parent_review(
      self, confidence_threshold: float = 0.80
  ) -> list[ExtractedAnswer]:
    """Returns answers whose OCR confidence falls below the HITL threshold."""
    return [
        ans
        for ans in self.answers
        if ans.ocr_confidence < confidence_threshold or ans.ambiguity_reason
    ]


class QuestionPrompt(BaseModel):
  """Single question from a question paper with optional marking scheme."""

  question_number: str
  section: str = ""
  topic: str = ""
  question_format: QuestionFormat = "sa"
  max_marks: float
  prompt_text: str
  expected_value_points: list[str] = Field(default_factory=list)
  mandatory_keywords: list[str] = Field(default_factory=list)
  accepted_alternative_methods: list[str] = Field(default_factory=list)

  @field_validator("max_marks")
  @classmethod
  def _check_max_marks(cls, value: float) -> float:
    return _assert_half_mark(value, "max_marks")


# ---------------------------------------------------------------------------
# CBSE Evaluation, Step-Marking & Audit Schemas
# ---------------------------------------------------------------------------


class ValuePointScore(BaseModel):
  """Granular CBSE step / value-point allocation (0.5-mark increments)."""

  step_id: str = Field(description="Short step label, e.g., 'formula', 'unit'.")
  description: str = Field(description="Expected value point or criterion.")
  max_marks: float
  awarded_marks: float
  is_correct: bool
  eco_protected: bool = Field(
      default=False,
      description=(
          "True when full credit was retained under the CBSE Error Carried "
          "Over (E.C.O.) principle after an earlier slip."
      ),
  )
  alternative_method_used: bool = Field(
      default=False,
      description="True when a valid non-textbook method earned credit.",
  )
  error_bucket: ErrorBucket = "none"
  missing_keywords: list[str] = Field(default_factory=list)
  rationale: str = Field(default="")

  @field_validator("max_marks", "awarded_marks")
  @classmethod
  def _check_marks(cls, value: float, info) -> float:
    return _assert_half_mark(value, info.field_name)

  @model_validator(mode="after")
  def _check_bounds(self) -> "ValuePointScore":
    if self.awarded_marks > self.max_marks + 1e-6:
      raise ValueError(
          f"awarded_marks ({self.awarded_marks}) cannot exceed "
          f"max_marks ({self.max_marks}) on step '{self.step_id}'."
      )
    return self


class QuestionEvaluation(BaseModel):
  """Complete audited evaluation for one question or sub-part."""

  question_number: str
  section: str = ""
  topic: str = ""
  max_marks: float
  steps: list[ValuePointScore]
  awarded_marks: float
  human_evaluator_marks: float | None = None
  bias_flag: BiasFlag = "aligned"
  bias_note: str = ""
  eco_applied: bool = False
  alternative_method_credited: bool = False
  parent_coaching_tip: str = ""

  @field_validator("max_marks", "awarded_marks")
  @classmethod
  def _check_marks(cls, value: float, info) -> float:
    return _assert_half_mark(value, info.field_name)

  @field_validator("human_evaluator_marks")
  @classmethod
  def _check_human(cls, value: float | None) -> float | None:
    if value is None:
      return None
    return _assert_half_mark(value, "human_evaluator_marks")

  @model_validator(mode="after")
  def _check_consistency(self) -> "QuestionEvaluation":
    step_max = round(sum(s.max_marks for s in self.steps) * 2) / 2.0
    step_awarded = round(sum(s.awarded_marks for s in self.steps) * 2) / 2.0
    if abs(step_max - self.max_marks) > 1e-6:
      raise ValueError(
          f"Q{self.question_number}: sum of step max_marks ({step_max}) != "
          f"question max_marks ({self.max_marks})."
      )
    if abs(step_awarded - self.awarded_marks) > 1e-6:
      raise ValueError(
          f"Q{self.question_number}: sum of step awarded_marks "
          f"({step_awarded}) != question awarded_marks ({self.awarded_marks})."
      )
    return self


class MockPaperReport(BaseModel):
  """Consolidated evaluation report saved after parent HITL confirmation."""

  student_alias: str
  subject: str
  paper_id: str
  mode: EvaluationMode
  max_total: float
  raw_audited_total: float
  rounded_audited_total: int
  percentage: float
  ahe_audit_triggered: bool = False
  ahe_trigger_reasons: list[str] = Field(default_factory=list)
  unassessed_questions: list[str] = Field(default_factory=list)
  cover_grid_discrepancies: list[str] = Field(default_factory=list)
  human_evaluator_total: float | None = None
  section_totals: dict[str, dict[str, float]] = Field(default_factory=dict)
  error_bucket_marks_lost: dict[str, float] = Field(default_factory=dict)
  evaluations: list[QuestionEvaluation] = Field(default_factory=list)
  parent_summary: str = ""
