"""Google ADK multi-agent definition for BoardLens CBSE-10.

Architecture mirrors CBSE's multi-tier oversight model:
  Coordinator (`root_agent`)
    ├── `intake_parser_agent`              (fast      — Stage 1: PDF/image OCR + JSON/text + OCR HITL)
    └── SequentialAgent (`cbse_evaluation_pipeline`)
          2. `value_point_evaluator_agent` (reasoning — 0.5-mark value points, E.C.O., alt methods)
          3. `ahe_auditor_agent`           (reasoning — Asst. Head Examiner bias & total audit)
          4. `parent_coach_agent`          (fast      — cross-mock trends, HITL save, coaching brief)

Wrapped in an ADK `App` with `EventsCompactionConfig` + `LlmEventSummarizer` so
long 39-question Science papers stay compact across multi-turn sessions.
"""

from __future__ import annotations

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps import App, ResumabilityConfig
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.models import Gemini

from boardlens_agent.callbacks import guardrail_after_model_callback, guardrail_before_model_callback
from boardlens_agent.config import get_settings
from boardlens_agent.prompts import (
    AHE_AUDITOR_INSTRUCTION,
    COORDINATOR_INSTRUCTION,
    INTAKE_PARSER_INSTRUCTION,
    PARENT_COACH_INSTRUCTION,
    VALUE_POINT_EVALUATOR_INSTRUCTION,
)
from boardlens_agent.tools import (
    apply_error_carried_over,
    audit_cover_grid_and_totals,
    generate_parent_coaching_brief,
    get_cross_mock_coaching_trends,
    load_structured_mock_paper,
    review_low_confidence_ocr,
    save_mock_attempt_with_confirmation,
    transcribe_answer_sheet_media,
    validate_and_score_question,
)

settings = get_settings()

intake_parser_agent = LlmAgent(
    name="intake_parser_agent",
    model=settings.fast_model,
    description=(
        "Extracts student answers from handwritten PDF/image scans (via Gemini "
        "multimodal OCR) or JSON/text mock files, flagging low-confidence "
        "transcriptions for parent HITL verification."
    ),
    instruction=INTAKE_PARSER_INSTRUCTION,
    tools=[
        transcribe_answer_sheet_media,
        load_structured_mock_paper,
        review_low_confidence_ocr,
    ],
    output_key="extracted_paper_json",
    before_model_callback=guardrail_before_model_callback,
    after_model_callback=guardrail_after_model_callback,
)

value_point_evaluator_agent = LlmAgent(
    name="value_point_evaluator_agent",
    model=settings.reasoning_model,
    description=(
        "Evaluates each question under CBSE Class 10 0.5-mark value-point "
        "bifurcation, Error Carried Over (E.C.O.), and alternative-method rules."
    ),
    instruction=VALUE_POINT_EVALUATOR_INSTRUCTION,
    tools=[validate_and_score_question, apply_error_carried_over],
    output_key="draft_evaluations_json",
    before_model_callback=guardrail_before_model_callback,
    after_model_callback=guardrail_after_model_callback,
)

ahe_auditor_agent = LlmAgent(
    name="ahe_auditor_agent",
    model=settings.reasoning_model,
    description=(
        "Assistant Head Examiner (AHE) auditor verifying zero unassessed "
        "questions, cover-grid totals, CBSE rounding, and strict/lenient bias."
    ),
    instruction=AHE_AUDITOR_INSTRUCTION,
    tools=[audit_cover_grid_and_totals],
    output_key="audited_report_json",
    before_model_callback=guardrail_before_model_callback,
    after_model_callback=guardrail_after_model_callback,
)

parent_coach_agent = LlmAgent(
    name="parent_coach_agent",
    model=settings.fast_model,
    description=(
        "Fetches longitudinal cross-mock trends, saves approved scores via "
        "parent HITL confirmation, and drafts an encouraging coaching brief."
    ),
    instruction=PARENT_COACH_INSTRUCTION,
    tools=[
        get_cross_mock_coaching_trends,
        save_mock_attempt_with_confirmation,
        generate_parent_coaching_brief,
    ],
    before_model_callback=guardrail_before_model_callback,
    after_model_callback=guardrail_after_model_callback,
)

cbse_evaluation_pipeline = SequentialAgent(
    name="cbse_evaluation_pipeline",
    description=(
        "Deterministic 3-stage CBSE grading, audit & coaching pipeline after "
        "intake verification: Value-Point Evaluation -> AHE Audit -> Parent Coaching."
    ),
    sub_agents=[
        value_point_evaluator_agent,
        ahe_auditor_agent,
        parent_coach_agent,
    ],
)

root_agent = LlmAgent(
    name="boardlens_coordinator",
    model=settings.fast_model,
    description=(
        "Parent-facing CBSE Class 10 mock-paper evaluator and coaching co-pilot "
        "supporting PDF/image handwriting OCR and JSON/text mock inputs."
    ),
    instruction=COORDINATOR_INSTRUCTION,
    sub_agents=[intake_parser_agent, cbse_evaluation_pipeline],
    tools=[get_cross_mock_coaching_trends],
    before_model_callback=guardrail_before_model_callback,
    after_model_callback=guardrail_after_model_callback,
)

app = App(
    name="boardlens_agent",
    root_agent=root_agent,
    resumability_config=ResumabilityConfig(is_resumable=True),
    context_cache_config=ContextCacheConfig(
        min_tokens=4096,
        ttl_seconds=1800,
        cache_intervals=10,
    ),
    events_compaction_config=EventsCompactionConfig(
        compaction_interval=4,
        overlap_size=1,
        summarizer=LlmEventSummarizer(llm=Gemini(model=settings.fast_model)),
    ),
)
