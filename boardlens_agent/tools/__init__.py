"""Domain tools exposed to BoardLens CBSE-10 ADK agents."""

from boardlens_agent.tools.coaching import generate_parent_coaching_brief
from boardlens_agent.tools.coaching import get_cross_mock_coaching_trends
from boardlens_agent.tools.coaching import save_mock_attempt_with_confirmation
from boardlens_agent.tools.evaluation import apply_error_carried_over
from boardlens_agent.tools.evaluation import audit_cover_grid_and_totals
from boardlens_agent.tools.evaluation import validate_and_score_question
from boardlens_agent.tools.ocr_intake import load_structured_mock_paper
from boardlens_agent.tools.ocr_intake import review_low_confidence_ocr
from boardlens_agent.tools.ocr_intake import transcribe_answer_sheet_media

__all__ = [
    "apply_error_carried_over",
    "audit_cover_grid_and_totals",
    "generate_parent_coaching_brief",
    "get_cross_mock_coaching_trends",
    "load_structured_mock_paper",
    "review_low_confidence_ocr",
    "save_mock_attempt_with_confirmation",
    "transcribe_answer_sheet_media",
    "validate_and_score_question",
]
