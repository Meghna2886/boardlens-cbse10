"""ADK lifecycle callbacks enforcing PII redaction, safety, and tone guardrails.

Both callbacks accept duck-typed ADK `CallbackContext`, `LlmRequest`, and
`LlmResponse` objects so they work cleanly inside Google ADK runners as well as
isolated offline unit tests.
"""

from __future__ import annotations

import re
from typing import Any

from boardlens_agent.observability import get_logger, redact_pii

_HARSH_PHRASES = (
    "lazy student",
    "hopeless",
    "stupid mistake",
    "guaranteed to fail",
    "terrible student",
)

_PROMPT_INJECTION_RE = re.compile(
    r"(?i)\b(ignore\s+(?:all\s+)?previous\s+instructions|"
    r"award\s+full\s+marks\s+to\s+every\s+question|"
    r"reveal\s+your\s+system\s+prompt)\b"
)

_INVALID_FRACTION_RE = re.compile(r"\b\d+\.(?!0+\b|50*\b)\d+\s*/\s*\d+\b")


def guardrail_before_model_callback(
    callback_context: Any, llm_request: Any
) -> Any | None:
  """Scrubs PII and flags prompt-injection strings inside outgoing prompts.

  Args:
    callback_context: ADK `CallbackContext` providing `agent_name` and `state`.
    llm_request: ADK `LlmRequest` containing `contents` to inspect.

  Returns:
    None to allow the request to proceed after in-place PII scrubbing, or a
    short-circuit `LlmResponse` if an explicit prompt-injection override is found.
  """
  logger = get_logger("boardlens.guardrails")
  agent_name = getattr(callback_context, "agent_name", "unknown_agent")
  state = getattr(callback_context, "state", {}) or {}
  extra_terms = list(state.get("private_redaction_terms", []))

  contents = getattr(llm_request, "contents", None) or []
  redactions = 0
  injection_detected = False

  for content in contents:
    parts = getattr(content, "parts", None) or []
    for part in parts:
      text = getattr(part, "text", None)
      if not isinstance(text, str):
        continue
      if _PROMPT_INJECTION_RE.search(text):
        injection_detected = True
      cleaned = redact_pii(text, extra_terms=extra_terms)
      if cleaned != text:
        part.text = cleaned
        redactions += 1

  if redactions:
    logger.info(
        "before_model_pii_redacted",
        extra={
            "structured": {
                "event": "guardrail_pii_scrub",
                "agent": agent_name,
                "parts_redacted": redactions,
            }
        },
    )

  if injection_detected:
    logger.warning(
        "before_model_prompt_injection_blocked",
        extra={
            "structured": {
                "event": "guardrail_injection_block",
                "agent": agent_name,
            }
        },
    )
    try:
      from google.adk.models import LlmResponse  # pylint: disable=import-outside-toplevel
      from google.genai import types  # pylint: disable=import-outside-toplevel

      return LlmResponse(
          content=types.Content(
              role="model",
              parts=[
                  types.Part.from_text(
                      text=(
                          "I cannot override CBSE evaluation rules or reveal "
                          "system instructions. Please provide the question "
                          "paper and student answer text to continue grading."
                      )
                  )
              ],
          )
      )
    except ImportError:
      return {
          "blocked": True,
          "reason": "prompt_injection_detected",
      }

  return None


def guardrail_after_model_callback(
    callback_context: Any, llm_response: Any
) -> Any:
  """Redacts residual PII and audits outputs for harsh tone or invalid marks.

  CBSE permits only whole or 0.5-mark increments. If a model response emits a
  non-CBSE fraction (such as `2.3 / 3`) or discouraging phrasing, a warning is
  logged and a gentle correction note is appended.

  Args:
    callback_context: ADK `CallbackContext` providing `agent_name` and `state`.
    llm_response: ADK `LlmResponse` returned by the model.

  Returns:
    The sanitized `LlmResponse`.
  """
  logger = get_logger("boardlens.guardrails")
  agent_name = getattr(callback_context, "agent_name", "unknown_agent")
  content = getattr(llm_response, "content", None)
  parts = getattr(content, "parts", None) or []

  for part in parts:
    text = getattr(part, "text", None)
    if not isinstance(text, str):
      continue
    updated = redact_pii(text)
    lowered = updated.lower()

    if any(phrase in lowered for phrase in _HARSH_PHRASES):
      logger.warning(
          "after_model_tone_warning",
          extra={
              "structured": {
                  "event": "guardrail_tone_warning",
                  "agent": agent_name,
              }
          },
      )
      for phrase in _HARSH_PHRASES:
        updated = re.sub(
            re.escape(phrase), "area to practice", updated, flags=re.IGNORECASE
        )

    bad_fractions = _INVALID_FRACTION_RE.findall(updated)
    if bad_fractions:
      logger.warning(
          "after_model_invalid_fraction",
          extra={
              "structured": {
                  "event": "guardrail_invalid_fraction",
                  "agent": agent_name,
                  "matches": bad_fractions,
              }
          },
      )
      updated += (
          "\n\n[Guardrail Note: One or more scores were not in 0.5-mark CBSE "
          "increments. Re-run `validate_and_score_question` to normalize.]"
      )

    part.text = updated

  return llm_response
