"""Structured JSON logging, OpenTelemetry tracing, and PII redaction.

Every tool invocation records an explicit intent log before execution and an
outcome log (plus latency) afterward. PII redaction runs on all log payloads,
trace attributes, and persisted memory text so scanned cover-page names, roll
numbers, emails, or phone numbers are never stored in plaintext.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
import re
import time
from typing import Any, Iterator

try:
  from opentelemetry import trace as otel_trace
  from opentelemetry.sdk.resources import Resource
  from opentelemetry.sdk.trace import TracerProvider

  _OTEL_AVAILABLE = True
except ImportError:  # pragma: no cover - optional fallback
  otel_trace = None
  Resource = None
  TracerProvider = None
  _OTEL_AVAILABLE = False

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_LABELED_PHONE_RE = re.compile(
    r"(?i)\b(phone|mob(?:ile)?\.?|tel(?:ephone)?\.?|contact(?:\s*(?:no\.?|number))?)"
    r"\s*[:#-]*\s*\+?\d[\d\s().-]{7,16}\d\b"
)
_PHONE_RE = re.compile(
    r"(?<![\d.])(?:"
    r"\+\d{1,3}[\s.-]?\d{10}"
    r"|\+\d{1,3}[\s.-](?:\(\d{2,4}\)[\s.-]?|\d{2,5}[\s.-])\d{3,5}(?:[\s.-]\d{2,5})?"
    r"|\(\d{3,4}\)[\s.-]?\d{3}[\s-]\d{4}"
    r"|\d{3}[\s-]\d{3}[\s-]\d{4}"
    r"|\d{5}[\s-]\d{5}"
    r")(?!\d)"
)
_ROLL_RE = re.compile(
    r"(?i)\b(roll\s*(?:no\.?|number)|admit\s*card\s*id|reg(?:istration)?\s*no\.?)"
    r"\s*[:#-]*\s*[A-Z0-9-]{4,20}\b"
)
_STUDENT_NAME_RE = re.compile(
    r"(?i)\b(student(?:'s)?\s*name|candidate\s*name|name\s*of\s*student)"
    r"\s*[:=-]\s*((?:[A-Za-z]\.\s*)*[A-Za-z]{2,}(?:\s+[A-Za-z]{2,}){0,3})"
    r"(?=\s{2,}|[.,;\n|:\[]|$)"
)
_SCHOOL_NAME_RE = re.compile(
    r"(?i)\b(school(?:\s*name)?|institution)\s*[:=-]\s*"
    r"((?:[A-Za-z]{1,2}\.\s*)*[A-Za-z0-9][A-Za-z0-9'&\s-]{1,65}?)"
    r"(?=\s{2,}|[,.;\n|:\[]|$)"
)
_API_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")


def redact_pii(text: str, extra_terms: list[str] | None = None) -> str:
  """Scrubs personal identifiers and API keys from free text.

  Args:
    text: Raw text (e.g., OCR snippet, prompt, or coaching note).
    extra_terms: Optional explicit sensitive strings (such as a known child or
      school name provided only in-memory for the current private run).

  Returns:
    Sanitized text with matched tokens replaced by typed placeholders.
  """
  if not text:
    return text

  cleaned = _API_KEY_RE.sub("[REDACTED_API_KEY]", text)
  cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
  cleaned = _ROLL_RE.sub(lambda m: f"{m.group(1)}: [REDACTED_ROLL_NO]", cleaned)
  cleaned = _STUDENT_NAME_RE.sub(
      lambda m: f"{m.group(1)}: [REDACTED_STUDENT]", cleaned
  )
  cleaned = _SCHOOL_NAME_RE.sub(
      lambda m: f"{m.group(1)}: [REDACTED_SCHOOL]", cleaned
  )
  cleaned = _LABELED_PHONE_RE.sub(
      lambda m: f"{m.group(1)}: [REDACTED_PHONE]", cleaned
  )
  cleaned = _PHONE_RE.sub("[REDACTED_PHONE]", cleaned)

  for term in extra_terms or []:
    stripped = term.strip()
    if len(stripped) >= 3:
      cleaned = re.sub(
          re.escape(stripped), "[REDACTED_PRIVATE]", cleaned, flags=re.IGNORECASE
      )
  return cleaned


def redact_payload(value: Any, extra_terms: list[str] | None = None) -> Any:
  """Recursively redacts PII across dicts, lists, tuples, and strings."""
  if isinstance(value, str):
    return redact_pii(value, extra_terms=extra_terms)
  if isinstance(value, dict):
    return {
        k: redact_payload(v, extra_terms=extra_terms) for k, v in value.items()
    }
  if isinstance(value, list):
    return [redact_payload(v, extra_terms=extra_terms) for v in value]
  if isinstance(value, tuple):
    return tuple(redact_payload(v, extra_terms=extra_terms) for v in value)
  return value


class JsonLogFormatter(logging.Formatter):
  """Formats Python log records as single-line, PII-redacted JSON objects."""

  def format(self, record: logging.LogRecord) -> str:
    payload: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "severity": record.levelname,
        "logger": record.name,
        "message": redact_pii(record.getMessage()),
    }
    extra_fields = getattr(record, "structured", None)
    if isinstance(extra_fields, dict):
      payload.update(redact_payload(extra_fields))
    if record.exc_info:
      payload["exception"] = redact_pii(self.formatException(record.exc_info))
    return json.dumps(payload, default=str, ensure_ascii=True)


def configure_logging(level: str = "INFO") -> logging.Logger:
  """Configures the root BoardLens structured JSON logger."""
  logger = logging.getLogger("boardlens")
  logger.setLevel(getattr(logging, level.upper(), logging.INFO))
  if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())
    logger.addHandler(handler)
  logger.propagate = False
  return logger


def get_logger(name: str = "boardlens") -> logging.Logger:
  """Returns a child logger under the structured BoardLens namespace."""
  if not logging.getLogger("boardlens").handlers:
    configure_logging()
  return logging.getLogger(name)


def get_tracer(service_name: str = "boardlens-cbse10") -> Any:
  """Initializes and returns an OpenTelemetry tracer when available."""
  if not _OTEL_AVAILABLE:
    return None
  provider = otel_trace.get_tracer_provider()
  if not isinstance(provider, TracerProvider):
    otel_trace.set_tracer_provider(
        TracerProvider(resource=Resource.create({"service.name": service_name}))
    )
  return otel_trace.get_tracer(service_name)


@contextmanager
def trace_intent_and_outcome(
    tool_name: str,
    intended_action: str,
    attributes: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
  """Context manager capturing OpenTelemetry span + intent/outcome JSON logs.

  Callers may populate the yielded `outcome` dict (e.g., `outcome["status"]`,
  `outcome["summary"]`) before exiting the block.

  Args:
    tool_name: Descriptive tool identifier.
    intended_action: Plain-English description of what the tool intends to do.
    attributes: Optional structured metadata attached to the log and span.

  Yields:
    Mutable outcome dictionary emitted when the block finishes.
  """
  logger = get_logger("boardlens.tools")
  safe_attrs = redact_payload(attributes or {})
  outcome: dict[str, Any] = {"status": "ok"}
  start = time.perf_counter()

  logger.info(
      "tool_intent",
      extra={
          "structured": {
              "event": "tool_intent",
              "tool": tool_name,
              "intended_action": intended_action,
              "attributes": safe_attrs,
          }
      },
  )

  tracer = get_tracer()
  span_cm = (
      tracer.start_as_current_span(f"tool.{tool_name}")
      if tracer is not None
      else None
  )

  try:
    if span_cm is not None:
      with span_cm as span:
        span.set_attribute("boardlens.tool", tool_name)
        span.set_attribute("boardlens.intended_action", intended_action)
        for key, val in safe_attrs.items():
          if isinstance(val, (str, int, float, bool)):
            span.set_attribute(f"boardlens.{key}", val)
        yield outcome
        span.set_attribute(
            "boardlens.outcome_status", str(outcome.get("status", "ok"))
        )
    else:
      yield outcome
  except Exception as exc:
    outcome["status"] = "error"
    outcome["error_type"] = type(exc).__name__
    logger.exception(
        "tool_outcome_error",
        extra={
            "structured": {
                "event": "tool_outcome",
                "tool": tool_name,
                "intended_action": intended_action,
                "outcome": outcome,
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            }
        },
    )
    raise
  else:
    logger.info(
        "tool_outcome",
        extra={
            "structured": {
                "event": "tool_outcome",
                "tool": tool_name,
                "intended_action": intended_action,
                "outcome": outcome,
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            }
        },
    )
