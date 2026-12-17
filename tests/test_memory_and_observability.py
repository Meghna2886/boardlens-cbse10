"""Unit tests for SQLite memory, async consolidation, config, and observability."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
import tempfile
import unittest

from boardlens_agent.config import fetch_secret
from boardlens_agent.memory import MockHistoryStore, schedule_memory_consolidation
from boardlens_agent.observability import (
    JsonLogFormatter,
    configure_logging,
    redact_payload,
    redact_pii,
    trace_intent_and_outcome,
)
from boardlens_agent.tools.evaluation import (
    audit_cover_grid_and_totals,
    validate_and_score_question,
)
from boardlens_agent.schemas import MockPaperReport


class _ListHandler(logging.Handler):

  def __init__(self) -> None:
    super().__init__()
    self.lines: list[str] = []

  def emit(self, record: logging.LogRecord) -> None:
    self.lines.append(self.format(record))


class MemoryAndObservabilityTests(unittest.TestCase):

  def test_redact_pii_and_preserve_science_numbers(self) -> None:
    synthetic_key = "AIza" + "Sy" + "0" * 33
    raw = (
        f"key={synthetic_key} | Student Name: Demo Learner, "
        "School: Example Public School | Roll No: 12345678 | "
        "parent@example.org | +91 98765 43210 | +91 9876543210 | "
        "(555) 123-4567 | 98765-43210 | Phone: 9876543210 | "
        "PrivateNick should vanish."
    )
    cleaned = redact_pii(raw, extra_terms=["PrivateNick"])
    for token in (
        synthetic_key,
        "Demo Learner",
        "Example Public School",
        "12345678",
        "parent@example.org",
        "98765 43210",
        "9876543210",
        "123-4567",
        "98765-43210",
        "PrivateNick",
    ):
      self.assertNotIn(token, cleaned)

    science = (
        "c = 300000000 m/s, NA = 6.02214076, val = 12345.67890, "
        "date = 2026-12-17, alias = student_demo_01"
    )
    self.assertEqual(redact_pii(science), science)

    nested = redact_payload({"list": ["parent@example.org", 42]})
    self.assertEqual(nested["list"][0], "[REDACTED_EMAIL]")
    self.assertEqual(nested["list"][1], 42)

  def test_trace_intent_and_outcome_json_logs(self) -> None:
    root_logger = configure_logging("INFO")
    handler = _ListHandler()
    handler.setFormatter(JsonLogFormatter())
    old_handlers = list(root_logger.handlers)
    root_logger.handlers = [handler]
    try:
      with trace_intent_and_outcome(
          "sample_tool", "Check student_demo_01", {"email": "a@example.org"}
      ) as outcome:
        outcome["checked"] = True
    finally:
      root_logger.handlers = old_handlers

    events = [json.loads(line) for line in handler.lines]
    self.assertEqual(len(events), 2)
    self.assertEqual(events[0]["event"], "tool_intent")
    self.assertEqual(events[0]["attributes"]["email"], "[REDACTED_EMAIL]")
    self.assertEqual(events[1]["event"], "tool_outcome")
    self.assertTrue(events[1]["outcome"]["checked"])

  def test_fetch_secret_env_fallback_rejects_placeholders(self) -> None:
    env_key = "BOARDLENS_TEST_SECRET_KEY"
    prev = os.environ.get(env_key)
    try:
      os.environ[env_key] = "your-api-key-here"
      self.assertIsNone(fetch_secret("", env_key))
      os.environ[env_key] = "demo-non-placeholder-token"
      self.assertEqual(fetch_secret("", env_key), "demo-non-placeholder-token")
    finally:
      if prev is None:
        os.environ.pop(env_key, None)
      else:
        os.environ[env_key] = prev

  def test_memory_store_trends_and_async_consolidation(self) -> None:
    configure_logging("ERROR")

    def make_report(paper_id: str, awarded: float) -> MockPaperReport:
      ev = validate_and_score_question(
          "1",
          4.0,
          [{
              "step_id": "s1",
              "description": "Concept",
              "max_marks": 4.0,
              "awarded_marks": awarded,
              "is_correct": awarded == 4.0,
              "error_bucket": "none" if awarded == 4.0 else "missing_keyword",
              "missing_keywords": [] if awarded == 4.0 else ["unidirectional"],
          }],
          section="A",
          topic="Ecology",
      )["evaluation"]
      raw = audit_cover_grid_and_totals(
          "student_demo_01", "Science", paper_id, "home_mock", [ev]
      )["report"]
      return MockPaperReport.model_validate(raw)

    with tempfile.TemporaryDirectory() as tmp:
      store = MockHistoryStore(Path(tmp) / "hist.db")
      self.assertEqual(store.compute_trends("student_demo_01", "Science")["attempt_count"], 0)
      store.save_attempt(make_report("m1", 2.0))
      store.save_attempt(make_report("m2", 3.0))

      async def run_async_check() -> None:
        task = schedule_memory_consolidation(store, "student_demo_01", "Science")
        self.assertIsNotNone(task)
        assert task is not None
        await task

      asyncio.run(run_async_check())
      trends = store.compute_trends("student_demo_01", "Science")
      self.assertEqual(trends["attempt_count"], 2)
      self.assertEqual(trends["percentage_delta"], 25.0)
      self.assertEqual(trends["recurring_missing_keywords"][0]["keyword"], "unidirectional")
      self.assertEqual(trends["recurring_missing_keywords"][0]["misses"], 2)

      mem = store.get_consolidated_memory("student_demo_01", "Science")
      self.assertIsNotNone(mem)
      assert mem is not None
      self.assertEqual(mem["attempt_count"], 2)
      self.assertIn("Ecology", mem["summary_text"])


if __name__ == "__main__":
  unittest.main()
