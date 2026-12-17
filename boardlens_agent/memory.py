"""Persistent SQLite mock-paper store and asynchronous memory consolidation.

Stores anonymized mock-paper attempts across sessions so parents can coach
their child longitudinally (`Mock 1 -> Mock 2 -> Mock 3`). Expensive or
secondary weakness-profile summarization runs asynchronously in the background
so the user never waits for memory consolidation after approving a score.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

from boardlens_agent.observability import get_logger, redact_payload, redact_pii
from boardlens_agent.schemas import MockPaperReport

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS mock_attempts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  student_alias TEXT NOT NULL,
  subject TEXT NOT NULL,
  paper_id TEXT NOT NULL,
  mode TEXT NOT NULL,
  max_total REAL NOT NULL,
  raw_audited_total REAL NOT NULL,
  rounded_audited_total INTEGER NOT NULL,
  percentage REAL NOT NULL,
  human_evaluator_total REAL,
  ahe_audit_triggered INTEGER NOT NULL DEFAULT 0,
  section_totals_json TEXT NOT NULL,
  error_buckets_json TEXT NOT NULL,
  report_json TEXT NOT NULL,
  created_at TEXT NOT NULL,
  UNIQUE(student_alias, subject, paper_id)
);

CREATE TABLE IF NOT EXISTS consolidated_memory (
  student_alias TEXT NOT NULL,
  subject TEXT NOT NULL,
  attempt_count INTEGER NOT NULL,
  latest_percentage REAL NOT NULL,
  percentage_delta REAL NOT NULL,
  top_error_buckets_json TEXT NOT NULL,
  recurring_missing_keywords_json TEXT NOT NULL,
  weak_topics_json TEXT NOT NULL,
  summary_text TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (student_alias, subject)
);
"""


class MockHistoryStore:
  """SQLite-backed longitudinal store for anonymized mock-paper reports."""

  def __init__(self, db_path: str | Path = "./boardlens_history.db") -> None:
    self.db_path = Path(db_path)
    if str(self.db_path) != ":memory:":
      self.db_path.parent.mkdir(parents=True, exist_ok=True)
    self._logger = get_logger("boardlens.memory")
    self._init_db()

  def _connect(self) -> sqlite3.Connection:
    conn = sqlite3.connect(str(self.db_path))
    conn.row_factory = sqlite3.Row
    return conn

  def _init_db(self) -> None:
    with self._connect() as conn:
      conn.executescript(_SCHEMA_SQL)

  def save_attempt(self, report: MockPaperReport) -> dict[str, Any]:
    """Upserts a PII-redacted mock report into SQLite.

    Args:
      report: Validated `MockPaperReport` approved by the parent.

    Returns:
      Metadata dict describing the persisted record.
    """
    now = datetime.now(timezone.utc).isoformat()
    safe_report = redact_payload(report.model_dump(mode="json"))
    safe_alias = redact_pii(report.student_alias)
    with self._connect() as conn:
      conn.execute(
          """
          INSERT INTO mock_attempts (
            student_alias, subject, paper_id, mode, max_total,
            raw_audited_total, rounded_audited_total, percentage,
            human_evaluator_total, ahe_audit_triggered,
            section_totals_json, error_buckets_json, report_json, created_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
          ON CONFLICT(student_alias, subject, paper_id) DO UPDATE SET
            mode = excluded.mode,
            max_total = excluded.max_total,
            raw_audited_total = excluded.raw_audited_total,
            rounded_audited_total = excluded.rounded_audited_total,
            percentage = excluded.percentage,
            human_evaluator_total = excluded.human_evaluator_total,
            ahe_audit_triggered = excluded.ahe_audit_triggered,
            section_totals_json = excluded.section_totals_json,
            error_buckets_json = excluded.error_buckets_json,
            report_json = excluded.report_json,
            created_at = excluded.created_at
          """,
          (
              safe_alias,
              report.subject,
              report.paper_id,
              report.mode,
              report.max_total,
              report.raw_audited_total,
              report.rounded_audited_total,
              report.percentage,
              report.human_evaluator_total,
              int(report.ahe_audit_triggered),
              json.dumps(safe_report["section_totals"]),
              json.dumps(safe_report["error_bucket_marks_lost"]),
              json.dumps(safe_report),
              now,
          ),
      )
    return {
        "student_alias": safe_alias,
        "subject": report.subject,
        "paper_id": report.paper_id,
        "rounded_audited_total": report.rounded_audited_total,
        "max_total": report.max_total,
        "saved_at": now,
    }

  def list_attempts(
      self, student_alias: str, subject: str | None = None
  ) -> list[dict[str, Any]]:
    """Lists chronological mock attempts for a student."""
    query = "SELECT * FROM mock_attempts WHERE student_alias = ?"
    params: list[Any] = [student_alias]
    if subject:
      query += " AND LOWER(subject) = LOWER(?)"
      params.append(subject)
    query += " ORDER BY created_at ASC, id ASC"

    with self._connect() as conn:
      rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]

  def get_consolidated_memory(
      self, student_alias: str, subject: str
  ) -> dict[str, Any] | None:
    """Returns the latest consolidated weakness summary, if present."""
    with self._connect() as conn:
      row = conn.execute(
          """
          SELECT * FROM consolidated_memory
          WHERE student_alias = ? AND LOWER(subject) = LOWER(?)
          """,
          (student_alias, subject),
      ).fetchone()
    if row is None:
      return None
    data = dict(row)
    data["top_error_buckets"] = json.loads(data.pop("top_error_buckets_json"))
    data["recurring_missing_keywords"] = json.loads(
        data.pop("recurring_missing_keywords_json")
    )
    data["weak_topics"] = json.loads(data.pop("weak_topics_json"))
    return data

  def compute_trends(
      self, student_alias: str, subject: str
  ) -> dict[str, Any]:
    """Computes deterministic cross-mock trends and recurring mark leaks."""
    attempts = self.list_attempts(student_alias, subject=subject)
    if not attempts:
      return {
          "student_alias": student_alias,
          "subject": subject,
          "attempt_count": 0,
          "score_history": [],
          "percentage_delta": 0.0,
          "top_error_buckets": [],
          "recurring_missing_keywords": [],
          "weak_topics": [],
      }

    score_history: list[dict[str, Any]] = []
    bucket_totals: dict[str, float] = {}
    keyword_counts: dict[str, int] = {}
    topic_lost: dict[str, float] = {}

    for row in attempts:
      score_history.append({
          "paper_id": row["paper_id"],
          "rounded_total": row["rounded_audited_total"],
          "raw_total": row["raw_audited_total"],
          "max_total": row["max_total"],
          "percentage": row["percentage"],
          "created_at": row["created_at"],
      })
      buckets = json.loads(row["error_buckets_json"])
      for bucket, lost in buckets.items():
        bucket_totals[bucket] = round(bucket_totals.get(bucket, 0.0) + lost, 2)

      report = json.loads(row["report_json"])
      for ev in report.get("evaluations", []):
        topic = (ev.get("topic") or ev.get("section") or "General").strip()
        lost_q = round(ev["max_marks"] - ev["awarded_marks"], 2)
        if lost_q > 0:
          topic_lost[topic] = round(topic_lost.get(topic, 0.0) + lost_q, 2)
        for step in ev.get("steps", []):
          for kw in step.get("missing_keywords", []):
            norm_kw = redact_pii(kw.strip().lower())
            if norm_kw:
              keyword_counts[norm_kw] = keyword_counts.get(norm_kw, 0) + 1

    latest_pct = score_history[-1]["percentage"]
    prev_pct = (
        score_history[-2]["percentage"] if len(score_history) >= 2 else latest_pct
    )
    delta = round(latest_pct - prev_pct, 2)

    top_buckets = [
        {"bucket": k, "total_marks_lost": v}
        for k, v in sorted(
            bucket_totals.items(), key=lambda item: item[1], reverse=True
        )
        if v > 0
    ]
    top_keywords = [
        {"keyword": k, "misses": v}
        for k, v in sorted(
            keyword_counts.items(), key=lambda item: item[1], reverse=True
        )[:10]
    ]
    weak_topics = [
        {"topic": k, "total_marks_lost": v}
        for k, v in sorted(
            topic_lost.items(), key=lambda item: item[1], reverse=True
        )[:6]
    ]

    return {
        "student_alias": student_alias,
        "subject": subject,
        "attempt_count": len(attempts),
        "latest_percentage": latest_pct,
        "percentage_delta": delta,
        "score_history": score_history,
        "top_error_buckets": top_buckets,
        "recurring_missing_keywords": top_keywords,
        "weak_topics": weak_topics,
    }

  def _write_consolidated_memory_sync(
      self, student_alias: str, subject: str
  ) -> dict[str, Any]:
    trends = self.compute_trends(student_alias, subject)
    if trends["attempt_count"] == 0:
      return trends

    lead_bucket = (
        trends["top_error_buckets"][0]["bucket"]
        if trends["top_error_buckets"]
        else "none"
    )
    lead_topic = (
        trends["weak_topics"][0]["topic"] if trends["weak_topics"] else "none"
    )
    summary = (
        f"Across {trends['attempt_count']} {subject} mock(s), latest score is "
        f"{trends['latest_percentage']:.1f}% "
        f"(delta {trends['percentage_delta']:+.1f}%). "
        f"Largest mark-loss bucket: {lead_bucket}. "
        f"Highest-priority topic to revise: {lead_topic}."
    )
    now = datetime.now(timezone.utc).isoformat()
    with self._connect() as conn:
      conn.execute(
          """
          INSERT INTO consolidated_memory (
            student_alias, subject, attempt_count, latest_percentage,
            percentage_delta, top_error_buckets_json,
            recurring_missing_keywords_json, weak_topics_json,
            summary_text, updated_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
          ON CONFLICT(student_alias, subject) DO UPDATE SET
            attempt_count = excluded.attempt_count,
            latest_percentage = excluded.latest_percentage,
            percentage_delta = excluded.percentage_delta,
            top_error_buckets_json = excluded.top_error_buckets_json,
            recurring_missing_keywords_json = excluded.recurring_missing_keywords_json,
            weak_topics_json = excluded.weak_topics_json,
            summary_text = excluded.summary_text,
            updated_at = excluded.updated_at
          """,
          (
              student_alias,
              subject,
              trends["attempt_count"],
              trends["latest_percentage"],
              trends["percentage_delta"],
              json.dumps(trends["top_error_buckets"]),
              json.dumps(trends["recurring_missing_keywords"]),
              json.dumps(trends["weak_topics"]),
              summary,
              now,
          ),
      )
    self._logger.info(
        "memory_consolidated",
        extra={
            "structured": {
                "event": "memory_consolidated",
                "student_alias": student_alias,
                "subject": subject,
                "attempt_count": trends["attempt_count"],
            }
        },
    )
    return {**trends, "summary_text": summary, "updated_at": now}

  async def consolidate_memory_async(
      self, student_alias: str, subject: str
  ) -> dict[str, Any]:
    """Runs memory consolidation off the event loop via `asyncio.to_thread`."""
    return await asyncio.to_thread(
        self._write_consolidated_memory_sync, student_alias, subject
    )


def schedule_memory_consolidation(
    store: MockHistoryStore, student_alias: str, subject: str
) -> asyncio.Task[dict[str, Any]] | None:
  """Schedules non-blocking async consolidation when an event loop is active."""
  try:
    loop = asyncio.get_running_loop()
  except RuntimeError:
    # Synchronous CLI/test context: update immediately so callers stay consistent.
    asyncio.run(store.consolidate_memory_async(student_alias, subject))
    return None
  return loop.create_task(store.consolidate_memory_async(student_alias, subject))
