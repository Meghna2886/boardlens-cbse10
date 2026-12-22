"""v1 Multimodal image/PDF handwriting OCR and structured JSON/text intake.

Uses Gemini native multimodal vision (`google-genai`) to transcribe handwritten
CBSE Class 10 answer sheets (PDFs, PNG, JPG/JPEG, WEBP) including:
  - Question numbers & sub-parts from the left columnar margin
  - Mathematical & chemical formulas as LaTeX
  - Diagram outlines, labels, and directional arrows
  - Ignoring crossed-out rough work while preserving exact student wording
  - Optional red-ink human evaluator marks in `teacher_audit` mode

Large PDFs are automatically split into manageable page chunks (default 4 pages)
when `pypdf` is installed, and files exceeding `ocr_max_inline_bytes` switch to
the Gemini Files API. Any answer with `ocr_confidence` below the configured
threshold (default 0.80) is flagged for parent HITL verification.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from boardlens_agent.config import Settings, get_gemini_api_key, get_settings
from boardlens_agent.observability import redact_payload, redact_pii, trace_intent_and_outcome
from boardlens_agent.prompts import OCR_EXTRACTION_PROMPT
from boardlens_agent.schemas import CoverPageMetadata, EvaluationMode, ExtractedAnswer, ExtractedAnswerSheet, SectionCoverTotal


class _PageRangeError(ValueError):
  """Internal sentinel distinguishing page-range validation errors from API errors."""

try:
  from google.adk.tools.tool_context import ToolContext
except ImportError:  # pragma: no cover - optional when ADK is not installed
  ToolContext = Any  # type: ignore[misc,assignment]

SUPPORTED_IMAGE_MIME: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
SUPPORTED_PDF_MIME = "application/pdf"
SUPPORTED_TEXT_EXTS = frozenset({".json", ".txt", ".md"})


def detect_media_mime_type(file_path: str | Path) -> str | None:
  """Returns the supported MIME type for an image or PDF path, or None."""
  ext = Path(file_path).suffix.lower()
  if ext == ".pdf":
    return SUPPORTED_PDF_MIME
  return SUPPORTED_IMAGE_MIME.get(ext)


def parse_page_range(page_range: str, total_pages: int) -> list[int]:
  """Parses a 1-based page range string such as '1-4,7' into sorted indices.

  Args:
    page_range: Comma-separated 1-based page numbers or inclusive `start-end`
      ranges.
    total_pages: Total number of pages available in the PDF.

  Returns:
    Sorted list of unique 1-based page numbers.

  Raises:
    ValueError: If syntax is invalid or any page falls outside `1..total_pages`.
  """
  if not page_range.strip():
    return list(range(1, total_pages + 1))

  pages: set[int] = set()
  for token in page_range.split(","):
    part = token.strip()
    if not part:
      continue
    if "-" in part:
      pieces = part.split("-")
      if len(pieces) != 2 or not pieces[0].isdigit() or not pieces[1].isdigit():
        raise ValueError(f"Invalid page range segment: '{part}'.")
      start, end = int(pieces[0]), int(pieces[1])
      if start > end or start < 1 or end > total_pages:
        raise ValueError(
            f"Page range '{part}' is out of bounds for {total_pages} page(s)."
        )
      pages.update(range(start, end + 1))
    else:
      if not part.isdigit():
        raise ValueError(f"Invalid page number: '{part}'.")
      num = int(part)
      if num < 1 or num > total_pages:
        raise ValueError(
            f"Page {num} is out of bounds for {total_pages} page(s)."
        )
      pages.add(num)
  return sorted(pages)


def plan_pdf_chunks(
    pages: list[int], pages_per_chunk: int = 4
) -> list[list[int]]:
  """Groups 1-based PDF page numbers into consecutive fixed-size chunks."""
  if pages_per_chunk < 1:
    raise ValueError("pages_per_chunk must be >= 1.")
  return [
      pages[i : i + pages_per_chunk]
      for i in range(0, len(pages), pages_per_chunk)
  ]


def _extract_pdf_chunk_bytes(
    pdf_path: Path, page_numbers: list[int]
) -> bytes:
  """Writes the requested 1-based pages of `pdf_path` to an in-memory PDF."""
  from pypdf import PdfReader, PdfWriter  # pylint: disable=import-outside-toplevel

  reader = PdfReader(str(pdf_path))
  writer = PdfWriter()
  for page_num in page_numbers:
    writer.add_page(reader.pages[page_num - 1])
  buffer = io.BytesIO()
  writer.write(buffer)
  return buffer.getvalue()


def _create_genai_client(settings: Settings) -> Any:
  """Instantiates a `google.genai.Client` using Vertex AI or API key auth."""
  from google import genai  # pylint: disable=import-outside-toplevel

  if settings.use_vertexai and settings.gcp_project:
    return genai.Client(
        vertexai=True,
        project=settings.gcp_project,
        location=settings.gcp_location,
    )
  api_key = get_gemini_api_key(settings)
  if not api_key:
    raise RuntimeError(
        "No Gemini API key found. Set GEMINI_API_KEY in .env (or configure "
        "GOOGLE_GENAI_USE_VERTEXAI=TRUE with GOOGLE_CLOUD_PROJECT)."
    )
  return genai.Client(api_key=api_key)


def _call_gemini_vision_ocr(
    media_bytes: bytes,
    mime_type: str,
    model_name: str,
    mode: EvaluationMode,
    section_filter: str,
    page_hint: list[int],
    settings: Settings,
    genai_client: Any | None = None,
) -> ExtractedAnswerSheet:
  """Invokes Gemini multimodal `generate_content` with structured JSON output."""
  from google.genai import types  # pylint: disable=import-outside-toplevel

  client = genai_client or _create_genai_client(settings)
  user_instruction = (
      f"Evaluation mode: {mode}.\n"
      f"Section focus: {section_filter or 'ALL'}.\n"
      f"Attached page number(s): {page_hint or [1]}.\n"
      "Transcribe all active student answers visible in the attached media "
      "and return JSON conforming strictly to ExtractedAnswerSheet."
  )

  if len(media_bytes) > settings.ocr_max_inline_bytes:
    uploaded = client.files.upload(
        file=io.BytesIO(media_bytes),
        config={"mime_type": mime_type},
    )
    contents: list[Any] = [uploaded, OCR_EXTRACTION_PROMPT, user_instruction]
  else:
    media_part = types.Part.from_bytes(data=media_bytes, mime_type=mime_type)
    contents = [media_part, OCR_EXTRACTION_PROMPT, user_instruction]

  response = client.models.generate_content(
      model=model_name,
      contents=contents,
      config=types.GenerateContentConfig(
          temperature=0.0,
          response_mime_type="application/json",
          response_schema=ExtractedAnswerSheet,
      ),
  )

  parsed = getattr(response, "parsed", None)
  if isinstance(parsed, ExtractedAnswerSheet):
    return parsed
  raw_text = getattr(response, "text", "") or ""
  return ExtractedAnswerSheet.model_validate_json(raw_text)


def _sanitize_extracted_sheet(sheet: ExtractedAnswerSheet) -> ExtractedAnswerSheet:
  """Applies PII redaction across all extracted strings and metadata."""
  raw = redact_payload(sheet.model_dump(mode="json"))
  return ExtractedAnswerSheet.model_validate(raw)


def _merge_chunk_sheets(
    source_type: str,
    source_files: list[str],
    mode: EvaluationMode,
    student_alias: str,
    subject: str,
    paper_id: str,
    chunks: list[ExtractedAnswerSheet],
) -> ExtractedAnswerSheet:
  """Merges multi-page OCR chunk outputs while keeping answers ordered."""
  merged_answers: dict[str, ExtractedAnswer] = {}
  order: list[str] = []
  warnings: list[str] = []
  cover_meta = CoverPageMetadata(
      student_alias=redact_pii(student_alias),
      subject=subject,
      paper_id=paper_id,
  )

  merged_section_totals: dict[str, float] = {}
  for chunk in chunks:
    warnings.extend(chunk.extraction_warnings)
    if chunk.metadata.cover_grid_section_totals:
      for entry in chunk.metadata.cover_grid_section_totals:
        merged_section_totals[entry.section] = entry.marks
    if chunk.metadata.cover_grid_grand_total is not None:
      cover_meta.cover_grid_grand_total = chunk.metadata.cover_grid_grand_total

    for ans in chunk.answers:
      key = ans.question_number.strip().upper()
      if key not in merged_answers:
        merged_answers[key] = ans
        order.append(key)
      else:
        existing = merged_answers[key]
        # Stitch answers that spill across consecutive scanned pages.
        combined_text = (
            f"{existing.transcribed_text}\n{ans.transcribed_text}"
        ).strip()
        existing.transcribed_text = combined_text
        existing.page_numbers = sorted(
            set(existing.page_numbers) | set(ans.page_numbers)
        )
        existing.formulas_latex.extend(ans.formulas_latex)
        existing.ocr_confidence = min(
            existing.ocr_confidence, ans.ocr_confidence
        )
        if ans.ambiguity_reason and not existing.ambiguity_reason:
          existing.ambiguity_reason = ans.ambiguity_reason
        if ans.diagram.has_diagram and not existing.diagram.has_diagram:
          existing.diagram = ans.diagram
        if (
            ans.evaluator_red_ink_marks is not None
            and existing.evaluator_red_ink_marks is None
        ):
          existing.evaluator_red_ink_marks = ans.evaluator_red_ink_marks

  cover_meta.cover_grid_section_totals = [
      SectionCoverTotal(section=sec, marks=marks)
      for sec, marks in merged_section_totals.items()
  ]

  return _sanitize_extracted_sheet(
      ExtractedAnswerSheet(
          source_type=source_type,  # type: ignore[arg-type]
          source_files=source_files,
          mode=mode,
          metadata=cover_meta,
          answers=[merged_answers[k] for k in order],
          extraction_warnings=warnings,
      )
  )


def run_media_transcription(
    file_paths: list[str],
    mode: EvaluationMode = "home_mock",
    subject: str = "Science",
    paper_id: str = "mock_01",
    student_alias: str = "student_demo_01",
    section_filter: str = "",
    page_range: str = "",
    escalate_low_confidence: bool = True,
    settings: Settings | None = None,
    ocr_fn: Any | None = None,
) -> dict[str, Any]:
  """Internal runner for multimodal PDF/image transcription with DI hooks.

  Exposed separately from `transcribe_answer_sheet_media` so the ADK tool
  signature stays strictly JSON-serializable for automatic function calling.
  """
  cfg = settings or get_settings()
  ocr_callable = ocr_fn or _call_gemini_vision_ocr

  with trace_intent_and_outcome(
      "transcribe_answer_sheet_media",
      "Transcribe handwritten PDF/image answer sheet via multimodal Gemini OCR",
      attributes={
          "file_count": len(file_paths),
          "mode": mode,
          "subject": subject,
          "paper_id": paper_id,
      },
  ) as outcome:
    if not file_paths:
      outcome["status"] = "error"
      return {
          "status": "error",
          "error_code": "NO_FILES_PROVIDED",
          "message": "file_paths cannot be empty.",
          "recovery_hint": (
              "Pass at least one PDF or image path (e.g., "
              "['private_mocks/mock_01_scan.pdf']), or call "
              "load_structured_mock_paper for JSON/text inputs."
          ),
      }

    resolved_paths: list[tuple[Path, str]] = []
    for raw_path in file_paths:
      path = Path(raw_path).expanduser()
      if not path.is_file():
        outcome["status"] = "error"
        return {
            "status": "error",
            "error_code": "FILE_NOT_FOUND",
            "message": f"Media file does not exist: {path.name}",
            "recovery_hint": (
                "Verify the file path and ensure the scanned PDF or image is "
                "saved locally (recommended folder: private_mocks/)."
            ),
        }
      mime = detect_media_mime_type(path)
      if mime is None:
        ext = path.suffix.lower()
        hint = (
            "Use load_structured_mock_paper for .json/.txt/.md files."
            if ext in SUPPORTED_TEXT_EXTS
            else "Supported media formats: .pdf, .png, .jpg, .jpeg, .webp."
        )
        outcome["status"] = "error"
        return {
            "status": "error",
            "error_code": "UNSUPPORTED_MEDIA_TYPE",
            "message": f"Unsupported file extension '{ext}' for {path.name}.",
            "recovery_hint": hint,
        }
      resolved_paths.append((path, mime))

    chunk_results: list[ExtractedAnswerSheet] = []
    escalated_chunks = 0
    source_type = (
        "pdf"
        if any(mime == SUPPORTED_PDF_MIME for _, mime in resolved_paths)
        else "image"
    )

    try:
      page_cursor = 1
      for path, mime in resolved_paths:
        if mime == SUPPORTED_PDF_MIME:
          pdf_chunks: list[tuple[bytes, list[int]]] = []
          try:
            from pypdf import PdfReader  # pylint: disable=import-outside-toplevel

            total_pages = len(PdfReader(str(path)).pages)
            try:
              selected = parse_page_range(page_range, total_pages)
            except ValueError as exc:
              raise _PageRangeError(str(exc)) from exc
            if len(selected) > cfg.ocr_pdf_pages_per_chunk or page_range.strip():
              for group in plan_pdf_chunks(selected, cfg.ocr_pdf_pages_per_chunk):
                pdf_chunks.append((_extract_pdf_chunk_bytes(path, group), group))
            else:
              pdf_chunks.append((path.read_bytes(), selected))
          except ImportError:
            if page_range.strip():
              raise _PageRangeError(
                  "page_range requires 'pypdf'. Install requirements.txt or "
                  "omit page_range to transcribe the full PDF."
              )
            pdf_chunks.append((path.read_bytes(), [page_cursor]))

          for chunk_bytes, pages in pdf_chunks:
            sheet = ocr_callable(
                media_bytes=chunk_bytes,
                mime_type=mime,
                model_name=cfg.ocr_model,
                mode=mode,
                section_filter=section_filter,
                page_hint=pages,
                settings=cfg,
            )
            if (
                escalate_low_confidence
                and sheet.flagged_for_parent_review(cfg.ocr_confidence_threshold)
                and cfg.ocr_fallback_model != cfg.ocr_model
            ):
              sheet = ocr_callable(
                  media_bytes=chunk_bytes,
                  mime_type=mime,
                  model_name=cfg.ocr_fallback_model,
                  mode=mode,
                  section_filter=section_filter,
                  page_hint=pages,
                  settings=cfg,
              )
              escalated_chunks += 1
            chunk_results.append(sheet)
            page_cursor = max(pages) + 1
        else:
          img_bytes = path.read_bytes()
          sheet = ocr_callable(
              media_bytes=img_bytes,
              mime_type=mime,
              model_name=cfg.ocr_model,
              mode=mode,
              section_filter=section_filter,
              page_hint=[page_cursor],
              settings=cfg,
          )
          if (
              escalate_low_confidence
              and sheet.flagged_for_parent_review(cfg.ocr_confidence_threshold)
              and cfg.ocr_fallback_model != cfg.ocr_model
          ):
            sheet = ocr_callable(
                media_bytes=img_bytes,
                mime_type=mime,
                model_name=cfg.ocr_fallback_model,
                mode=mode,
                section_filter=section_filter,
                page_hint=[page_cursor],
                settings=cfg,
            )
            escalated_chunks += 1
          chunk_results.append(sheet)
          page_cursor += 1
    except _PageRangeError as exc:
      outcome["status"] = "error"
      return {
          "status": "error",
          "error_code": "INVALID_PAGE_RANGE",
          "message": str(exc),
          "recovery_hint": (
              "Provide a valid 1-based page range such as '1-4' or '1-3,6'."
          ),
      }
    except Exception as exc:  # pylint: disable=broad-exception-caught
      outcome["status"] = "error"
      return {
          "status": "error",
          "error_code": "OCR_EXECUTION_FAILED",
          "message": redact_pii(str(exc)),
          "recovery_hint": (
              "Confirm google-genai is installed and GEMINI_API_KEY (or "
              "Vertex AI credentials) is configured, then retry. For quick "
              "offline runs, use load_structured_mock_paper with JSON input."
          ),
      }

    merged = _merge_chunk_sheets(
        source_type=source_type,
        source_files=[p.name for p, _ in resolved_paths],
        mode=mode,
        student_alias=student_alias,
        subject=subject,
        paper_id=paper_id,
        chunks=chunk_results,
    )
    flagged = merged.flagged_for_parent_review(cfg.ocr_confidence_threshold)
    outcome["answers_extracted"] = len(merged.answers)
    outcome["flagged_count"] = len(flagged)
    outcome["escalated_chunks"] = escalated_chunks

    return {
        "status": "ok",
        "chunks_processed": len(chunk_results),
        "escalated_to_pro_chunks": escalated_chunks,
        "confidence_threshold": cfg.ocr_confidence_threshold,
        "needs_parent_hitl": bool(flagged),
        "flagged_for_review": [
            {
                "question_number": ans.question_number,
                "ocr_confidence": ans.ocr_confidence,
                "ambiguity_reason": ans.ambiguity_reason or "Low confidence",
                "transcribed_text": ans.transcribed_text,
            }
            for ans in flagged
        ],
        "extracted_sheet": merged.model_dump(mode="json"),
    }


def transcribe_answer_sheet_media(
    file_paths: list[str],
    mode: EvaluationMode = "home_mock",
    subject: str = "Science",
    paper_id: str = "mock_01",
    student_alias: str = "student_demo_01",
    section_filter: str = "",
    page_range: str = "",
    escalate_low_confidence: bool = True,
) -> dict[str, Any]:
  """Transcribes handwritten CBSE answer-sheet PDFs or images into structured JSON.

  Supports multi-page PDFs (automatically chunked when `pypdf` is installed)
  and ordered lists of PNG/JPG/WEBP page photos. Applies PII redaction to all
  extracted text and flags any answer below `ocr_confidence_threshold` for
  Human-in-the-Loop parent review before grading.

  Args:
    file_paths: One or more local paths to PDF or image files of the answer
      sheet (ordered by page when passing multiple images).
    mode: `'home_mock'` for fresh student papers, or `'teacher_audit'` to also
      extract red-ink human evaluator marks and margin notes.
    subject: Subject name (e.g., `'Science'`, `'Mathematics'`).
    paper_id: Unique identifier for this mock paper (e.g., `'mock_03'`).
    student_alias: Anonymized student identifier (never pass a real name).
    section_filter: Optional section focus (e.g., `'A'`, `'B'`, `'C'`).
    page_range: Optional 1-based page range when transcribing a single PDF
      (e.g., `'1-6,9'`). Leave empty for all pages.
    escalate_low_confidence: When True, re-runs any chunk containing an answer
      below `ocr_confidence_threshold` using the higher-accuracy Pro model.

  Returns:
    Dictionary with `status`, `extracted_sheet`, `flagged_for_review`,
    `needs_parent_hitl`, and `chunks_processed` (or a guided error dict).
  """
  return run_media_transcription(
      file_paths=file_paths,
      mode=mode,
      subject=subject,
      paper_id=paper_id,
      student_alias=student_alias,
      section_filter=section_filter,
      page_range=page_range,
      escalate_low_confidence=escalate_low_confidence,
  )


def load_structured_mock_paper(file_path: str) -> dict[str, Any]:
  """Loads a structured JSON or plain-text mock paper alongside answer text.

  Args:
    file_path: Path to a `.json`, `.txt`, or `.md` synthetic or local mock file.

  Returns:
    Dictionary containing validated mock-paper payload (or guided error dict).
  """
  with trace_intent_and_outcome(
      "load_structured_mock_paper",
      "Load and sanitize structured JSON/text mock paper input",
      attributes={"file_name": Path(file_path).name},
  ) as outcome:
    path = Path(file_path).expanduser()
    if not path.is_file():
      outcome["status"] = "error"
      return {
          "status": "error",
          "error_code": "FILE_NOT_FOUND",
          "message": f"Mock paper file not found: {path.name}",
          "recovery_hint": (
              "Pass a valid path such as "
              "'data/sample_mocks/mock_01_science_synthetic.json'."
          ),
      }

    ext = path.suffix.lower()
    if ext == ".json":
      try:
        raw = json.loads(path.read_text(encoding="utf-8"))
      except json.JSONDecodeError as exc:
        outcome["status"] = "error"
        return {
            "status": "error",
            "error_code": "INVALID_JSON",
            "message": f"Failed to parse JSON in {path.name}: {exc}",
            "recovery_hint": "Fix the JSON syntax or provide a plain .txt file.",
        }
      sanitized = redact_payload(raw)
      outcome["question_count"] = len(sanitized.get("questions", []))
      return {"status": "ok", "source_type": "json", "payload": sanitized}

    if ext in {".txt", ".md"}:
      content = redact_pii(path.read_text(encoding="utf-8"))
      outcome["char_count"] = len(content)
      return {
          "status": "ok",
          "source_type": "text",
          "file_name": path.name,
          "raw_text": content,
      }

    outcome["status"] = "error"
    return {
        "status": "error",
        "error_code": "UNSUPPORTED_TEXT_FORMAT",
        "message": f"Unsupported file extension '{ext}'.",
        "recovery_hint": (
            "Use transcribe_answer_sheet_media for PDF/image scans, or supply "
            "a .json, .txt, or .md file."
        ),
    }


def review_low_confidence_ocr(
    flagged_items: list[dict[str, Any]],
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
  """Pauses via ADK HITL confirmation so a parent verifies ambiguous OCR text.

  Args:
    flagged_items: List of low-confidence extracted answer dicts containing
      `question_number`, `ocr_confidence`, `ambiguity_reason`, and
      `transcribed_text`.
    tool_context: Optional ADK `ToolContext` exposing `request_confirmation` and
      `tool_confirmation`.

  Returns:
    Confirmation status dictionary (`approved`, `pending_confirmation`, or
    `rejected`) including any parent-edited text overrides.
  """
  with trace_intent_and_outcome(
      "review_low_confidence_ocr",
      "Request parent verification for low-confidence handwritten OCR items",
      attributes={"flagged_count": len(flagged_items)},
  ) as outcome:
    if not flagged_items:
      return {
          "status": "approved",
          "message": "No low-confidence OCR items require review.",
          "overrides": {},
      }

    if tool_context is not None and hasattr(
        tool_context, "request_confirmation"
    ):
      confirmation = getattr(tool_context, "tool_confirmation", None)
      if confirmation is None:
        tool_context.request_confirmation(
            hint=(
                f"Please verify {len(flagged_items)} low-confidence handwritten "
                "transcription(s) against the physical notebook before grading."
            ),
            payload={"flagged_items": flagged_items, "overrides": {}},
        )
        outcome["status"] = "pending_confirmation"
        return {
            "status": "pending_confirmation",
            "message": "Waiting for parent to confirm OCR transcriptions.",
            "flagged_items": flagged_items,
        }
      if not getattr(confirmation, "confirmed", False):
        outcome["status"] = "rejected"
        return {
            "status": "rejected",
            "message": (
                "Parent rejected the OCR transcription. Re-upload a clearer "
                "photo/scan or pass corrected text for the flagged questions."
            ),
        }
      payload = getattr(confirmation, "payload", None) or {}
      return {
          "status": "approved",
          "message": "Parent confirmed OCR transcriptions.",
          "overrides": redact_payload(payload.get("overrides", {})),
      }

    outcome["status"] = "pending_confirmation"
    return {
        "status": "pending_confirmation",
        "message": (
            "Interactive confirmation channel unavailable. Return these "
            "flagged items to the parent and ask for confirmation before grading."
        ),
        "flagged_items": flagged_items,
    }
