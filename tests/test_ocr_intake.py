"""Unit tests for v1 multimodal OCR intake and structured mock-paper loading."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import tempfile
import unittest

from boardlens_agent.config import Settings
from boardlens_agent.observability import configure_logging
from boardlens_agent.schemas import (
    CoverPageMetadata,
    DiagramAssessment,
    ExtractedAnswer,
    ExtractedAnswerSheet,
)
from boardlens_agent.tools.ocr_intake import (
    detect_media_mime_type,
    load_structured_mock_paper,
    parse_page_range,
    plan_pdf_chunks,
    run_media_transcription,
    transcribe_answer_sheet_media,
)


class OcrIntakeTests(unittest.TestCase):

  @classmethod
  def setUpClass(cls) -> None:
    configure_logging("ERROR")

  def test_detect_media_mime_type(self) -> None:
    self.assertEqual(detect_media_mime_type("sheet.pdf"), "application/pdf")
    self.assertEqual(detect_media_mime_type("page1.PNG"), "image/png")
    self.assertEqual(detect_media_mime_type("page2.jpg"), "image/jpeg")
    self.assertEqual(detect_media_mime_type("page3.jpeg"), "image/jpeg")
    self.assertEqual(detect_media_mime_type("page4.webp"), "image/webp")
    self.assertIsNone(detect_media_mime_type("mock.json"))
    self.assertIsNone(detect_media_mime_type("notes.docx"))

  def test_parse_page_range(self) -> None:
    self.assertEqual(parse_page_range("", 4), [1, 2, 3, 4])
    self.assertEqual(parse_page_range("1-2, 4", 5), [1, 2, 4])
    self.assertEqual(parse_page_range("3-5,2-4", 6), [2, 3, 4, 5])
    for bad in ("0", "6", "4-2", "1-3-5", "abc"):
      with self.assertRaises(ValueError):
        parse_page_range(bad, 5)

  def test_plan_pdf_chunks(self) -> None:
    self.assertEqual(
        plan_pdf_chunks([1, 2, 3, 4, 5, 6, 7], pages_per_chunk=3),
        [[1, 2, 3], [4, 5, 6], [7]],
    )
    with self.assertRaises(ValueError):
      plan_pdf_chunks([1, 2], pages_per_chunk=0)

  def test_adk_tool_signature_hides_internal_hooks(self) -> None:
    params = set(inspect.signature(transcribe_answer_sheet_media).parameters)
    self.assertNotIn("settings", params)
    self.assertNotIn("ocr_fn", params)
    self.assertNotIn("_ocr_fn", params)
    self.assertIn("file_paths", params)
    self.assertIn("escalate_low_confidence", params)

  def test_transcribe_validation_errors(self) -> None:
    empty = run_media_transcription([])
    self.assertEqual(empty["status"], "error")
    self.assertEqual(empty["error_code"], "NO_FILES_PROVIDED")

    missing = run_media_transcription(["/nonexistent/path/scan.png"])
    self.assertEqual(missing["status"], "error")
    self.assertEqual(missing["error_code"], "FILE_NOT_FOUND")

    with tempfile.TemporaryDirectory() as tmp:
      json_file = Path(tmp) / "mock.json"
      json_file.write_text("{}", encoding="utf-8")
      wrong = run_media_transcription([str(json_file)])
      self.assertEqual(wrong["status"], "error")
      self.assertEqual(wrong["error_code"], "UNSUPPORTED_MEDIA_TYPE")
      self.assertIn("load_structured_mock_paper", wrong["recovery_hint"])

  def test_transcribe_cross_page_stitching_escalation_and_pii_redaction(
      self,
  ) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      p1 = Path(tmp) / "p1.jpg"
      p2 = Path(tmp) / "p2.jpg"
      p1.write_bytes(b"img-1")
      p2.write_bytes(b"img-2")

      calls: list[tuple[list[int], str]] = []

      def fake_ocr(*, page_hint, model_name, **_kwargs):
        calls.append((list(page_hint), model_name))
        if page_hint == [1]:
          return ExtractedAnswerSheet(
              source_type="image",
              metadata=CoverPageMetadata(
                  cover_grid_section_totals={"A": 4.0},
                  cover_grid_grand_total=16.5,
              ),
              answers=[
                  ExtractedAnswer(
                      question_number="7",
                      section="C",
                      page_numbers=[1],
                      transcribed_text="Student Name: Example Kid. 1/Rp = 1/4 + 1/6",
                      formulas_latex=[r"\frac{1}{R_p} = \frac{5}{12}"],
                      ocr_confidence=0.95,
                  )
              ],
          )
        # Page 2: Fast OCR model returns low confidence, fallback model resolves it to 0.89.
        if model_name == "gemini-3.5-flash-lite":
          return ExtractedAnswerSheet(
              source_type="image",
              answers=[
                  ExtractedAnswer(
                      question_number="7",
                      section="C",
                      page_numbers=[2],
                      transcribed_text="Rp = 2.? ohm",
                      ocr_confidence=0.58,
                      ambiguity_reason="Overwritten decimal digit",
                  )
              ],
          )
        return ExtractedAnswerSheet(
            source_type="image",
            answers=[
                ExtractedAnswer(
                    question_number="7",
                    section="C",
                    page_numbers=[2],
                    transcribed_text="Rp = 2.4 ohm",
                    formulas_latex=[r"R_p = 2.4\,\Omega"],
                    diagram=DiagramAssessment(
                        has_diagram=True,
                        outline_description="Parallel resistors",
                        labels_found=["4 ohm", "6 ohm"],
                        arrows_present=True,
                    ),
                    evaluator_red_ink_marks=1.5,
                    ocr_confidence=0.89,
                )
            ],
        )

      cfg = Settings(
          ocr_model="gemini-3.5-flash-lite",
          ocr_fallback_model="gemini-3.8-flash",
          ocr_confidence_threshold=0.80,
      )
      res = run_media_transcription(
          file_paths=[str(p1), str(p2)],
          mode="teacher_audit",
          settings=cfg,
          ocr_fn=fake_ocr,
          escalate_low_confidence=True,
      )
      self.assertEqual(res["status"], "ok")
      self.assertEqual(res["escalated_to_pro_chunks"], 1)
      self.assertFalse(res["needs_parent_hitl"])
      self.assertEqual(
          calls,
          [
              ([1], "gemini-3.5-flash-lite"),
              ([2], "gemini-3.5-flash-lite"),
              ([2], "gemini-3.8-flash"),
          ],
      )
      answers = res["extracted_sheet"]["answers"]
      self.assertEqual(len(answers), 1)
      stitched = answers[0]
      self.assertEqual(stitched["page_numbers"], [1, 2])
      self.assertEqual(stitched["ocr_confidence"], 0.89)
      self.assertEqual(len(stitched["formulas_latex"]), 2)
      self.assertTrue(stitched["diagram"]["has_diagram"])
      self.assertEqual(stitched["evaluator_red_ink_marks"], 1.5)
      self.assertNotIn("Example Kid", stitched["transcribed_text"])
      self.assertEqual(
          res["extracted_sheet"]["metadata"]["cover_grid_grand_total"], 16.5
      )
      self.assertEqual(
          res["extracted_sheet"]["metadata"]["cover_grid_section_totals"],
          [{"section": "A", "marks": 4.0}],
      )

  def test_extracted_schema_compatible_with_gemini_developer_api(self) -> None:
    def _contains_key(node: object, target: str) -> bool:
      if isinstance(node, dict):
        if target in node:
          return True
        return any(_contains_key(v, target) for v in node.values())
      if isinstance(node, list):
        return any(_contains_key(v, target) for v in node)
      return False

    schema = ExtractedAnswerSheet.model_json_schema()
    self.assertFalse(_contains_key(schema, "additionalProperties"))

  def test_ocr_value_error_not_misclassified_as_page_range_error(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      p1 = Path(tmp) / "p1.jpg"
      p1.write_bytes(b"img")

      def broken_ocr(**_kwargs):
        raise ValueError("Simulated Gemini schema error")

      res = run_media_transcription([str(p1)], ocr_fn=broken_ocr)
      self.assertEqual(res["status"], "error")
      self.assertEqual(res["error_code"], "OCR_EXECUTION_FAILED")

  def test_transcribe_no_escalation_flags_hitl(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      p1 = Path(tmp) / "p1.png"
      p1.write_bytes(b"img")

      def fake_ocr(**_kwargs):
        return ExtractedAnswerSheet(
            source_type="image",
            answers=[
                ExtractedAnswer(
                    question_number="3",
                    page_numbers=[1],
                    transcribed_text="Smudged text",
                    ocr_confidence=0.61,
                    ambiguity_reason="Blurry scan",
                )
            ],
        )

      res = run_media_transcription(
          file_paths=[str(p1)],
          escalate_low_confidence=False,
          ocr_fn=fake_ocr,
      )
      self.assertEqual(res["status"], "ok")
      self.assertEqual(res["escalated_to_pro_chunks"], 0)
      self.assertTrue(res["needs_parent_hitl"])
      self.assertEqual(len(res["flagged_for_review"]), 1)

  def test_load_structured_mock_paper(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      jpath = Path(tmp) / "sample.json"
      jpath.write_text(
          json.dumps({
              "note": "Contact parent@example.org, Roll No: 99887766",
              "questions": [],
          }),
          encoding="utf-8",
      )
      res = load_structured_mock_paper(str(jpath))
      self.assertEqual(res["status"], "ok")
      self.assertEqual(res["source_type"], "json")
      self.assertNotIn("parent@example.org", res["payload"]["note"])
      self.assertNotIn("99887766", res["payload"]["note"])

      tpath = Path(tmp) / "sample.txt"
      tpath.write_text("Q1: Mitochondria", encoding="utf-8")
      tres = load_structured_mock_paper(str(tpath))
      self.assertEqual(tres["status"], "ok")
      self.assertEqual(tres["source_type"], "text")

      bad_json = Path(tmp) / "bad.json"
      bad_json.write_text("{not valid", encoding="utf-8")
      self.assertEqual(
          load_structured_mock_paper(str(bad_json))["error_code"],
          "INVALID_JSON",
      )

      pdf_path = Path(tmp) / "scan.pdf"
      pdf_path.write_bytes(b"%PDF-1.4")
      self.assertEqual(
          load_structured_mock_paper(str(pdf_path))["error_code"],
          "UNSUPPORTED_TEXT_FORMAT",
      )


if __name__ == "__main__":
  unittest.main()
