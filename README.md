# BoardLens CBSE-10

**BoardLens CBSE-10** is a parent-facing, open-source **Agents for Good** evaluation and coaching assistant built with the [Google Agent Development Kit (ADK)](https://google.github.io/adk-docs/) and Gemini. It helps parents grade **CBSE Class 10** mock sample papers (or audit teacher-graded pre-board scripts) using official **0.5-mark value-point** bylaws, **image/PDF handwriting OCR**, deterministic arithmetic checks, and longitudinal cross-mock coaching.

> **Privacy & Synthetic Data Notice:** Every sample paper and evaluation case bundled in this repository is **100% synthetic** (`Demo Public School`, `student_demo_01`). No real student scripts, names, roll numbers, school names, or API keys are included. Real home scans belong strictly inside the gitignored `private_mocks/` directory.

---

## Two Operating Modes

| Mode | Input | Output |
| :--- | :--- | :--- |
| **`home_mock`** | Fresh student answer sheet (scanned PDF, page photos, or JSON/text) | 0.5-mark value-point breakdown, half-up rounded total (e.g., `66.5 -> 67`), `Easiest Quick-Win Marks`, longitudinal delta vs. prior mocks, and a warm 10-minute parent conversation guide. |
| **`teacher_audit`** | Same + human evaluator red-ink marks & optional cover-page grid | Comparative sheet flagging both **`strict_bias`** (excessive penalty) and **`lenient_bias`** (hidden board-exam risk), cover-grid totaling discrepancies, and Assistant Head Examiner (AHE) oversight triggers (`>= 90%`, `<= 33%`, unassessed questions, or `|human - audited| >= 0.5`). |

---

## Architecture

BoardLens mirrors CBSE's multi-tier oversight model using an ADK `LlmAgent` coordinator delegating to a resumable OCR Intake agent followed by a 3-stage `SequentialAgent`, with strategic Gemini model routing (`gemini-3.5-flash-lite` for fast intake/compaction/coaching, `gemini-3.8-flash` for deep step-marking/E.C.O./AHE auditing and OCR fallback), resumable HITL checkpoints, ADK context caching, and deterministic Python scoring tools so the LLM never invents invalid fractions or addition errors.

```mermaid
flowchart TD
    Parent["Parent (PDF / Page Photos / JSON / Text)"] --> Coord["boardlens_coordinator<br/>(gemini-3.5-flash-lite)"]
    Coord --> Intake["1. intake_parser_agent<br/>(gemini-3.5-flash-lite)<br/>PDF/Image OCR or JSON/Text"]
    Intake -. "Confidence < 0.80<br/>(after 3.8-flash retry)" .-> HITL1["HITL: review_low_confidence_ocr"]
    Intake --> Pipe["cbse_evaluation_pipeline (SequentialAgent)"]

    subgraph Pipe
        direction TB
        Eval["2. value_point_evaluator_agent<br/>(gemini-3.8-flash)<br/>0.5-mark steps, E.C.O., alt methods"] --> AHE["3. ahe_auditor_agent<br/>(gemini-3.8-flash)<br/>Totals, half-up rounding, bias"]
        AHE --> Coach["4. parent_coach_agent<br/>(gemini-3.5-flash-lite)<br/>Trends & 10-min brief"]
    end

    Coach -. "Before DB write" .-> HITL2["HITL: save_mock_attempt_with_confirmation"]
    HITL2 --> DB[("SQLite History &<br/>Async Consolidated Memory")]
    Coord <--> Sess[("ADK DatabaseSessionService +<br/>EventsCompactionConfig + ContextCacheConfig")]
```

### v1 Image/PDF Handwriting OCR Pipeline

- **Supported inputs:** `.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp` via `transcribe_answer_sheet_media` (plus `.json`, `.txt`, `.md` via `load_structured_mock_paper`).
- **Transport:** Sends payloads `<= 18 MB` inline via `types.Part.from_bytes` and automatically switches larger files to the Gemini Files API (`client.files.upload`).
- **Multi-page PDF chunking & stitching:** Splits long PDFs into 4-page chunks (configurable via `BOARDLENS_OCR_PDF_PAGES_PER_CHUNK` when `pypdf` is installed, with optional `page_range` such as `"1-4,7"`) and stitches answers that spill across consecutive pages by `question_number`.
- **Structured extraction (`ExtractedAnswerSheet`):** Captures left-margin question numbers, verbatim active text (ignoring crossed-out rough work without silently fixing grammar/units), LaTeX math/chemical formulas, diagram outlines/labels/arrows, and optional red-ink evaluator marks (`teacher_audit` mode).
- **Confidence escalation + HITL:** Any chunk containing an answer with `ocr_confidence < 0.80` (or an `ambiguity_reason`) automatically escalates from `gemini-3.5-flash-lite` to `gemini-3.8-flash`. Anything still below `0.80` pauses via ADK `ToolContext.request_confirmation` (`review_low_confidence_ocr`) so the parent can verify against the physical notebook before grading.

---

## Engineering Design Highlights

| Pillar | Implementation |
| :--- | :--- |
| **Tool & Interface Design** | 9 typed tools in `boardlens_agent/tools/` with detailed docstrings, strict Pydantic v2 0.5-mark schemas (`schemas.py`), guided error responses (`error_code` + `recovery_hint`), and sanitized ADK signatures (internal DI hooks, `db_path`, and HITL bypass flags are kept out of LLM-facing signatures). |
| **Context & Memory** | Explicit CBSE persona constitutions (`prompts.py`), ADK `App` with `EventsCompactionConfig` + `LlmEventSummarizer` (`agent.py`), persistent `DatabaseSessionService` (`main.py`), SQLite `MockHistoryStore`, and non-blocking `asyncio.to_thread` memory consolidation (`memory.py`). |
| **Orchestration & Logic** | Coordinator + 4-stage `SequentialAgent` (`agent.py`), tiered fast/reasoning Gemini model routing (`config.py`), `before_model_callback` / `after_model_callback` for PII scrubbing, prompt-injection blocking, tone safety, and non-0.5 fraction detection (`callbacks.py`), and resumable HITL gates (`ResumabilityConfig(is_resumable=True)`). |
| **Observability & Tracing** | Single-line structured JSON logging (`JsonLogFormatter`), paired `tool_intent` / `tool_outcome` events with latency, OpenTelemetry spans (`trace_intent_and_outcome`), and regex-based PII redaction that protects scientific constants (`300000000 m/s`, `6.02214076`) while scrubbing names, schools, roll numbers, emails, phones, and API keys (`observability.py`). |
| **Infrastructure & CI/CD** | Deterministic golden evaluation suite (`eval/run_eval.py`), 4 `unittest` suites (`tests/`), GCP Secret Manager integration with env-var fallback (`config.py`), Terraform Cloud Run v2 + Artifact Registry + least-privilege IAM IaC (`infra/`), `Dockerfile`, GitHub Actions CI (`.github/workflows/ci.yml`), and a public-hygiene gate (`scripts/check_public_hygiene.sh`). |

---

## Repository Layout

```text
boardlens-cbse10/
├── main.py                                   # CLI (--demo, --ocr-only, --prompt live ADK runner)
├── boardlens_agent/
│   ├── __init__.py                           # Exports app, root_agent (graceful fallback without ADK)
│   ├── agent.py                              # Coordinator, SequentialAgent, App (compaction + resumable)
│   ├── config.py                             # Settings + GCP Secret Manager / env-var secret loading
│   ├── schemas.py                            # Strict Pydantic v2 models (OCR, 0.5-mark steps, reports)
│   ├── prompts.py                            # CBSE system constitutions & OCR prompt
│   ├── callbacks.py                          # before/after model guardrails (PII, injection, tone, fractions)
│   ├── memory.py                             # SQLite MockHistoryStore + async memory consolidation
│   ├── observability.py                      # JSON logs, OpenTelemetry spans, PII redaction
│   └── tools/
│       ├── ocr_intake.py                     # v1 PDF/image Gemini Vision OCR, chunking, JSON loader, HITL
│       ├── evaluation.py                     # Half-up rounding, E.C.O., step validation, AHE audit
│       └── coaching.py                       # HITL-gated save, cross-mock trends, parent coaching brief
├── data/
│   ├── rubrics/cbse10_science_rules.json     # Extensible CBSE Class 10 Science marking rules
│   └── sample_mocks/                         # 100% original synthetic home_mock & teacher_audit fixtures
├── eval/
│   ├── golden_dataset.json                   # Deterministic golden test cases
│   └── run_eval.py                           # Automated evaluation harness
├── tests/                                    # Unit test suites (unittest & pytest compatible)
├── infra/                                    # Terraform IaC (Cloud Run v2, Secret Manager, AR, IAM)
├── scripts/check_public_hygiene.sh           # Secret, PII, & repo-local Git identity scanner
├── Dockerfile
├── .github/workflows/ci.yml
├── .env.example
├── requirements.txt
└── pyproject.toml
```

---

## Quickstart

### 1. Run the Offline Demo (No API Key Required)

Requires only Python 3.11+ and `pydantic`:

```bash
python3 main.py --demo --db-path /tmp/boardlens_demo.db
```

This evaluates both synthetic Science mocks (`home_mock` `16.5 -> 17/20` with E.C.O. & alternative-method credit, followed by `teacher_audit` `17.5 -> 18/20` catching strict bias, lenient bias, and a cover-grid totaling slip), stores them in SQLite, consolidates memory, and prints the parent coaching briefs.

### 2. Full Setup for Live ADK & v1 Handwriting OCR

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env and set GEMINI_API_KEY (or GOOGLE_GENAI_USE_VERTEXAI=TRUE + GOOGLE_CLOUD_PROJECT)
```

Launch the interactive ADK web UI from the repository root:

```bash
adk web
```

Or run OCR directly on scanned answer sheets stored privately inside `private_mocks/`:

```bash
mkdir -p private_mocks
python3 main.py --ocr-only private_mocks/page1.jpg private_mocks/page2.jpg --mode home_mock --paper-id mock_03
```

Or run a single prompt through the CLI runner with persistent SQLite sessions:

```bash
python3 main.py --prompt "Evaluate data/sample_mocks/mock_01_science_synthetic.json in home_mock mode."
```

### 3. Tests, Evaluation & Hygiene Audit

```bash
python3 -m compileall -q boardlens_agent eval tests main.py
python3 -m unittest discover -s tests -v
python3 eval/run_eval.py
./scripts/check_public_hygiene.sh
```

---

## Private Home Use & Hygiene

- Keep real scanned PDFs, phone photos, and local school papers strictly inside `private_mocks/`. `.gitignore` blocks `private_mocks/`, `.env*` (except `.env.example`), `.pdf`, image formats (except `docs/*.png`), `*.db`/`*.sqlite*`, `*.pem`/`*.key`, and stray `*.json` files (only allowlisting `data/rubrics/*.json`, `data/sample_mocks/*.json`, and `eval/*.json`).
- Use an anonymized `student_alias` (e.g., `student_home_01`) instead of a child's name, and optionally populate `state["private_redaction_terms"]` for extra in-memory scrubbing.
- Never commit `.env` or service-account keys. For Cloud Run deployments, create the `GEMINI_API_KEY` secret version out-of-band in Secret Manager after `terraform apply`.

---

## License

Apache 2.0 — see [LICENSE](LICENSE).
