# GTT & Solution Automation Pipeline

Automated multi-threaded pipeline for **GTT Taxonomy Mapping**, **AI Solution Generation & Verification**, **Trivia Tagging**, and **Reasoning Quality Auditing**, integrated with Google Sheets and Testbook LMS.

---

## Repository Structure

```text
.
├── gtt_sol_worker.py               # Main Google Sheet polling worker (GTT + Solution + Trivia)
├── q_tagger.py                     # Core per-QID orchestrator, LMS patching, and BatchSheetWriter
├── gtt_mapper.py                   # Two-phase Gemini GTT taxonomy classifier & sheet loaders
├── lms_auth.py                     # Testbook LMS API client (auth, caching, partial/full updates)
├── generation/
│   └── solution_generator.py       # Multi-pass solution generator, verifier, and HTML sanitizer
├── Prompts/                        # Chapter/topic-specific HTML & SVG solution prompt templates
├── reasoning_reviewer/             # Standalone two-pass AI Reasoning Solution Reviewer
│   ├── ai_reasoning_worker.py      # Multi-threaded reviewer worker (+ LR_Review_by_AI trivia tag)
│   ├── verifier_engine.py          # Pass 1 Blind Solve + Pass 2 Adversarial Audit
│   ├── media_detector.py           # Deterministic image/SVG/Non-Verbal triage
│   ├── sheet_manager.py            # Two-tier Google Sheet manager
│   ├── setup_sheets.gs             # Google Apps Script to initialize reviewer tabs
│   └── config.py                   # Reviewer configuration & pricing
├── GOOGLE_SHEET_SETUP.md           # Step-by-step Google Cloud OAuth & Spreadsheet setup guide
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template
└── .gitignore                      # Excludes secrets, tokens, and runtime logs
```

---

## Key Features

- **Two-Phase GTT Mapping (`gtt_mapper.py`):** Classifies questions into `Subject > Chapter > Topic > Subtopic` using `gttRepo` and `TargetMapping`, with specialized routing rules (e.g., Address Matching → Logical Reasoning).
- **Solution Generation & Self-Verification (`generation/solution_generator.py`):**
  - Safe HTML attribute sanitization (`safe_sanitize_html`) strips bloated inline CSS/DOM attributes while preserving tables, formatting, and math to cut input token usage by ~60–70%.
  - Supports multimodal image extraction and automatic verification/regeneration.
- **Conditional `Old CA` Trivia Tagging (`gtt_sol_worker.py`, `q_tagger.py`):**
  - Reads the `Old CA` checkbox column per row and applies `PYP_Old_CA` **only** to QIDs mapped to `Current Affairs` in ticked rows.
- **Resilient Logging & Lossless Sheet Writes:**
  - Tees all stdout/stderr logs to `logs/gtt_sol_worker_YYYY-MM-DD.log`.
  - Truncates oversized cells (<50k chars), handles `429` quota cooldowns, and saves failed batch sheet rows to `logs/failed_sheet_rows_*.jsonl` so no logs are lost.
- **AI Reasoning Reviewer (`reasoning_reviewer/`):**
  - Audits English reasoning questions via Pass 1 (Blind Solve) + Pass 2 (Adversarial Audit) and applies `LR_Review_by_AI` to `APPROVED_DIRECT` QIDs.

---

## Quick Start

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment & Credentials
```bash
cp .env.example .env
```
Edit `.env` and add your Gemini API key(s) (`GOOGLE_API_KEY` / `GOOGLE_API_KEYS`).

Then follow **[GOOGLE_SHEET_SETUP.md](GOOGLE_SHEET_SETUP.md)** to:
1. Place your Google Cloud Desktop OAuth file as `oauth_client.json` in the project root.
2. Set up the Google Sheet columns (including `Old CA`, `gttRepo`, `TargetMapping`, and `logs`).
3. Update `SHEET_ID` and `SHEET_NAME_GTT` in `gtt_sol_worker.py`.

### 3. Run the Workers
- **Main GTT & Solution Worker:**
  ```bash
  python gtt_sol_worker.py
  ```
- **AI Reasoning Reviewer Worker:**
  ```bash
  python reasoning_reviewer/ai_reasoning_worker.py
  ```

---

## Security Reminder Before Pushing to GitHub

Verify that `git status` does **not** include any of the following local files (all listed in `.gitignore`):
- `.env`
- `oauth_client.json`
- `token.json`
- `lms_auth.json`
- `logs/`
