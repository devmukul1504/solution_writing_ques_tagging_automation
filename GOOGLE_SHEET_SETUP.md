# Google Sheet & OAuth Setup Guide

This guide explains how to configure Google Cloud OAuth credentials and set up the Google Spreadsheet tabs required by `gtt_sol_worker.py` and `reasoning_reviewer/ai_reasoning_worker.py`.

---

## 1. Google Cloud OAuth Setup (`oauth_client.json`)

1. Open [Google Cloud Console](https://console.cloud.google.com/) and create (or select) a project.
2. Enable these two APIs under **APIs & Services > Library**:
   - **Google Sheets API**
   - **Google Drive API**
3. Go to **APIs & Services > OAuth consent screen**:
   - Choose **External** (or **Internal** if using a Workspace org).
   - Fill in App Name & Support Email, then add your Google account under **Test users**.
4. Go to **APIs & Services > Credentials > Create Credentials > OAuth client ID**:
   - Application type: **Desktop app**
   - Download the JSON file and save it in the project root as **`oauth_client.json`**.
5. On first run of `gtt_sol_worker.py`, a browser window will open to authorize access and save **`token.json`** locally.
   > **Security:** Never commit `oauth_client.json`, `token.json`, `lms_auth.json`, or `.env` to GitHub. They are already excluded in `.gitignore`.

---

## 2. Main Worker Spreadsheet Setup (`gtt_sol_worker.py`)

Set `SHEET_ID` and `SHEET_NAME_GTT` at the top of `gtt_sol_worker.py`.

### A. Task Sheet Tab (e.g., `Sol & Gtt - December`)

#### Input Columns (You fill these in)

| Column | Required | Description |
|---|---|---|
| `status` | Yes | Set to `pending` to queue a row. Worker updates to `processing` → `Success` or `Error`. |
| `Task Action` | Yes | `gtt` (GTT tagging only), `solution` (solution only), or `gtt & solution` (both). |
| `TargetName` | Yes* | Target exam/category name matching a row in the `TargetMapping` tab. |
| `SectionMapping` | Optional* | Section-wise subject override (e.g., `1-25: Quant, 26-50: Reasoning`). (*Required if `TargetName` is blank.*) |
| `Task Name` | Optional | Human-readable batch/test name logged to the `logs` tab. |
| `qids` | Yes | Comma-separated primary Question IDs. |
| `similarQids` | Optional | Comma-separated similar QIDs (automatically tagged with `similar_qid_sol_gen`). |
| `TriviaTag` | Optional | Comma-separated trivia tags to apply in LMS. |
| `Old CA` | Optional | **Google Sheets Checkbox** (`Insert > Checkbox`). When **ticked (`TRUE`)**, any QID in that row mapped to **Current Affairs** receives the `PYP_Old_CA` trivia tag. Unticked (`FALSE`) rows are skipped. |
| `Replace Solution` | Optional | `Yes` to overwrite existing English solutions in LMS; `No` (or blank) to skip QIDs that already have solutions. |
| `apiKey` | Optional | Specific Gemini API key (or last 4 characters of a key in `GOOGLE_API_KEYS`) for this row. |

#### Output Columns (Auto-populated by the worker)

| Column | Description |
|---|---|
| `solutionLog` | Summary of updated/skipped GTT & solutions and error count. |
| `detailedLogforError` | Verification failures, regenerations, PYP nearest-answer flags, and stack traces on crash. |
| `updated_co_qids` | QIDs whose Correct Option (`co`) was updated in LMS. |
| `review_req_qids` | PYP nearest-answer QIDs uploaded with a review flag. |
| `reverse_trans` | Non-language QIDs detected with regional-script content needing reverse translation. |
| `subjectLang qids` | QIDs with `subjectLang` populated. |
| `SW Translation HN` | QIDs needing Hindi solution translation. |
| `SW Translation Multilingual` | QIDs needing non-Hindi regional solution translation. |
| `solution translation` | Combined solution translation QIDs. |
| `Full translation` | QIDs needing full question + solution translation. |
| `reasoning gtt qids` | QIDs mapped to Logical/Verbal Reasoning. |
| `LR Review Req qids` | Reasoning QIDs flagged for manual review. |
| `LR Direct upload` | Reasoning QIDs passing direct verification. |
| `Input Token` / `Text Token` / `Reasoning Token` / `Output Token` | Token usage counters. |
| `Input Cost` / `Output Cost` / `Total Cost` | Estimated USD cost. |
| `Processed At` | Completion timestamp. |

---

### B. Supporting Tabs in the Same Spreadsheet

1. **`gttRepo`**
   - Columns: `Subject`, `Chapter`, `Topic`, `Subtopic` (one taxonomy path per row).
2. **`TargetMapping`**
   - Maps `TargetName` (Column A) to allowed subjects (comma-separated) so the GTT mapper only classifies within relevant subjects.
3. **`SolutionPrompts`** *(optional)*
   - Subject/chapter-specific solution prompt overrides loaded by `load_solution_prompts`.
4. **`logs`** *(auto-created if missing)*
   - Per-QID audit log written in batches (`qid`, `task_name`, `subject`, `lms_co`, `solution_phase_1`, `verification_log_1`, `retry_solution`, `verification_log_2`, `detected_co_phase_1`, `detected_co_retry`, `fail_reason_category`, `co_updated`, `timestamp`).

---

## 3. AI Reasoning Reviewer Spreadsheet Setup (`reasoning_reviewer/`)

1. Create a Google Spreadsheet and open **Extensions > Apps Script**.
2. Paste the contents of [`reasoning_reviewer/setup_sheets.gs`](reasoning_reviewer/setup_sheets.gs), save, and reload the sheet.
3. Click **`Reviewer Setup > Initialize All Tabs & Formatting`** from the top menu.
   - Creates **`Task Assignment`** and **`QID Detailed Review`** tabs automatically.
4. Set `REASONING_REVIEW_SHEET_ID` in `.env` (or `SPREADSHEET_ID` in `reasoning_reviewer/config.py`).
5. Add rows in `Task Assignment` with `Status = Pending`, then run `python reasoning_reviewer/ai_reasoning_worker.py`.
