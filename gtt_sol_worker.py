"""
gtt_sol_worker.py  —  STANDALONE Script 2: GTT Mapping & Solution Generation
=============================================================================
All required files are copied into THIS folder. Run directly from here.

Handles the following status triggers from the sheet:
  • gtt / map / tag  – GTT chapter tagging only
  • solution         – Solution generation only
  • gtt & solution   – Both GTT tagging AND solution writing

Reads QIDs from "qids" column and "similarQids" column (if present).
Writes back: solutionLog, detailedLogforError, with Gtt + Solution (Yes/No).

CONFIGURATION: Edit SHEET_ID, SHEET_NAME_GTT below.
"""

import os
import sys
import time
import threading
import concurrent.futures
import random
import traceback
from functools import wraps

# ── All dependencies live in the same folder as this script ──────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import gspread
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from dotenv import load_dotenv

from lms_auth import LMSClient
from q_tagger import run_tagging_for_qids, load_target_mapping
from gtt_mapper import load_repo_data, load_solution_prompts

load_dotenv(os.path.join(_SCRIPT_DIR, ".env"))

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
SHEET_ID        = "1sZw77r3hxlKc3aqqCS1AzfL3djHXCO6jNb03Yg5eSfw"
SHEET_NAME_GTT  = "Sol & Gtt - December"       # ← change to your GTT/Solution tab name
POLL_INTERVAL   = 60
MAX_PARALLEL_ROWS = 6   # Set to 6 per requests

# ── API Key pool ──────────────────────────────────────────────────────────────
raw_keys = os.getenv("GOOGLE_API_KEYS") or os.getenv("GOOGLE_API_KEY")
API_KEYS = [k.strip() for k in str(raw_keys).split(",") if k.strip()]
API_KEY_INDEX = 0
API_KEY_LOCK  = threading.Lock()

def get_next_api_key():
    global API_KEY_INDEX
    with API_KEY_LOCK:
        key = API_KEYS[API_KEY_INDEX % len(API_KEYS)]
        API_KEY_INDEX += 1
        return key

STOP_EVENT = threading.Event()

_LOG_FILE_LOCK = threading.Lock()

class _TeeStream:
    """Thread-safe stdout/stderr tee that persists every log line to a daily log file."""
    def __init__(self, orig_stream, log_path: str):
        self._orig = orig_stream
        self._log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def write(self, data):
        if not data:
            return 0
        with _LOG_FILE_LOCK:
            try:
                self._orig.write(data)
                self._orig.flush()
            except Exception:
                pass
            try:
                with open(self._log_path, "a", encoding="utf-8", errors="replace") as f:
                    f.write(data)
            except Exception:
                pass
        return len(data)

    def flush(self):
        with _LOG_FILE_LOCK:
            try:
                self._orig.flush()
            except Exception:
                pass

    def isatty(self):
        return getattr(self._orig, "isatty", lambda: False)()

def setup_persistent_logging():
    """Redirects stdout and stderr to both console and logs/gtt_sol_worker_YYYY-MM-DD.log."""
    log_file = os.path.join(_SCRIPT_DIR, "logs", f"gtt_sol_worker_{time.strftime('%Y-%m-%d')}.log")
    if not isinstance(sys.stdout, _TeeStream):
        sys.stdout = _TeeStream(sys.stdout, log_file)
    if not isinstance(sys.stderr, _TeeStream):
        sys.stderr = _TeeStream(sys.stderr, log_file)
    return log_file

SHEETS_WRITE_LOCK = threading.Lock()
LAST_SHEETS_WRITE_TIME = 0.0

def safe_sheets_write(f):
    """Ensures thread-safe paced writes to Google Sheets to respect the 60 writes/min quota."""
    @wraps(f)
    def wrapper(*args, **kwargs):
        global LAST_SHEETS_WRITE_TIME
        with SHEETS_WRITE_LOCK:
            now = time.time()
            elapsed = now - LAST_SHEETS_WRITE_TIME
            if elapsed < 1.1:
                time.sleep(1.1 - elapsed)
            res = f(*args, **kwargs)
            LAST_SHEETS_WRITE_TIME = time.time()
            return res
    return wrapper


def retry_on_exception(retries=8, delay=4, backoff=2, exceptions=(Exception,)):
    """Exponential backoff retry with automatic 429 quota window recovery."""
    def decorator(f):
        @wraps(f)
        def wrapper(*args, **kwargs):
            x_retries = retries
            x_delay = delay
            while x_retries > 0:
                try:
                    return f(*args, **kwargs)
                except exceptions as e:
                    err_str = str(e).lower()
                    x_retries -= 1
                    if x_retries == 0:
                        raise e

                    is_quota = "429" in err_str or "quota exceeded" in err_str or "rate limit" in err_str
                    if is_quota:
                        wait_time = max(x_delay, 16.0) + random.uniform(2.0, 6.0)
                        print(f"⏳ [SHEETS QUOTA 429] Rate limit hit. Cooling down for {wait_time:.1f}s before retry ({x_retries} attempts left)...")
                        time.sleep(wait_time)
                        x_delay = min(wait_time * 1.5, 65.0)
                    else:
                        print(f"Retrying {getattr(f, '__name__', str(f))} due to {e}. {x_retries} attempts left...")
                        time.sleep(x_delay)
                        x_delay = x_delay * backoff + random.uniform(0.5, 1.5)
            return f(*args, **kwargs)
        return wrapper
    return decorator


def get_google_services():
    SCOPES = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    CLIENT_SECRET_FILE = os.path.join(_SCRIPT_DIR, "oauth_client.json")
    TOKEN_FILE         = os.path.join(_SCRIPT_DIR, "token.json")
    creds = None
    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(CLIENT_SECRET_FILE, SCOPES)
            creds = flow.run_local_server(port=0)
        with open(TOKEN_FILE, "w") as token:
            token.write(creds.to_json())
    gc = gspread.authorize(creds)
    return creds, gc


# ══════════════════════════════════════════════════════════════════════════════
# CORE ROW PROCESSOR
# ══════════════════════════════════════════════════════════════════════════════

def process_gtt_row(row_idx, row_data, headers, worksheet, creds,
                    lms_client=None,
                    cached_target_mapping=None,
                    cached_repo_index=None,
                    cached_sol_prompts=None):
    """Process one sheet row: GTT tagging and/or solution generation."""
    if STOP_EVENT.is_set(): return

    def get_col(col_name):
        target = str(col_name).strip().lower().replace(" ","").replace("_","")
        for i, h in enumerate(headers):
            h_norm = str(h).strip().lower().replace(" ","").replace("_","")
            if h_norm == target and i < len(row_data):
                val = row_data[i]
                return (str(val).strip() if val is not None else None), i
        return None, -1

    status_val,  status_idx     = get_col("status")
    task_action_val, _          = get_col("Task Action")
    target_name_val, _          = get_col("TargetName")
    task_name_val, _            = get_col("Task Name")
    if not task_name_val: task_name_val, _ = get_col("task_name")
    qid_string, qids_col_idx    = get_col("qids")
    similar_qid_string, similar_qids_idx = get_col("similarQids")
    trivia_tag_val, _           = get_col("TriviaTag")
    api_key_val, _              = get_col("apiKey")
    section_mapping_val, _      = get_col("SectionMapping")
    replace_sol_val, _          = get_col("Replace Solution")
    old_ca_val, _               = get_col("Old CA")
    in_tok_val,  in_tok_idx     = get_col("Input Token")
    if in_tok_idx  == -1: in_tok_val,  in_tok_idx  = get_col("Input Tokens")
    text_tok_val, text_tok_idx  = get_col("Text Token")
    if text_tok_idx == -1: text_tok_val, text_tok_idx = get_col("Text Tokens")
    rsn_tok_val,  rsn_tok_idx   = get_col("Reasoning Token")
    if rsn_tok_idx  == -1: rsn_tok_val,  rsn_tok_idx  = get_col("Reasoning Tokens")
    out_tok_val, out_tok_idx    = get_col("Output Token")
    if out_tok_idx == -1: out_tok_val, out_tok_idx = get_col("Output Tokens")
    in_cost_val,  in_cost_idx   = get_col("Input Cost")
    out_cost_val, out_cost_idx  = get_col("Output Cost")
    cost_val, cost_idx          = get_col("Total Cost")
    if cost_idx == -1: cost_val, cost_idx = get_col("Total Costs")

    current_status = str(status_val).strip().lower() if status_val else ""
    current_action = str(task_action_val).strip().lower() if task_action_val else ""
    
    if current_status != "pending":
        return

    do_tag     = "gtt" in current_action
    do_sol_gen = "sol" in current_action

    if not (do_tag or do_sol_gen):
        return

    has_target = bool(target_name_val and str(target_name_val).strip())
    has_section_map = bool(section_mapping_val and str(section_mapping_val).strip())
    if not has_target and not has_section_map:
        print(f"Row {row_idx}: ⚠️ Missing both TargetName and SectionMapping — Skipping.")
        if status_idx != -1: safe_sheets_write(retry_on_exception(retries=8, delay=5))(worksheet.update_cell)(row_idx, status_idx + 1, "Error")
        return

    if not qid_string and not similar_qid_string:
        print(f"Row {row_idx}: ⚠️ No QIDs found — Skipping.")
        if status_idx != -1: safe_sheets_write(retry_on_exception(retries=8, delay=5))(worksheet.update_cell)(row_idx, status_idx + 1, "Error")
        return

    print(f"--- Row {row_idx}: {current_action.upper()} | TargetName: {target_name_val} ---")
    print(f"    QIDs: {(qid_string or '')[:80]}{'...' if len(qid_string or '') > 80 else ''}")
    if similar_qid_string:
        print(f"    SimilarQIDs: {similar_qid_string[:80]}{'...' if len(similar_qid_string) > 80 else ''}")

    if status_idx != -1:
        safe_sheets_write(retry_on_exception(retries=8, delay=5))(worksheet.update_cell)(row_idx, status_idx + 1, "processing")

    raw_key   = str(api_key_val).strip() if api_key_val else ""
    found_key = None
    if raw_key:
        if len(raw_key) > 20 and raw_key.startswith("AIza"):
            found_key = raw_key
        elif len(raw_key) <= 12:
            cs = raw_key.replace(".","").strip()
            for k in API_KEYS:
                if k.endswith(cs): found_key = k; break
    current_key = found_key if found_key else get_next_api_key()
    print(f"Row {row_idx}: Using API Key (...{current_key[-4:]})")

    trivias = []
    if trivia_tag_val and str(trivia_tag_val).strip():
        extra = [t.strip() for t in str(trivia_tag_val).split(",") if t.strip()]
        trivias = list(dict.fromkeys(extra))

    replace_sol_bool = str(replace_sol_val).strip().lower() == "yes" if replace_sol_val else False
    old_ca_bool = str(old_ca_val).strip().lower() in ("true", "yes", "1", "y", "checked", "✓") if old_ca_val else False

    tokens = {"tag": {"in": 0, "out": 0}, "sol": {"in": 0, "out": 0, "text": 0, "rsn": 0}}
    tagging_success = False
    tagging_errors  = []
    ver_failed_total = 0
    ver_regen_total = 0
    ver_failed_qids = []
    ver_regen_qids = []
    ver_failed_reasons = {}
    tag_results     = {}
    updated_co_qids_all = []
    review_req_qids_all = []
    reverse_trans_qids_all = []
    subject_lang_qids_all = []
    sol_trans_qids_all = []
    sw_trans_hn_qids_all = []
    sw_trans_multi_qids_all = []
    full_trans_qids_all = []
    reasoning_gtt_qids_all = []
    lr_review_req_qids_all = []
    lr_direct_upload_qids_all = []

    try:
        # ── Phase 1: Primary QIDs ────────────────────────────────────────────
        if qid_string and str(qid_string).strip():
            print(f"Row {row_idx}: GTT+Sol for primary QIDs ({len(qid_string.split(','))} QIDs)...")
            try:
                tag_results = run_tagging_for_qids(
                    qid_string=qid_string,
                    spreadsheet=worksheet.spreadsheet,
                    lms_client=lms_client,
                    target_name=target_name_val,
                    stop_event=STOP_EVENT,
                    trivia_tags=trivias,
                    api_key=current_key,
                    do_tagging=do_tag,
                    do_solution=do_sol_gen,
                    cached_target_mapping=cached_target_mapping,
                    cached_repo_index=cached_repo_index,
                    cached_sol_prompts=cached_sol_prompts,
                    section_mapping=section_mapping_val,
                    replace_solution=replace_sol_bool,
                    task_name=task_name_val,
                    old_ca=old_ca_bool,
                )
                tokens["tag"]["in"]   += (tag_results.get("tag_tokens_in",   0) or 0)
                tokens["tag"]["out"]  += (tag_results.get("tag_tokens_out",  0) or 0)
                tokens["sol"]["in"]   += (tag_results.get("sol_tokens_in",   0) or 0)
                tokens["sol"]["out"]  += (tag_results.get("sol_tokens_out",  0) or 0)
                tokens["sol"]["text"] += (tag_results.get("sol_tokens_text", 0) or 0)
                tokens["sol"]["rsn"]  += (tag_results.get("sol_tokens_rsn",  0) or 0)
                ver_regen_total      += (tag_results.get("ver_regen", 0) or 0)
                ver_failed_total     += (tag_results.get("ver_failed", 0) or 0)
                ver_failed_qids.extend(tag_results.get("ver_failed_qids", []))
                ver_regen_qids.extend(tag_results.get("ver_regen_qids", []))
                if tag_results.get("ver_failed_reasons"):
                    ver_failed_reasons.update(tag_results["ver_failed_reasons"])
                if tag_results.get("updated_co_qids"):
                    updated_co_qids_all.extend(tag_results["updated_co_qids"])
                if tag_results.get("review_req_qids"):
                    review_req_qids_all.extend(tag_results["review_req_qids"])
                if tag_results.get("reverse_trans_qids"):
                    reverse_trans_qids_all.extend(tag_results["reverse_trans_qids"])
                if tag_results.get("subject_lang_qids"):
                    subject_lang_qids_all.extend(tag_results["subject_lang_qids"])
                if tag_results.get("sol_trans_qids"):
                    sol_trans_qids_all.extend(tag_results["sol_trans_qids"])
                if tag_results.get("sw_trans_hn_qids"):
                    sw_trans_hn_qids_all.extend(tag_results["sw_trans_hn_qids"])
                if tag_results.get("sw_trans_multi_qids"):
                    sw_trans_multi_qids_all.extend(tag_results["sw_trans_multi_qids"])
                if tag_results.get("full_trans_qids"):
                    full_trans_qids_all.extend(tag_results["full_trans_qids"])
                if tag_results.get("reasoning_gtt_qids"):
                    reasoning_gtt_qids_all.extend(tag_results["reasoning_gtt_qids"])
                if tag_results.get("lr_review_req_qids"):
                    lr_review_req_qids_all.extend(tag_results["lr_review_req_qids"])
                if tag_results.get("lr_direct_upload_qids"):
                    lr_direct_upload_qids_all.extend(tag_results["lr_direct_upload_qids"])
                print(f"Row {row_idx}: Primary — ✅ {tag_results.get('success_count',0)} | ❌ {tag_results.get('fail_count',0)}")
                if tag_results.get("success_count", 0) > 0: tagging_success = True
                if tag_results.get("errors"): tagging_errors.extend(tag_results["errors"])
            except Exception as te:
                tb = traceback.format_exc()
                print(f"Row {row_idx}: ⚠️ Primary GTT failed: {te}\n{tb}")
                tagging_errors.append(f"Primary GTT error: {te}")

        # ── Phase 2: Similar QIDs ────────────────────────────────────────────
        if similar_qid_string and str(similar_qid_string).strip():
            sim_trivias = list(trivias)
            if "similar_qid_sol_gen" not in [t.lower() for t in sim_trivias]:
                sim_trivias.append("similar_qid_sol_gen")
            print(f"Row {row_idx}: GTT+Sol for similar QIDs ({len(similar_qid_string.split(','))} QIDs)...")
            try:
                sim_res = run_tagging_for_qids(
                    qid_string=similar_qid_string,
                    spreadsheet=worksheet.spreadsheet,
                    lms_client=lms_client,
                    target_name=target_name_val,
                    stop_event=STOP_EVENT,
                    trivia_tags=sim_trivias,
                    api_key=current_key,
                    do_tagging=do_tag,
                    do_solution=do_sol_gen,
                    cached_target_mapping=cached_target_mapping,
                    cached_repo_index=cached_repo_index,
                    cached_sol_prompts=cached_sol_prompts,
                    section_mapping=section_mapping_val,
                    replace_solution=replace_sol_bool,
                    task_name=task_name_val,
                    old_ca=old_ca_bool,
                )
                tokens["tag"]["in"]   += (sim_res.get("tag_tokens_in",   0) or 0)
                tokens["tag"]["out"]  += (sim_res.get("tag_tokens_out",  0) or 0)
                tokens["sol"]["in"]   += (sim_res.get("sol_tokens_in",   0) or 0)
                tokens["sol"]["out"]  += (sim_res.get("sol_tokens_out",  0) or 0)
                tokens["sol"]["text"] += (sim_res.get("sol_tokens_text", 0) or 0)
                tokens["sol"]["rsn"]  += (sim_res.get("sol_tokens_rsn",  0) or 0)
                ver_failed_total     += (sim_res.get("ver_failed", 0) or 0)
                ver_regen_total      += (sim_res.get("ver_regen", 0) or 0)
                ver_failed_qids.extend(sim_res.get("ver_failed_qids", []))
                ver_regen_qids.extend(sim_res.get("ver_regen_qids", []))
                if sim_res.get("ver_failed_reasons"):
                    ver_failed_reasons.update(sim_res["ver_failed_reasons"])
                if sim_res.get("updated_co_qids"):
                    updated_co_qids_all.extend(sim_res["updated_co_qids"])
                if sim_res.get("review_req_qids"):
                    review_req_qids_all.extend(sim_res["review_req_qids"])
                if sim_res.get("reverse_trans_qids"):
                    reverse_trans_qids_all.extend(sim_res["reverse_trans_qids"])
                if sim_res.get("subject_lang_qids"):
                    subject_lang_qids_all.extend(sim_res["subject_lang_qids"])
                if sim_res.get("sol_trans_qids"):
                    sol_trans_qids_all.extend(sim_res["sol_trans_qids"])
                if sim_res.get("sw_trans_hn_qids"):
                    sw_trans_hn_qids_all.extend(sim_res["sw_trans_hn_qids"])
                if sim_res.get("sw_trans_multi_qids"):
                    sw_trans_multi_qids_all.extend(sim_res["sw_trans_multi_qids"])
                if sim_res.get("full_trans_qids"):
                    full_trans_qids_all.extend(sim_res["full_trans_qids"])
                if sim_res.get("reasoning_gtt_qids"):
                    reasoning_gtt_qids_all.extend(sim_res["reasoning_gtt_qids"])
                if sim_res.get("lr_review_req_qids"):
                    lr_review_req_qids_all.extend(sim_res["lr_review_req_qids"])
                if sim_res.get("lr_direct_upload_qids"):
                    lr_direct_upload_qids_all.extend(sim_res["lr_direct_upload_qids"])
                print(f"Row {row_idx}: Similar — ✅ {sim_res.get('success_count',0)} | ❌ {sim_res.get('fail_count',0)}")
                if sim_res.get("success_count", 0) > 0: tagging_success = True
                if sim_res.get("errors"): tagging_errors.extend(sim_res["errors"])
                tag_results = sim_res
            except Exception as se:
                tb = traceback.format_exc()
                print(f"Row {row_idx}: ⚠️ Similar QID GTT failed: {se}\n{tb}")
                tagging_errors.append(f"Similar QID GTT error: {se}")

        # Deduplicate QID lists preserving insertion order
        subject_lang_qids_all = list(dict.fromkeys(subject_lang_qids_all))
        sol_trans_qids_all = list(dict.fromkeys(sol_trans_qids_all))
        sw_trans_hn_qids_all = list(dict.fromkeys(sw_trans_hn_qids_all))
        sw_trans_multi_qids_all = list(dict.fromkeys(sw_trans_multi_qids_all))
        full_trans_qids_all = list(dict.fromkeys(full_trans_qids_all))
        reasoning_gtt_qids_all = list(dict.fromkeys(reasoning_gtt_qids_all))
        lr_review_req_qids_all = list(dict.fromkeys(lr_review_req_qids_all))
        lr_direct_upload_qids_all = list(dict.fromkeys(lr_direct_upload_qids_all))

        # ── Final sync ───────────────────────────────────────────────────────
        curr_in   = sum(t["in"]  for t in tokens.values())
        curr_out  = sum(t["out"] for t in tokens.values())
        curr_text = tokens["tag"]["out"] + tokens["sol"]["text"]
        curr_rsn  = tokens["sol"]["rsn"]

        # Token pricing (Per 1M actual tokens):
        # GTT Mapping uses gemini-3-flash-preview: $0.50 in / $3.00 out
        tag_rates = (0.50, 3.00)
        # Solution Generation & Verification uses gemini-3.7-flash: $0.75 in / $3.75 out
        sol_rates = (0.75, 3.75)

        tag_in   = tokens["tag"]["in"]
        tag_out  = tokens["tag"]["out"]
        sol_in   = tokens["sol"]["in"]
        sol_out  = tokens["sol"]["out"]

        tag_in_cost  = (tag_in  / 1_000_000) * tag_rates[0]
        tag_out_cost = (tag_out / 1_000_000) * tag_rates[1]
        sol_in_cost  = (sol_in  / 1_000_000) * sol_rates[0]
        sol_out_cost = (sol_out / 1_000_000) * sol_rates[1]

        in_cost  = round(tag_in_cost + sol_in_cost, 6)
        out_cost = round(tag_out_cost + sol_out_cost, 6)

        def sf(v):
            try: return float(str(v).replace(",","").strip())
            except: return 0.0

        log_parts = []
        if tag_results.get("sol_updated"):  log_parts.append(f"Sol Updated: {tag_results['sol_updated']}")
        if tag_results.get("sol_skipped"):  log_parts.append(f"Sol Skip: {tag_results['sol_skipped']}")
        if tag_results.get("gtt_updated"):  log_parts.append(f"GTT Updated: {tag_results['gtt_updated']}")
        if tag_results.get("gtt_skipped"):  log_parts.append(f"GTT Skip: {tag_results['gtt_skipped']}")
        if tag_results.get("fail_count"):   log_parts.append(f"Errors: {tag_results['fail_count']}")
        sol_log = " | ".join(log_parts) if log_parts else "GTT+Solution complete"

        ver_log = ""
        if do_sol_gen:
            ver_log_parts = []
            if ver_failed_qids or ver_regen_qids or review_req_qids_all:
                if ver_failed_qids:
                    corr_qids = [q for q in ver_failed_qids if ver_failed_reasons.get(q) == "correctness"]
                    conf_qids = [q for q in ver_failed_qids if ver_failed_reasons.get(q) == "confidence"]
                    inv_opt_qids = [q for q in ver_failed_qids if ver_failed_reasons.get(q) == "invalid_option"]
                    other_qids = [q for q in ver_failed_qids if ver_failed_reasons.get(q) not in ("correctness", "confidence", "invalid_option")]
                    
                    ver_log_parts.append(f"● 𝗙𝗮𝗶𝗹 (Regen Failed, Fallback Used): {ver_failed_total} QID{'s' if ver_failed_total != 1 else ''}")
                    if corr_qids:
                        ver_log_parts.append(f"  - Correctness Failures (Option Mismatch): {', '.join(corr_qids)}")
                    if conf_qids:
                        ver_log_parts.append(f"  - Confidence Failures (<80 score): {', '.join(conf_qids)}")
                    if inv_opt_qids:
                        ver_log_parts.append(f"  - Invalid/Missing Option Index (high confidence but option not in options): {', '.join(inv_opt_qids)}")
                    if other_qids:
                        ver_log_parts.append(f"  - Other/Generation Failures: {', '.join(other_qids)}")
                if ver_regen_qids:
                    ver_log_parts.append(f"● 𝗥𝗲𝗴𝗲𝗻 (Corrected on Retry): {ver_regen_total} QID{'s' if ver_regen_total != 1 else ''} ({', '.join(ver_regen_qids)})")
                if review_req_qids_all:
                    ver_log_parts.append(f"● 𝗥𝗲𝘃𝗶𝗲𝘄 𝗥𝗲𝗾 (PYP Nearest-Answer, Uploaded with Flag): {len(review_req_qids_all)} QID{'s' if len(review_req_qids_all) != 1 else ''} ({', '.join(review_req_qids_all)})")
                ver_log = "\n".join(ver_log_parts)
            else:
                ver_log = "All Pass"

        log_msg = f"GTT+Sol Complete: {current_action}"
        if tagging_errors: log_msg += f" | Errors: {', '.join(tagging_errors[:3])}"

        final_status = "Success" if not tagging_errors else "Error"
        upd = []
        if status_idx != -1: upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, status_idx + 1), "values": [[final_status]]})

        # Combine verification log and tagging errors into Detailed Log for Error
        err_log_parts = []
        if ver_log:
            err_log_parts.append(f"[Verification Log] {ver_log}")
        if tagging_errors:
            err_log_parts.append("[Errors]\n" + "\n".join(tagging_errors))
        err_log = "\n\n".join(err_log_parts) if err_log_parts else ""

        _, de_idx = get_col("detailedLogforError")
        if de_idx == -1: _, de_idx = get_col("detailedLogforErrors")
        if de_idx == -1: _, de_idx = get_col("detailedLog")
        if de_idx == -1: _, de_idx = get_col("detailedErrorLog")
        if de_idx == -1: _, de_idx = get_col("errorLog")

        if de_idx == -1 and err_log:
            sol_log += "\n\n" + err_log

        _, sl_idx = get_col("solutionLog")
        if sl_idx != -1 and sol_log: upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, sl_idx + 1), "values": [[sol_log]]})

        if de_idx != -1 and err_log: upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, de_idx + 1), "values": [[err_log]]})

        _, uco_idx = get_col("updated_co_qids")
        if uco_idx != -1:
            upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, uco_idx + 1), "values": [[",".join(updated_co_qids_all)]]})

        _, rrq_idx = get_col("review_req_qids")
        if rrq_idx == -1: _, rrq_idx = get_col("review_req")
        if rrq_idx != -1 and review_req_qids_all:
            upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, rrq_idx + 1), "values": [[",".join(review_req_qids_all)]]})

        _, rt_idx = get_col("reverse_trans")
        if rt_idx != -1:
            upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, rt_idx + 1), "values": [[",".join(reverse_trans_qids_all)]]})

        _, slq_idx = get_col("subjectLang qids")
        if slq_idx == -1: _, slq_idx = get_col("subjectLang")
        if slq_idx == -1: _, slq_idx = get_col("subject_lang_qids")
        if slq_idx != -1:
            upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, slq_idx + 1), "values": [[",".join(subject_lang_qids_all)]]})

        _, st_hn_idx = get_col("SW Translation HN")
        if st_hn_idx == -1: _, st_hn_idx = get_col("SW Translation (HN)")
        if st_hn_idx == -1: _, st_hn_idx = get_col("SW Trans HN")
        if st_hn_idx == -1: _, st_hn_idx = get_col("sw_translation_hn")
        if st_hn_idx != -1:
            upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, st_hn_idx + 1), "values": [[",".join(sw_trans_hn_qids_all)]]})

        _, st_multi_idx = get_col("SW Translation Multilingual")
        if st_multi_idx == -1: _, st_multi_idx = get_col("SW Translation Multi")
        if st_multi_idx == -1: _, st_multi_idx = get_col("SW Trans Multilingual")
        if st_multi_idx == -1: _, st_multi_idx = get_col("sw_translation_multilingual")
        if st_multi_idx != -1:
            upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, st_multi_idx + 1), "values": [[",".join(sw_trans_multi_qids_all)]]})

        _, st_idx = get_col("solution translation")
        if st_idx == -1: _, st_idx = get_col("solution_translation")
        if st_idx == -1: _, st_idx = get_col("solution translation qids")
        if st_idx == -1: _, st_idx = get_col("sol translation")
        if st_idx != -1:
            combined_sol_trans = list(dict.fromkeys(sw_trans_hn_qids_all + sw_trans_multi_qids_all))
            upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, st_idx + 1), "values": [[",".join(combined_sol_trans)]]})

        _, ft_idx = get_col("Full translation")
        if ft_idx == -1: _, ft_idx = get_col("full_translation")
        if ft_idx == -1: _, ft_idx = get_col("full translation qids")
        if ft_idx != -1:
            upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, ft_idx + 1), "values": [[",".join(full_trans_qids_all)]]})

        _, rsn_idx = get_col("reasoning gtt qids")
        if rsn_idx == -1: _, rsn_idx = get_col("reasoning_gtt_qids")
        if rsn_idx == -1: _, rsn_idx = get_col("reasoning qids")
        if rsn_idx == -1: _, rsn_idx = get_col("reasoning gtt")
        if rsn_idx != -1:
            upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, rsn_idx + 1), "values": [[",".join(reasoning_gtt_qids_all)]]})

        _, lr_rev_idx = get_col("LR Review Req qids")
        if lr_rev_idx == -1: _, lr_rev_idx = get_col("lr_review_req_qids")
        if lr_rev_idx == -1: _, lr_rev_idx = get_col("lr review req")
        if lr_rev_idx == -1: _, lr_rev_idx = get_col("lr review req qids")
        if lr_rev_idx != -1:
            upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, lr_rev_idx + 1), "values": [[",".join(lr_review_req_qids_all)]]})

        _, lr_upload_idx = get_col("LR Direct upload")
        if lr_upload_idx == -1: _, lr_upload_idx = get_col("lr_direct_upload")
        if lr_upload_idx == -1: _, lr_upload_idx = get_col("lr direct upload")
        if lr_upload_idx == -1: _, lr_upload_idx = get_col("lr direct upload qids")
        if lr_upload_idx != -1:
            upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, lr_upload_idx + 1), "values": [[",".join(lr_direct_upload_qids_all)]]})

        if in_tok_idx   != -1: upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, in_tok_idx + 1),   "values": [[int(sf(in_tok_val)  + curr_in)]]})
        if text_tok_idx != -1: upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, text_tok_idx + 1), "values": [[int(sf(text_tok_val) + curr_text)]]})
        if rsn_tok_idx  != -1: upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, rsn_tok_idx + 1),  "values": [[int(sf(rsn_tok_val)  + curr_rsn)]]})
        if out_tok_idx  != -1: upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, out_tok_idx + 1),  "values": [[int(sf(out_tok_val) + curr_out)]]})
        if in_cost_idx  != -1: upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, in_cost_idx + 1),  "values": [[round(sf(in_cost_val)  + in_cost,  6)]]})
        if out_cost_idx != -1: upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, out_cost_idx + 1), "values": [[round(sf(out_cost_val) + out_cost, 6)]]})
        if cost_idx     != -1: upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, cost_idx + 1),     "values": [[round(sf(cost_val) + in_cost + out_cost, 6)]]})

        pat_idx = next((i for i, h in enumerate(headers) if "processed at" in str(h).lower() or "timestamp" in str(h).lower()), -1)
        if pat_idx != -1: upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, pat_idx + 1), "values": [[time.strftime("%Y-%m-%d %H:%M:%S")]]})

        ak_idx = next((i for i, h in enumerate(headers) if "api key" in str(h).lower()), -1)
        if ak_idx != -1: upd.append({"range": gspread.utils.rowcol_to_a1(row_idx, ak_idx + 1), "values": [[f"...{current_key[-4:]}"]]} )

        # Guard against Google Sheets 50,000-char per-cell limit so a large log never drops the entire row update
        for item in upd:
            vals = item.get("values")
            if vals and isinstance(vals[0], list) and vals[0] and isinstance(vals[0][0], str) and len(vals[0][0]) > 49000:
                vals[0][0] = vals[0][0][:48950] + "\n...[TRUNCATED]"

        if upd: safe_sheets_write(retry_on_exception(retries=8, delay=5))(worksheet.batch_update)(upd)
        if updated_co_qids_all:
            print(f"🎯 [ROW {row_idx} CO UPDATED QIDs] ({len(updated_co_qids_all)} QIDs): {','.join(updated_co_qids_all)}")
        if subject_lang_qids_all:
            print(f"🌐 [ROW {row_idx} SUBJECTLANG QIDs] ({len(subject_lang_qids_all)} QIDs): {','.join(subject_lang_qids_all)}")
        if sol_trans_qids_all:
            print(f"🌐 [ROW {row_idx} SOLUTION TRANSLATION QIDs] ({len(sol_trans_qids_all)} QIDs): {','.join(sol_trans_qids_all)}")
        if sw_trans_hn_qids_all:
            print(f"🌐 [ROW {row_idx} SW TRANSLATION HN QIDs] ({len(sw_trans_hn_qids_all)} QIDs): {','.join(sw_trans_hn_qids_all)}")
        if sw_trans_multi_qids_all:
            print(f"🌐 [ROW {row_idx} SW TRANSLATION MULTILINGUAL QIDs] ({len(sw_trans_multi_qids_all)} QIDs): {','.join(sw_trans_multi_qids_all)}")
        if full_trans_qids_all:
            print(f"🌐 [ROW {row_idx} FULL TRANSLATION QIDs] ({len(full_trans_qids_all)} QIDs): {','.join(full_trans_qids_all)}")
        if reasoning_gtt_qids_all:
            print(f"🧠 [ROW {row_idx} REASONING GTT QIDs] ({len(reasoning_gtt_qids_all)} QIDs): {','.join(reasoning_gtt_qids_all)}")
        if lr_review_req_qids_all:
            print(f"🔍 [ROW {row_idx} LR REVIEW REQ QIDs] ({len(lr_review_req_qids_all)} QIDs): {','.join(lr_review_req_qids_all)}")
        if lr_direct_upload_qids_all:
            print(f"🚀 [ROW {row_idx} LR DIRECT UPLOAD QIDs] ({len(lr_direct_upload_qids_all)} QIDs): {','.join(lr_direct_upload_qids_all)}")
        print(f"✅ Row {row_idx} GTT+Sol complete (Success: {tagging_success}).")

    except Exception as e:
        tb = traceback.format_exc()
        print(f"❌ Row {row_idx} Critical Error: {e}\n{tb}")
        try:
            err = []
            if status_idx != -1: err.append({"range": gspread.utils.rowcol_to_a1(row_idx, status_idx + 1), "values": [["Error"]]})
            _, de_idx = get_col("detailedLogforError")
            if de_idx == -1: _, de_idx = get_col("detailedLogforErrors")
            if de_idx == -1: _, de_idx = get_col("detailedLog")
            if de_idx == -1: _, de_idx = get_col("detailedErrorLog")
            if de_idx == -1: _, de_idx = get_col("errorLog")
            if de_idx != -1:
                err.append({"range": gspread.utils.rowcol_to_a1(row_idx, de_idx + 1), "values": [[f"[Worker Crash] {e}\n{tb}"[:49000]]]})
            if err: safe_sheets_write(retry_on_exception(retries=8, delay=5))(worksheet.batch_update)(err)
        except Exception as write_err:
            print(f"❌ Row {row_idx}: Failed to write crash status to sheet: {write_err}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    log_path = setup_persistent_logging()
    print("[GTT WORKER] Starting GTT Mapping & Solution Worker (Standalone)...")
    print(f"[GTT WORKER] Persistent log file: {log_path}")
    print(f"[GTT WORKER] Sheet: '{SHEET_NAME_GTT}'  |  Listening for Status: pending | Task Action: gtt / sol")

    lms_client = LMSClient()
    if lms_client.token:
        print("[OK] LMS token ready.")
    else:
        while not lms_client.token:
            print("[STOP] No LMS token — attempting login...")
            tok = lms_client.login()
            if tok:
                print("[OK] LMS token synced.")
                lms_client.token = tok
                break
            else:
                print("[WARN] Login failed. Retrying login in 10 seconds...")
                time.sleep(10)

    creds, gc = get_google_services()
    executor  = concurrent.futures.ThreadPoolExecutor(max_workers=MAX_PARALLEL_ROWS)
    active_tasks = {}

    print(f"[GTT WORKER] Ready — {MAX_PARALLEL_ROWS} slots | poll every {POLL_INTERVAL}s")

    while True:
        try:
            if STOP_EVENT.is_set():
                print("Shutting down GTT Worker...")
                break

            done_rows = [r for r, f in active_tasks.items() if f.done()]
            for r in done_rows:
                try: active_tasks[r].result()
                except Exception as e: print(f"Row {r} failed: {e}")
                del active_tasks[r]

            free_slots = MAX_PARALLEL_ROWS - len(active_tasks)
            sheet     = gc.open_by_key(SHEET_ID)
            worksheet = sheet.worksheet(SHEET_NAME_GTT)
            records   = worksheet.get_all_values()

            if len(records) > 1:
                headers = records[0]
                st_col  = next((i for i, h in enumerate(headers) if str(h).strip().lower() == "status"), -1)
                ta_col  = next((i for i, h in enumerate(headers) if str(h).strip().lower().replace(" ","") == "taskaction"), -1)

                pending_rows = []
                for i, row in enumerate(records[1:], start=2):
                    if i in active_tasks: continue
                    sv = str(row[st_col]).strip().lower() if st_col != -1 and st_col < len(row) else ""
                    ta = str(row[ta_col]).strip().lower() if ta_col != -1 and ta_col < len(row) else ""
                    
                    if sv == "pending" and ("gtt" in ta or "sol" in ta):
                        pending_rows.append((i, row, ta))

                if pending_rows and free_slots > 0:
                    # Check LMS token and expiry (1 day) before processing tasks
                    valid_token = lms_client._load_token()
                    if not valid_token:
                        print("[LMS AUTH] Token expired or not found — attempting login...")
                        lms_client.token = None  # Force login to prompt/execute
                        valid_token = lms_client.login()
                    
                    if not valid_token:
                        print("[LMS AUTH] Failed to retrieve valid LMS token. Waiting and retrying...")
                        time.sleep(10)
                        continue
                    else:
                        lms_client.token = valid_token

                    print(f"🔍 {len(pending_rows)} GTT task(s) ({free_slots} slots free). Loading shared data...")
                    try:
                        cached_target_mapping = load_target_mapping(sheet)
                        time.sleep(1)
                        cached_repo_index = load_repo_data(sheet)
                        time.sleep(1)
                        cached_sol_prompts = load_solution_prompts(sheet)
                    except Exception as de:
                        print(f"⚠️ Failed to load shared data: {de}")
                        cached_target_mapping = {}
                        cached_repo_index = {}
                        cached_sol_prompts = {}

                    new_sub = 0
                    for i, row, sv in pending_rows:
                        if free_slots <= 0: break
                        print(f"Row {i}: Submitting GTT task (Status: {sv})...")

                        def _wrap(idx, rd, hds, ws, c, client, ctm, cri, csp):
                            try:
                                process_gtt_row(idx, rd, hds, ws, c, lms_client=client,
                                                cached_target_mapping=ctm, cached_repo_index=cri,
                                                cached_sol_prompts=csp)
                            except Exception as e:
                                print(f"Row {idx} Error: {e}\n{traceback.format_exc()}")

                        future = executor.submit(_wrap, i, row, headers, worksheet, creds,
                                                  lms_client, cached_target_mapping, cached_repo_index, cached_sol_prompts)
                        active_tasks[i] = future
                        free_slots -= 1
                        new_sub += 1

                    if new_sub: print(f"Submitted {new_sub} GTT task(s).")

            time.sleep(POLL_INTERVAL)

        except KeyboardInterrupt:
            print("\n[GTT WORKER] Stopped by Ctrl+C.")
            STOP_EVENT.set()
            break
        except Exception as e:
            print(f"[GTT WORKER] Loop Error: {e}")
            time.sleep(10)


if __name__ == "__main__":
    main()
