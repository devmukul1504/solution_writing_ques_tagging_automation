import os
import sys
import json
import re
import html
import threading
import concurrent.futures
from typing import List, Dict, Any
from lms_auth import LMSClient
from gtt_mapper import load_repo_data, batch_classify_questions, load_solution_prompts
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
import gspread
from google import genai as genai_new
from generation.solution_generator import generate_solution_for_question, generate_solution_via_flash_only

# --- CONFIGURATION ---
WRITE_TO_EXTERNAL_SHEET_ONLY = False
GTT_REPO_SHEET_ID = "1sZw77r3hxlKc3aqqCS1AzfL3djHXCO6jNb03Yg5eSfw"
TOKEN_FILE = 'token.json'
CLIENT_SECRET_FILE = 'oauth_client.json'
SCOPES = ['https://www.googleapis.com/auth/spreadsheets', 'https://www.googleapis.com/auth/drive']

# Pricing (Per 1M tokens)
# Gemini 3.7 Flash rates (Solution Generation & Verification)
FLASH_3_7_INPUT_PRICE_PER_1M = 0.75
FLASH_3_7_OUTPUT_PRICE_PER_1M = 3.75

# Gemini 3 Flash Preview rates (GTT Mapping / Taxonomy Tagging)
FLASH_3_PREVIEW_INPUT_PRICE_PER_1M = 0.50
FLASH_3_PREVIEW_OUTPUT_PRICE_PER_1M = 3.00

# Gemini 3.5 Flash rates (Fallback)
FLASH_3_5_INPUT_PRICE_PER_1M = 1.50
FLASH_3_5_OUTPUT_PRICE_PER_1M = 9.00

# Legacy aliases
INPUT_PRICE_PER_1M = FLASH_3_7_INPUT_PRICE_PER_1M
OUTPUT_PRICE_PER_1M = FLASH_3_7_OUTPUT_PRICE_PER_1M

# Session Stats
session_stats = {
    "tokens_in": 0,
    "tokens_out": 0,
    "total_cost": 0.0
}


def get_gspread_client():
    SCOPES = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    token_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'token.json')
    client_secret_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'oauth_client.json')
    creds = None
    if os.path.exists(token_file):
        creds = Credentials.from_authorized_user_file(token_file, SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(client_secret_file, SCOPES)
            creds = flow.run_local_server(port=0)
    return gspread.authorize(creds)


import time

class BatchSheetWriter:
    """Thread-safe batch writer for Google Sheets to prevent API rate-limit and concurrent write failures."""
    def __init__(self, spreadsheet_id=None, worksheet_name="logs", batch_size=5, expected_headers=None):
        self.spreadsheet_id = spreadsheet_id or GTT_REPO_SHEET_ID
        self.worksheet_name = worksheet_name
        self.batch_size = batch_size
        self.buffer = []
        self.lock = threading.Lock()
        self._ws = None
        self.expected_headers = expected_headers or [
            "qid", "task_name", "subject", "lms_co", "solution_phase_1", 
            "verification_log_1", "retry_solution", "verification_log_2", 
            "detected_co_phase_1", "detected_co_retry", "fail_reason_category", "co_updated", "timestamp"
        ]

    def _get_worksheet(self):
        if self._ws is not None:
            return self._ws
        gc = get_gspread_client()
        ss = gc.open_by_key(self.spreadsheet_id)
        
        ws = None
        for s in ss.worksheets():
            if s.title.lower() == self.worksheet_name.lower():
                ws = s
                break
        
        if ws is None:
            try:
                ws = ss.add_worksheet(title=self.worksheet_name, rows="1000", cols=str(max(20, len(self.expected_headers))))
            except Exception:
                ws = ss.get_worksheet(0)

        # Ensure headers exist
        try:
            headers = ws.row_values(1)
        except Exception:
            headers = []

        first_col = self.expected_headers[0].lower() if self.expected_headers else "qid"
        if not headers or first_col not in [str(h).lower() for h in headers]:
            try:
                ws.insert_row(self.expected_headers, 1)
            except Exception as he:
                print(f"  ⚠️ Could not insert headers in '{self.worksheet_name}': {he}")

        self._ws = ws
        return self._ws

    def add_row(self, row_data: list):
        with self.lock:
            self.buffer.append(row_data)
            if len(self.buffer) >= self.batch_size:
                self.flush_locked()

    def flush(self):
        with self.lock:
            self.flush_locked()

    def flush_locked(self):
        if not self.buffer:
            return
        
        # Truncate oversized string cells (<50k Google Sheets limit) so one huge HTML/SVG never drops the batch
        rows_to_write = []
        for row in self.buffer:
            clean_row = []
            for cell in row:
                if isinstance(cell, str) and len(cell) > 49000:
                    clean_row.append(cell[:48950] + "\n...[TRUNCATED]")
                else:
                    clean_row.append(cell)
            rows_to_write.append(clean_row)
        self.buffer.clear()
        
        max_attempts = 5
        for attempt in range(max_attempts):
            try:
                ws = self._get_worksheet()
                ws.append_rows(rows_to_write, value_input_option='USER_ENTERED')
                print(f"  📊 [BATCH WRITE SUCCESS] Written {len(rows_to_write)} row(s) to '{self.worksheet_name}' sheet.")
                return
            except Exception as e:
                err_str = str(e).lower()
                is_quota = "429" in err_str or "quota" in err_str or "rate limit" in err_str
                wait_s = max(2 ** attempt + 1, 16.0) if is_quota else (2 ** attempt + 1)
                print(f"  ⚠️ [BATCH WRITE] Attempt {attempt + 1}/{max_attempts} failed for '{self.worksheet_name}': {e} (retrying in {wait_s:.0f}s)")
                time.sleep(wait_s)
                self._ws = None

        print(f"  ❌ [BATCH WRITE ERROR] Failed to write {len(rows_to_write)} rows to '{self.worksheet_name}' sheet after {max_attempts} retries. Saving locally...")
        try:
            log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
            os.makedirs(log_dir, exist_ok=True)
            safe_ws = re.sub(r'[^A-Za-z0-9_-]+', '_', self.worksheet_name)
            fallback_path = os.path.join(log_dir, f"failed_sheet_rows_{safe_ws}.jsonl")
            with open(fallback_path, "a", encoding="utf-8", errors="replace") as f:
                for row in rows_to_write:
                    f.write(json.dumps({"worksheet": self.worksheet_name, "row": row}, ensure_ascii=False) + "\n")
            print(f"  💾 Saved {len(rows_to_write)} unsent row(s) to {fallback_path}")
        except Exception as save_err:
            print(f"  ❌ Failed to save unsent rows locally: {save_err}")


def get_subject_lang_from_gtt(gtt_subject: str) -> str:
    if not gtt_subject:
        return None
    subj_lower = gtt_subject.strip().lower()
    
    mapping = {
        "English": ["english literature", "english", "english pedagogy"],
        "Hindi": ["हिन्दी साहित्य", "हिन्दी", "hindi"],
        "Marathi": ["मराठी", "marathi"],
        "Telugu": ["telugu", "telugu grammar", "telugu literature"],
        "Bengali": ["bengali"],
        "Tamil": ["tamil grammar", "tamil literature", "tamil scholars and their contribution"],
        "Malayalam": ["malayalam"],
        "Gujarati": ["gujarati", "gujarati literature", "gujarati grammar", "ગુજરાતી"],
        "Kannada": [
            "kannada grammar ಕನ್ನಡ ವ್ಯಾಕರಣ",
            "kannada literature ಕನ್ನಡ ಸಾಹಿತ್ಯ",
            "kannada scholars and their contribution ಕನ್ನಡ ವಿದ್ವಾಂಸರು ಮತ್ತು ಅವರ ಕೊಡುಗೆಗಳು",
            "kannada"
        ],
        "Oria": ["ଓଡିଆ (odia)", "odia", "oria", "ଓଡିଆ", "ଓଡ଼ିଆ", "ଓଡ଼ିଆ (odia)"],
        "Sanskrit": ["संस्कृत", "sanskrit"],
        "Punjabi": ["punjabi"]
    }
    
    for lang, subjects in mapping.items():
        if subj_lower in [s.lower() for s in subjects]:
            return lang
    return None


def is_meaningful_solution(sol_html: str) -> bool:
    """Checks if the solution text is more than just a 'Correct Option is X' placeholder."""
    if not sol_html: return False
    
    # 0. Decode double-encoded HTML entities (e.g. &amp;nbsp; -> &nbsp; -> space)
    # We unescape twice to handle cases where the LMS has escaped the entities multiple times
    decoded_text = html.unescape(html.unescape(str(sol_html)))
    
    # If the solution contains an image tag, it is a handwritten/diagrammatic explanation and is highly meaningful.
    if "<img" in decoded_text.lower():
        return True
    
    # 1. Remove HTML tags (including those that were just decoded from &lt; &gt;)
    text = re.sub('<[^<]+?>', ' ', decoded_text)
    # 2. Normalize whitespace and lower case
    clean_text = re.sub(r'\s+', ' ', text).strip().lower()
    
    if not clean_text or len(clean_text) < 2: return False
    
    # 1. Length check: If the solution is extremely short (less than 100 characters), 
    # it is likely a dummy or placeholder.
    if len(clean_text) < 150:
        match_text = clean_text.rstrip('.').strip()
        patterns = [
            r"option\s+\d+$",
            r"^\d+$",
            r"correct\s+answer.*option\s+\d+$",
            r"the\s+correct\s+answer.*option\s+\d+$",
            r"the\s+correct\s+solution\s+is\s+\d+$",
            r"correct\s+option\s+is\s+\d+$",
            r"answer\s+is\s+\d+$",
            r"hence\s+option\s+\d+\s+is\s+the\s+correct\s+answer$",
            r"^sol[:\s]*$",
            r"^solution[:\s]*$",
            r"correct\s+answer\s+is\s+.*$"
        ]
        # If it matches any placeholder pattern, it's NOT meaningful
        for p in patterns:
            if re.search(p, match_text):
                return False
        
        # If it's just very short but doesn't match a pattern, we still might want to treat it as non-meaningful
        # if the user specifically asked for < 100 chars to be "dummy".
        # However, to avoid false positives for valid short solutions, we check word count too.
        words = clean_text.split()
        if len(words) < 15: # Less than 10 words is almost certainly not a real explanation
            return False

    return True

def get_google_gc():
    """Authenticate and return gspread client."""
    creds = None
    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(CLIENT_SECRET_FILE, SCOPES)
            creds = flow.run_local_server(port=0)
        with open(TOKEN_FILE, 'w') as token:
            token.write(creds.to_json())
    
    return gspread.authorize(creds)

def load_target_mapping(spreadsheet):
    """Loads targetMapping sheet to map TargetName to allowed Subjects."""
    try:
        ws = spreadsheet.worksheet('targetMapping')
        records = ws.get_all_values()
        mapping = {}
        for row in records[1:]:
            if not row or not row[0].strip():
                continue
            t_name = row[0].strip().lower()
            # Normalize all subjects to lower case for strict matching
            subjects = [col.strip().lower() for col in row[1:] if col.strip()]
            mapping[t_name] = subjects
        return mapping
    except Exception as e:
        print(f"⚠️ Could not load targetMapping: {e}")
        return {}

def format_lms_question_for_mapping(lms_q: Dict[str, Any]) -> Dict[str, Any]:
    """Map LMS question fields to the format expected by gtt_mapper."""
    statement = ""
    comp_en = ""
    option_texts = []
    
    for lang in ["en", "hn", "hi", "mr", "ta", "te", "pa", "gu", "kn", "ml", "or"]:
        lang_data = lms_q.get(lang, {})
        if lang_data:
            val = lang_data.get("value", "")
            if val:
                statement = val
                comp_en = lang_data.get("comp", "")
                options_raw = lang_data.get("options", [])
                option_texts = [opt.get("value", "") for opt in options_raw if opt.get("value")]
                if statement or option_texts:
                    break

    # Extract existing tags (globalConcepts)
    concepts = lms_q.get("globalConcepts", [])
    existing_path = "None"
    if concepts:
        c = concepts[0]
        parts = []
        for key in ["s", "c", "t", "st", "st1", "st2"]:
            val = c.get(key, {})
            name = val.get("name") if isinstance(val, dict) else None
            if name: parts.append(name)
        if parts:
            existing_path = " > ".join(parts)

    q_mapped = {
        "q_idx": lms_q.get("_id", "unknown"),
        "statement_en": statement,
        "comp_en": comp_en,
        "question_html": statement, # Fallback
        "subject": lms_q.get("subject", {}).get("name") if isinstance(lms_q.get("subject"), dict) else lms_q.get("subject", ""),
        "options": option_texts,
        "existing_path": existing_path,
        "raw_lms_q": lms_q # Store for solution generation
    }
    return q_mapped

def fetch_comprehension_context(lms_q: Dict[str, Any], lms_client: LMSClient) -> str:
    """If the question is part of a comprehension set, fetch sibling context to find the passage/table."""
    en_data = lms_q.get("en", {})
    comp_en = en_data.get("comp", "")
    if comp_en and len(comp_en.strip()) > 50:
        return comp_en

    # Try finding compId
    comp_id = (
        lms_q.get("compId") or
        en_data.get("compId") or
        (lms_q.get("hn") or {}).get("compId")
    )
    
    if not comp_id:
        # Try linkedQIDs
        linked = lms_q.get("linkedQIDs") or []
        if linked:
            print(f"  🔍 Fetching linked context for mapping ({len(linked)} questions)...")
            siblings = lms_client.get_questions_by_ids(linked)
            for s in siblings:
                s_en = s.get("en", {})
                if s_en.get("comp"): return s_en["comp"]
                if s.get("type") == "comprehension": return s_en.get("value", "")
        return ""

    print(f"  🔍 Fetching comprehension context for mapping (compId: {comp_id})...")
    siblings = lms_client.get_comp_questions(str(comp_id))
    for s in siblings:
        s_en = s.get("en", {})
        if s_en.get("comp"): return s_en["comp"]
        if s.get("type") == "comprehension": return s_en.get("value", "")
    

def calculate_cost(tokens_in: int, tokens_out: int, model: str = "gemini-3.7-flash"):
    """Calculates cost in USD based on input/output pricing per 1M tokens for the given model.
    Uses actual tokens directly without scaling or multiplying token counts.
    """
    m = str(model).lower()
    if "3.5" in m:
        in_price = FLASH_3_5_INPUT_PRICE_PER_1M
        out_price = FLASH_3_5_OUTPUT_PRICE_PER_1M
    elif "preview" in m or m == "gemini-3-flash-preview":
        in_price = FLASH_3_PREVIEW_INPUT_PRICE_PER_1M
        out_price = FLASH_3_PREVIEW_OUTPUT_PRICE_PER_1M
    elif "3.7" in m or "flash" in m:
        in_price = FLASH_3_7_INPUT_PRICE_PER_1M
        out_price = FLASH_3_7_OUTPUT_PRICE_PER_1M
    else:
        in_price = FLASH_3_7_INPUT_PRICE_PER_1M
        out_price = FLASH_3_7_OUTPUT_PRICE_PER_1M

    in_cost = (tokens_in / 1_000_000) * in_price
    out_cost = (tokens_out / 1_000_000) * out_price
    return in_cost, out_cost, in_cost + out_cost

# (Local definition removed, imported from generation.solution_generator)

def match_subjects_to_repo(repo_index, user_input_str):
    """Helper to match user-input subject strings to raw Name|ID keys in repo."""
    if not user_input_str or not user_input_str.strip():
        return None
    
    # Map from clean name (lower) to raw Name|ID list
    name_to_raw = {}
    for raw_key in repo_index.keys():
        name = str(raw_key).split('|')[0].strip().lower()
        if name not in name_to_raw:
            name_to_raw[name] = []
        name_to_raw[name].append(raw_key)
        
    user_queries = [s.strip().lower() for s in user_input_str.split(',') if s.strip()]
    matched_raw = []
    
    available_names = list(name_to_raw.keys())
    for query in user_queries:
        # Strict exact matching (case-insensitive)
        found = []
        for name in available_names:
            if query == name:
                found.extend(name_to_raw[name])

        if query in ('reasoning', 'logical reasoning', 'general intelligence', 'general intelligence and reasoning'):
            for exp in ('logical reasoning', 'verbal reasoning'):
                if exp in name_to_raw:
                    found.extend(name_to_raw[exp])
        if found:
            matched_raw.extend(found)
        else:
            print(f"  ⚠️ No match found in GTT Repository for: '{query}'")
            
    return list(set(matched_raw)) if matched_raw else None

def main():
    print("🚀 GTT Automated Tagger (QID Interface)")
    print("-" * 40)

    # 1. Initialize Clients
    lms_client = LMSClient()
    if not lms_client.token:
        print("🔑 LMS Login Required...")
        lms_client.login()
    
    try:
        gc = get_google_gc()
        spreadsheet = gc.open_by_key(GTT_REPO_SHEET_ID)
    except Exception as e:
        print(f"❌ Google Sheets Auth Error: {e}")
        return

    # 2. Load GTT Repo (Taxonomy)
    repo_index = load_repo_data(spreadsheet)
    if not repo_index:
        print("❌ Could not load GTT Repository data.")
        return
        
    solution_prompts = load_solution_prompts(spreadsheet)

    # 3. Interactive Subject Filter (Direct Run Only)
    print("\n" + "-"*40)
    print("💡 SUBJECT FILTER: Restrict tagging to specific domains (English, Quant, GS etc.)")
    print("   Matches against 'Subject' column in GTT Repository.")
    subj_query = input("Enter allowed Subjects (comma-separated, or leave blank for ALL): ").strip()
    allowed_subjects = match_subjects_to_repo(repo_index, subj_query)
    
    if allowed_subjects:
        # Just display the names for feedback
        names = sorted(list(set([str(s).split('|')[0].strip() for s in allowed_subjects])))
        print(f"🎯 Subject filter active: {', '.join(names)}")
    else:
        print("🌍 No filter applied. Searching across all subjects.")

    while True:
        print("\n" + "="*40)
        qids_input = input("Enter Question ID(s) (comma-separated, or 'q' to quit): ").strip()
        if qids_input.lower() == 'q':
            break
        if not qids_input:
            continue
            
        qids = [q.strip().replace("'", "").replace('"', "") for q in qids_input.split(',') if q.strip()]
        
        for qid in qids:
            print(f"\n🔍 Processing QID: {qid}...")
            # 4. Fetch from LMS
            lms_q = lms_client.get_question_details(qid)
            
            if not lms_q:
                print(f"❌ Question {qid} not found in LMS.")
                continue
            
            # --- SKIP IF ALREADY MARKED ---
            has_tags = bool(lms_q.get("globalConcepts"))
            has_sol = False
            langs_to_check = ["en"]
            subj_lang = lms_q.get("subjectLang")
            if subj_lang:
                subj_lang_clean = str(subj_lang).strip().lower()
                lang_map_reverse = {
                    "hindi": ["hn"],
                    "marathi": ["mr"],
                    "gujarati": ["gu"],
                    "tamil": ["ta"],
                    "telugu": ["te"],
                    "kannada": ["kn"],
                    "malayalam": ["ml"],
                    "bengali": ["bn"],
                    "punjabi": ["pa"],
                    "odia": ["or", "oria"],
                    "oria": ["or", "oria"],
                    "assamese": ["as"],
                    "urdu": ["ur"],
                    "sanskrit": ["sanskrit", "sa"]
                }
                for lang_name, keys in lang_map_reverse.items():
                    if lang_name in subj_lang_clean:
                        for k in keys:
                            if k not in langs_to_check:
                                langs_to_check.append(k)
            for lang_key in langs_to_check:
                if lang_key in lms_q and isinstance(lms_q[lang_key], dict):
                    for s_entry in lms_q[lang_key].get("sol", []):
                        sol_val = str(s_entry.get("value", "")).strip()
                        if s_entry.get("type") == "tb" and is_meaningful_solution(sol_val):
                            has_sol = True
                            break
                    if has_sol:
                        break
            
            # If GTT is already present, check if subjectLang needs update based on that existing GTT subject
            subject_lang_needs_update = False
            if has_tags:
                existing_concepts = lms_q.get("globalConcepts", [])
                if existing_concepts and len(existing_concepts) == 1:
                    existing_subj = existing_concepts[0].get("s", {}).get("title", "")
                    target_subject_lang = get_subject_lang_from_gtt(existing_subj)
                    current_subject_lang = lms_q.get("subjectLang")
                    if target_subject_lang is not None and target_subject_lang != current_subject_lang:
                        subject_lang_needs_update = True
            
            if has_tags and has_sol and not subject_lang_needs_update:
                print(f"  ⏭️  QID {qid}: Already has GTT tags and solution. Skipping.")
                continue

            # 5. Process for Mapping
            internal_q = format_lms_question_for_mapping(lms_q)
            
            # 6. Run GTT Mapping (respecting allowed_subjects) only if tags are not present
            if not has_tags:
                # 5.1 Ensure Comprehension Context for Mapping
                if not internal_q.get("comp_en") or len(internal_q["comp_en"].strip()) < 10:
                    comp_ctx = fetch_comprehension_context(lms_q, lms_client)
                    if comp_ctx:
                        internal_q["comp_en"] = comp_ctx
                        print(f"  📚 Comprehension context attached ({len(comp_ctx)} chars)")
                
                mapped_list, stats = batch_classify_questions([internal_q], repo_index, allowed_subjects=allowed_subjects)
                q = mapped_list[0]
                objs = q.get("tag_objects", {})
            else:
                objs = {}
                concepts = lms_q.get("globalConcepts", [])
                if concepts:
                    objs = {k: concepts[0].get(k) for k in ["s", "c", "t", "st", "st1", "st2"] if concepts[0].get(k)}
                q = internal_q
                q["tag_objects"] = objs
                stats = {"tokens_in": 0, "tokens_out": 0}
            
            def _fmt(key):
                obj = objs.get(key)
                if not obj or not obj.get("title"): return "None"
                return f"{obj.get('title')} ({obj.get('id')})" if obj.get('id') else obj.get('title')

            print("\n" + "✅ [TAGGING RESULT]")
            print(f"  QID:      {qid}")
            print(f"  Existing Tags (LMS): {q.get('existing_path')}")
            print("-" * 20)
            print(f"  Subject:   {_fmt('s')}")
            print(f"  Chapter:   {_fmt('c')}")
            print(f"  Topic:     {_fmt('t')}")
            
            if objs.get('st'):  print(f"  SubTopic:  {_fmt('st')}")
            if objs.get('st1'): print(f"  Level 1  : {_fmt('st1')}")
            if objs.get('st2'): print(f"  Level 2  : {_fmt('st2')}")
                
            print(f"  Confidence: {q.get('confidence', 0.0)}%")
            print("-" * 20)

            # Display Tagging Cost
            ti = stats.get("tokens_in", 0)
            to = stats.get("tokens_out", 0)
            _, _, cost = calculate_cost(ti, to, model="gemini-3-flash-preview")
            session_stats["tokens_in"] += ti
            session_stats["tokens_out"] += to
            session_stats["total_cost"] += cost
            print(f"💰 [TAGGING COST] Input: {ti} | Output: {to} | Cost: ${cost:.5f}")

            # 8. Final Interactive Actions
            print("\n🚀 ACTIONS:")
            print("  [y] Update BOTH Tags & Solution")
            print("  [t] Update TAGS Only")
            print("  [s] Update SOLUTION Only")
            print("  [n] Skip / Next QID")
            
            choice = input("\nChoose action: ").strip().lower()
            
            if choice in ['y', 't', 's']:
                # Run reverse translation check
                gtt_subj_name = objs.get("s", {}).get("title", "") if (objs and objs.get("s")) else internal_q.get("subject", "")
                target_subject_lang = get_subject_lang_from_gtt(gtt_subj_name) if gtt_subj_name else None
                is_reverse_trans = check_reverse_translation_needed(lms_q, target_subject_lang, gtt_subject_name=gtt_subj_name, target_name=target_name)
                if is_reverse_trans:
                    print(f"  ⚠️ QID {qid} requires reverse translation (no subjectLang and >=70% non-English content).")
                    if qid not in session_stats.get("reverse_trans_qids", []):
                        session_stats.setdefault("reverse_trans_qids", []).append(qid)

            if choice in ['y', 't']:
                # PUSH TAGS
                concept_value = {k: objs.get(k) for k in ["s", "c", "t", "st", "st1", "st2"]}
                concept_value = {k: v for k, v in concept_value.items() if v is not None}
                
                if not concept_value:
                    print("⚠️ No GTT tags identified. Skipping tag update.")
                else:
                    gtt_subject_name = concept_value.get("s", {}).get("title", "")
                    target_subject_lang = get_subject_lang_from_gtt(gtt_subject_name)
                    current_subject_lang = lms_q.get("subjectLang")
                    subject_lang_needs_update = (target_subject_lang is not None) and (target_subject_lang != current_subject_lang)
                    
                    existing_concepts = lms_q.get("globalConcepts", [])
                    is_redundant = False
                    if concept_value and existing_concepts and len(existing_concepts) == 1:
                        if concept_value == existing_concepts[0]:
                            is_redundant = True
                    
                    res_tags = {"success": True}
                    if not is_redundant:
                        print(f"📡 Pushing globalConcepts...")
                        if lms_q.get("globalConcepts"):
                            remove_payload = []
                            for gc in lms_q.get("globalConcepts"):
                                remove_payload.append({"op": "remove", "path": "globalConcepts", "value": gc})
                            if remove_payload:
                                lms_client.patch_question(qid, remove_payload)
                        
                        add_payload = [{"op": "add", "path": "globalConcepts", "value": concept_value}]
                        res_tags = lms_client.patch_question(qid, add_payload)
                    else:
                        print("⏭️ GTT tags are already up-to-date. Skipping GTT update.")
                    
                    if subject_lang_needs_update:
                        print(f"  📝 Mapping subjectLang to: {target_subject_lang} via PUT...")
                        lms_client.update_subject_lang(qid, target_subject_lang)
                        
                if res_tags.get("success") or res_tags.get("status") in (200, "success"):
                    print("✅ Tags/subjectLang update completed!")
                else:
                    print(f"❌ Tag update failed: {res_tags.get('message')}")

            if choice in ['y', 's']:
                # Check reverse translation requirement
                gtt_subj_name = objs.get("s", {}).get("title", "") if (objs and objs.get("s")) else internal_q.get("subject", "")
                target_subject_lang = get_subject_lang_from_gtt(gtt_subj_name) if gtt_subj_name else None
                is_reverse_trans = check_reverse_translation_needed(lms_q, target_subject_lang, gtt_subject_name=gtt_subj_name, target_name=target_name)
                
                skip_sol = False
                if is_reverse_trans:
                    print(f"⚠️ QID {qid} requires reverse translation (no subjectLang and >=70% non-English content). Skipping solution writing.")
                    skip_sol = True
                
                if not skip_sol:
                    print("🧠 Generating solution based on identified taxonomy...")
                    # Build comp set context so sibling question data is available
                    _comp_ctx = None
                    try:
                        # 1. Try finding compId (Standard Comprehension)
                        _en  = lms_q.get("en") or {}
                        _hn  = lms_q.get("hn") or {}
                        _comp_id = (
                            lms_q.get("compId") or
                            _en.get("compId") or
                            _hn.get("compId") or
                            (q.get("raw_lms_q") or {}).get("compId") or
                            (((q.get("raw_lms_q") or {}).get("en")) or {}).get("compId")
                        )
                        
                        if _comp_id:
                            print(f"  🔍 Detected compId: {_comp_id}")
                            _siblings = lms_client.get_comp_questions(str(_comp_id))
                            if _siblings and len(_siblings) > 1:
                                _comp_ctx = _siblings
                                print(f"  📚 Comp set context loaded ({len(_siblings)} questions via compId)")
                            else:
                                print(f"  ℹ️ CompId found but no siblings returned.")
                        
                        # 2. Try finding linkedQIDs (Common for English/Cloze/Linked Sets)
                        if not _comp_ctx:
                            _linked = lms_q.get("linkedQIDs") or []
                            if _linked and len(_linked) > 1:
                                print(f"  🔍 Detected linkedQIDs: {len(_linked)} questions")
                                _siblings = lms_client.get_questions_by_ids(_linked)
                                if _siblings:
                                    _comp_ctx = _siblings
                                    print(f"  📚 Linked set context loaded ({len(_siblings)} questions via linkedQIDs)")
                        
                        if not _comp_ctx:
                            print(f"  ℹ️ No compId or linkedQIDs found — standalone question context.")
                    except Exception as _ce:
                        print(f"  ⚠️ Could not fetch sibling context: {_ce}")
                    res_tuple = generate_solution_for_question(q, solution_prompts, comp_set_context=_comp_ctx)
                    solution_text, si, so, stxt, srsn, det_co, curr_co, v_failed, v_regen, v_fail_reason, *extra = res_tuple
                    sol_cost = calculate_cost(si, so, model="gemini-3.7-flash")[2]
                    if v_failed:
                        print(f"  ❌ Solution verification FAILED (confidence/correctness below threshold). Discarding solution.")
                        print(f"  🔄 [FALLBACK] Generating fallback solution using gemini-3.5-flash...")
                        res_flash = generate_solution_via_flash_only(q, solution_prompts, comp_set_context=_comp_ctx)
                        solution_text, si_f, so_f, stxt_f, srsn_f, det_co_f, curr_co_f, _, _, _, *extra_f = res_flash
                        if solution_text:
                            print(f"  ✅ Fallback solution generated successfully using gemini-3.5-flash.")
                            si += si_f
                            so += so_f
                            sol_cost += calculate_cost(si_f, so_f, model="gemini-3.5-flash")[2]
                            if det_co_f and curr_co_f and det_co_f != curr_co_f:
                                det_co = det_co_f
                                curr_co = curr_co_f
                        else:
                            print(f"  ❌ Fallback solution generation failed.")
                            solution_text = None
                else:
                    solution_text = None
                
                if si or so:
                    session_stats["tokens_in"] += si
                    session_stats["tokens_out"] += so
                    session_stats["total_cost"] += sol_cost
                    print(f"💰 [SOLUTION COST] Input: {si} | Output: {so} | Cost: ${sol_cost:.5f}")

                if solution_text:
                    print(f"📡 Pushing solution to LMS...")
                    new_co = None
                    enable_co_update = os.getenv("ENABLE_CO_UPDATE", "false").lower() == "true"
                    if det_co and curr_co and det_co != curr_co and enable_co_update:
                        new_co = det_co
                        print(f"  [CO UPDATE] QID: {qid} | LMS={curr_co} -> Gemini={det_co} (Mismatch! Updating...)")
                    elif det_co and curr_co and det_co != curr_co:
                        print(f"  [CO MISMATCH NOTED] QID: {qid} | LMS={curr_co} vs Gemini={det_co} (CO auto-update disabled; preserving LMS CO).")
                    res_sol = lms_client.update_question_solution(qid, solution_text, new_co=new_co)
                    if res_sol.get("success") or res_sol.get("status") in (200, "success"):
                        print("✅ Solution updated successfully!")
                        if new_co is not None:
                            try:
                                with results_lock:
                                    results["updated_co_qids"].append(qid)
                            except NameError:
                                pass
                        # Track translation tokens if any (uses gemini-3-flash-preview)
                        tr_in = res_sol.get("tokens_in", 0)
                        tr_out = res_sol.get("tokens_out", 0)
                        session_stats["tokens_in"] += tr_in
                        session_stats["tokens_out"] += tr_out
                        if tr_in or tr_out:
                            session_stats["total_cost"] += calculate_cost(tr_in, tr_out, model="gemini-3-flash-preview")[2]
                    else:
                        print(f"❌ Solution update failed: {res_sol.get('message')}")
                else:
                    print("⚠️ Solution generation failed.")

    # 10. Summary on exit
    print("\n" + "="*40)
    print("📊 SESSION COST SUMMARY")
    print("-" * 40)
    print(f"  Total Input Tokens:  {session_stats['tokens_in']}")
    print(f"  Total Output Tokens: {session_stats['tokens_out']}")
    print(f"  Total Session Cost:  ${session_stats['total_cost']:.5f}")
    print("="*40)

def resolve_section_subjects(rule_subjects: List[str], repo_keys: List[str]) -> List[str]:
    """
    Resolves section rule subjects against GTT repository keys using strict exact matching
    (case-insensitive, whitespace-trimmed) on the top-level subject name.
    Ensures that 'Mathematics' strictly matches 'Mathematics' and never 'Engineering Mathematics'.
    """
    name_to_raw: Dict[str, List[str]] = {}
    for raw_key in repo_keys:
        clean_name = str(raw_key).split('|')[0].strip().lower()
        if clean_name not in name_to_raw:
            name_to_raw[clean_name] = []
        name_to_raw[clean_name].append(raw_key)

    matched_keys: List[str] = []
    for r_sub in rule_subjects:
        r_clean = r_sub.strip().lower()
        if not r_clean:
            continue
        # Strict exact match against repo subject name
        if r_clean in name_to_raw:
            matched_keys.extend(name_to_raw[r_clean])
        # Include both Logical Reasoning and Verbal Reasoning when reasoning is specified
        if r_clean in ('reasoning', 'logical reasoning', 'general intelligence', 'general intelligence and reasoning'):
            for exp in ('logical reasoning', 'verbal reasoning'):
                if exp in name_to_raw:
                    matched_keys.extend(name_to_raw[exp])

    return list(dict.fromkeys(matched_keys))

def parse_section_mapping(mapping_str: str) -> list:
    """
    Parses '1-25: Mathematics | 26-50: Quantitative Aptitude' into a structured list of rules:
    [ (1, 25, ["Mathematics"]), (26, 50, ["Quantitative Aptitude"]) ]
    """
    if not mapping_str or not mapping_str.strip():
        return []
    
    rules = []
    parts = re.split(r'[|\n]', str(mapping_str))

    for part in parts:
        if ":" not in part:
            continue
        range_part, subjects_part = part.split(":", 1)
        
        range_match = re.search(r'(\d+)\s*-\s*(\d+)', range_part)
        if not range_match:
            continue
        start, end = int(range_match.group(1)), int(range_match.group(2))
        
        subjects = [s.strip() for s in subjects_part.split(",") if s.strip()]
        rules.append((start, end, subjects))
    return rules

def check_reverse_translation_needed(lms_q, target_subj_lang, gtt_subject_name=None, target_name=None):
    subj = lms_q.get("subject", {})
    subj_name = ""
    if isinstance(subj, dict):
        subj_name = str(subj.get("name", "")).strip().lower()
    else:
        subj_name = str(subj).strip().lower()

    if gtt_subject_name:
        subj_name += " " + str(gtt_subject_name).strip().lower()

    tsl = str(target_subj_lang or "").strip().lower()
    t_name = str(target_name or "").strip().lower()

    # Define the exact language subjects
    language_subjects = {
        "hindi", "हिंदी", "हिन्दी", "हिन्दी साहित्य", "हिंदी साहित्य", "hindi literature", "साहित्य",
        "marathi", "मराठी", "gujarati", "गुजराती", "tamil", "तमिळ", "telugu", "तेलगू",
        "bengali", "बंगाली", "kannada", "कन्नड", "punjabi", "पंजाबी", "oria", "odia", 
        "sanskrit", "संस्कृत", "english", "urdu", "assamese", "malayalam"
    }

    # 1. If it is a language subject, we bypass/skip reverse translation
    is_lang_subj = (
        any(lang in subj_name for lang in language_subjects) or
        any(lang in tsl for lang in language_subjects) or
        any(lang in t_name for lang in language_subjects)
    )
    if is_lang_subj:
        return False

    # 2. For non-language subjects (like Quantitative Aptitude, History, Science, etc.):
    current_subject_lang = lms_q.get("subjectLang")
    is_empty_lang = False
    if not current_subject_lang:
        is_empty_lang = True
    else:
        lang_str = str(current_subject_lang).strip().lower()
        if lang_str in ("", "none", "null", "undefined"):
            is_empty_lang = True

    # Regional language identifiers for checking marked/target language
    regional_langs = {
        "oria", "odia", "marathi", "mr", "मराठी", "hindi", "hi", "hn", "हिंदी", "हिन्दी", 
        "gujarati", "gu", "गुजराती", "tamil", "ta", "तमिळ", "telugu", "te", "तेलगू",
        "bengali", "bn", "बंगाली", "kannada", "kn", "कन्नड", "punjabi", "pa", "पंजाबी",
        "sanskrit", "sa", "संस्कृत", "urdu", "ur", "assamese", "as", "malayalam", "ml"
    }

    # A. If subjectLang in LMS is already marked as a regional language, skip translation
    if not is_empty_lang:
        current_lang_clean = str(current_subject_lang).strip().lower()
        if any(lang in current_lang_clean for lang in regional_langs):
            return False

    # B. If we are going to mark/update subjectLang to a regional language, skip translation
    if tsl and any(lang in tsl for lang in regional_langs):
        return False

    # C. Otherwise, check content. If >= 70% text is not in English, it requires reverse translation
    en_block = lms_q.get("en")
    if en_block:
        en_val = en_block.get("value")
        if en_val:
            decoded_en = html.unescape(html.unescape(str(en_val)))
            text_no_math = re.sub(r"<span[^>]*class=['\"]math-tex['\"][^>]*>.*?</span>", "", decoded_en, flags=re.IGNORECASE)
            text_no_math = re.sub(r"\\\(.*?\\\)", "", text_no_math)
            text_no_math = re.sub(r"\\\[.*?\\\]", "", text_no_math)
            text_no_math = re.sub(r"\$\$.*?\$\$", "", text_no_math)
            text_no_math = re.sub(r"\$.*?\$", "", text_no_math)
            
            clean_en = re.sub('<[^<]+?>', ' ', text_no_math)
            clean_en = re.sub(r'\s+', ' ', clean_en).strip()
            
            # Identify regional Indian and non-Latin scripts (Devanagari, Bengali, Tamil, Telugu, Gujarati, Kannada, Odia, Punjabi, Malayalam, Urdu)
            def _is_regional_script(ch):
                cp = ord(ch)
                return (
                    (0x0900 <= cp <= 0x097F) or  # Devanagari (Hindi, Marathi, Sanskrit)
                    (0x0980 <= cp <= 0x09FF) or  # Bengali / Assamese
                    (0x0A00 <= cp <= 0x0A7F) or  # Gurmukhi (Punjabi)
                    (0x0A80 <= cp <= 0x0AFF) or  # Gujarati
                    (0x0B00 <= cp <= 0x0B7F) or  # Odia
                    (0x0B80 <= cp <= 0x0BFF) or  # Tamil
                    (0x0C00 <= cp <= 0x0C7F) or  # Telugu
                    (0x0C80 <= cp <= 0x0CFF) or  # Kannada
                    (0x0D00 <= cp <= 0x0D7F) or  # Malayalam
                    (0x0600 <= cp <= 0x06FF)     # Urdu / Arabic
                )

            # Only evaluate actual alphabetic characters (ignore math symbols like ×, ÷, ±, √, numbers, spaces, and punctuation)
            alpha_chars = [c for c in clean_en if c.isalpha()]
            
            # Pure arithmetic/equations without textual sentence do not require reverse translation
            if len(alpha_chars) >= 5:
                non_english_chars = [c for c in alpha_chars if _is_regional_script(c)]
                pct = len(non_english_chars) / len(alpha_chars)
                if pct >= 0.70:
                    # Non-language subject with Non-English/regional content needs reverse translation
                    return True

    return False

def run_tagging_for_qids(qid_string, spreadsheet, lms_client=None, target_name=None, stop_event=None, do_solution=True, do_tagging=True, trivia_tags=None, api_key=None, 
                         cached_target_mapping=None, cached_repo_index=None, cached_sol_prompts=None, section_mapping=None, replace_solution=False, task_name=None, old_ca=False):
    """
    Headless entry point for tagging a batch of QIDs.
    Used by automation_worker.py
    """
    if not qid_string: return {"success_count": 0, "fail_count": 0, "errors": [], "tokens_in": 0, "tokens_out": 0, "tag_tokens_in": 0, "tag_tokens_out": 0, "sol_tokens_in": 0, "sol_tokens_out": 0, "updated_co_qids": [], "review_req_qids": [], "reverse_trans_qids": [], "subject_lang_qids": [], "sol_trans_qids": [], "sw_trans_hn_qids": [], "sw_trans_multi_qids": [], "full_trans_qids": [], "reasoning_gtt_qids": [], "lr_review_req_qids": [], "lr_direct_upload_qids": []}
    
    qids = [q.strip().replace("'", "").replace('"', "") for q in str(qid_string).split(",") if q.strip()]
    if not qids: return {"success_count": 0, "fail_count": 0, "errors": [], "tokens_in": 0, "tokens_out": 0, "tag_tokens_in": 0, "tag_tokens_out": 0, "sol_tokens_in": 0, "sol_tokens_out": 0, "updated_co_qids": [], "review_req_qids": [], "reverse_trans_qids": [], "subject_lang_qids": [], "sol_trans_qids": [], "sw_trans_hn_qids": [], "sw_trans_multi_qids": [], "full_trans_qids": [], "reasoning_gtt_qids": [], "lr_review_req_qids": [], "lr_direct_upload_qids": []}

    # LMS Client init
    if not lms_client:
        lms_client = LMSClient()
        if not lms_client.token:
            lms_client.login()

    logs_batch_writer = BatchSheetWriter(spreadsheet_id=GTT_REPO_SHEET_ID, worksheet_name="logs", batch_size=5)
    sheet1_batch_writer = BatchSheetWriter(spreadsheet_id="1bt_TxAWvF1gYL58J3PKu8OM2djdqEE6vktgUz7gENYk", worksheet_name="Sheet1", batch_size=5, expected_headers=["qid", "solution"]) if WRITE_TO_EXTERNAL_SHEET_ONLY else None


    # 1. Resolve Target Mapping
    allowed_subjects = None
    has_section_map = bool(section_mapping and str(section_mapping).strip())
    
    # Use section mapping instead of target name if present
    if has_section_map:
        print("🎯 [Auto-Tagger] SectionMapping present. Section-based mapping takes priority; TargetName mapping ignored.")
    elif target_name and str(target_name).strip():
        target_mapping = cached_target_mapping if cached_target_mapping is not None else load_target_mapping(spreadsheet)
        t_name_clean = str(target_name).strip().lower()
        if t_name_clean in target_mapping:
            allowed_subjects = target_mapping[t_name_clean]
            if allowed_subjects:
                has_hindi = False
                for s in allowed_subjects:
                    s_norm = str(s).strip().lower()
                    if s_norm in ("हिन्दी", "हिंदी", "हिन्दी साहित्य", "हिंदी साहित्य", "hindi", "hindi literature"):
                        has_hindi = True
                        break
                has_reasoning = any(
                    ("reasoning" in str(s).strip().lower() or str(s).strip().lower() in ("logic", "logical reasoning"))
                    and "digital" not in str(s).strip().lower()
                    for s in allowed_subjects
                )
                if has_hindi:
                    for item in ["हिन्दी", "हिंदी", "हिन्दी साहित्य", "हिंदी साहित्य"]:
                        if item not in allowed_subjects:
                            allowed_subjects = list(allowed_subjects) + [item]
                if has_reasoning:
                    for item in ["Logical Reasoning", "Verbal Reasoning"]:
                        if item not in allowed_subjects and item.lower() not in [x.lower() for x in allowed_subjects]:
                            allowed_subjects = list(allowed_subjects) + [item]
            print(f"🎯 [Auto-Tagger] Target '{target_name}' active. Restricted to: {allowed_subjects}")
        else:
            print(f"❌ [Auto-Tagger] TargetName '{target_name}' not found in mapping. Skipping Row.")
            return {"success_count": 0, "fail_count": len(qids), "errors": [f"Target '{target_name}' not found"], "tokens_in": 0, "tokens_out": 0, "tag_tokens_in": 0, "tag_tokens_out": 0, "sol_tokens_in": 0, "sol_tokens_out": 0}

    # Parse section mapping rules
    section_rules = parse_section_mapping(section_mapping)

    # 2. Load Taxonomy (pass combined allowed_subjects and section subjects to load_repo_data for early filtering)
    print("📊 [Auto-Tagger] Loading GTT Repository data...")
    section_subjects = []
    if section_rules:
        for _, _, subs in section_rules:
            section_subjects.extend(subs)
    combined_allowed = None
    if allowed_subjects is not None or section_subjects:
        combined_allowed = []
        if allowed_subjects:
            combined_allowed.extend(allowed_subjects)
        if section_subjects:
            combined_allowed.extend(section_subjects)
        combined_allowed = list(dict.fromkeys(combined_allowed))

    repo_index = cached_repo_index if cached_repo_index is not None else load_repo_data(spreadsheet, allowed_subjects=combined_allowed)
    solution_prompts = cached_sol_prompts if cached_sol_prompts is not None else load_solution_prompts(spreadsheet)
    
    if not repo_index:
        if allowed_subjects:
            print(f"❌ [Auto-Tagger] No matching subjects found for {allowed_subjects} in Repository. Aborting.")
        else:
            print("❌ [Auto-Tagger] Could not load GTT Repository data. Aborting.")
        return {"success_count": 0, "fail_count": len(qids), "errors": ["Repo load failed"], "tokens_in": 0, "tokens_out": 0, "tag_tokens_in": 0, "tag_tokens_out": 0, "sol_tokens_in": 0, "sol_tokens_out": 0}

    results = {
        "success_count": 0, "fail_count": 0, "errors": [], 
        "tokens_in": 0, "tokens_out": 0, 
        "tag_tokens_in": 0, "tag_tokens_out": 0, 
        "sol_tokens_in": 0, "sol_tokens_out": 0,
        "sol_tokens_text": 0, "sol_tokens_rsn": 0,
        "sol_updated": 0, "sol_skipped": 0, "gtt_skipped": 0, "gtt_updated": 0,
        "ver_failed": 0, "ver_regen": 0,
        "ver_failed_qids": [], "ver_regen_qids": [],
        "ver_failed_reasons": {},
        "updated_co_qids": [],
        "review_req_qids": [],
        "reverse_trans_qids": [],
        "subject_lang_qids": [],
        "sol_trans_qids": [],
        "sw_trans_hn_qids": [],
        "sw_trans_multi_qids": [],
        "full_trans_qids": [],
        "reasoning_gtt_qids": [],
        "lr_review_req_qids": [],
        "lr_direct_upload_qids": []
    }
    results_lock = threading.Lock()
    print(f"🔄 [Auto-Tagger] Processing {len(qids)} QIDs (Parallel Mode)...")

    def process_single_qid(qid, i):
        if stop_event and stop_event.is_set():
            return

        try:
            print(f"\n  ➡️  QID: {qid}")
            lms_q = lms_client.get_question_details(qid)
            if not lms_q:
                print(f"  ❌ QID {qid}: Not found in LMS. Skipping.")
                with results_lock:
                    results["fail_count"] += 1
                    results["errors"].append(f"{qid}: not found")
                return

            internal_q = format_lms_question_for_mapping(lms_q)
            if task_name:
                internal_q["task_name"] = task_name

            # --- SKIP IF ALREADY MARKED ---
            has_tags = bool(lms_q.get("globalConcepts"))
            has_sol = False
            langs_to_check = ["en"]
            subj_lang = lms_q.get("subjectLang")
            if subj_lang:
                subj_lang_clean = str(subj_lang).strip().lower()
                lang_map_reverse = {
                    "hindi": ["hn", "hi"],
                    "marathi": ["mr"],
                    "gujarati": ["gu"],
                    "tamil": ["ta"],
                    "telugu": ["te"],
                    "kannada": ["kn"],
                    "malayalam": ["ml"],
                    "bengali": ["bn"],
                    "punjabi": ["pa"],
                    "odia": ["or", "oria"],
                    "oria": ["or", "oria"],
                    "assamese": ["as"],
                    "urdu": ["ur"],
                    "sanskrit": ["sanskrit", "sa"]
                }
                for lang_name, keys in lang_map_reverse.items():
                    if lang_name in subj_lang_clean:
                        for k in keys:
                            if k not in langs_to_check:
                                langs_to_check.append(k)
            for lang_key in langs_to_check:
                if lang_key in lms_q and isinstance(lms_q[lang_key], dict):
                    for s_entry in lms_q[lang_key].get("sol", []):
                        sol_val = str(s_entry.get("value", "")).strip()
                        if s_entry.get("type") == "tb" and is_meaningful_solution(sol_val):
                            has_sol = True
                            break
                    if has_sol:
                        break

            # Only skip entirely if both are already present (for the requested actions) and subjectLang is up-to-date
            subject_lang_needs_update = False
            target_subject_lang = None
            if has_tags:
                existing_concepts = lms_q.get("globalConcepts", [])
                if existing_concepts and len(existing_concepts) == 1:
                    existing_subj = existing_concepts[0].get("s", {}).get("title", "")
                    target_subject_lang = get_subject_lang_from_gtt(existing_subj)
                    current_subject_lang = lms_q.get("subjectLang")
                    if target_subject_lang is not None and target_subject_lang != current_subject_lang:
                        subject_lang_needs_update = True
            
            if WRITE_TO_EXTERNAL_SHEET_ONLY:
                will_sol = do_solution
                will_tag = do_tagging and not has_tags
            else:
                will_sol = do_solution if replace_solution else (do_solution and not has_sol)
                will_tag = do_tagging and not has_tags

            # FORCE tagging/mapping first if we want to write a solution but the QID has no global tags
            if will_sol and not has_tags:
                print(f"  🎯 QID {qid} has no global tags. Forcing GTT mapping pass first before solution generation.")
                will_tag = True

            if not will_tag and not will_sol and not subject_lang_needs_update:
                reason = "GTT tags" if has_tags else "solution"
                if has_tags and has_sol: reason = "GTT tags and solution"
                print(f"  ⏭️  QID {qid}: {reason} already present. Skipping.")
                with results_lock:
                    results["success_count"] += 1
                    results["sol_skipped"] += 1
                    results["gtt_skipped"] += 1
                return

            # Ensure Comprehension Context for Mapping
            if not internal_q.get("comp_en") or len(internal_q["comp_en"].strip()) < 10:
                comp_ctx = fetch_comprehension_context(lms_q, lms_client)
                if comp_ctx:
                    internal_q["comp_en"] = comp_ctx
                    print(f"  📚 [Auto-Tagger] Comprehension context attached for {qid}")
            q = internal_q
            tags_ok = True # Default if not tagging
            gtt_to_push = None
            subj_lang_to_push = None
            if trivia_tags and not WRITE_TO_EXTERNAL_SHEET_ONLY:
                existing_trivias = lms_q.get("trivias", [])
                # Only push static tags here. Dynamic AI tags are pushed only on success below.
                static_tags = [t for t in trivia_tags if "dtp_and_gemini" not in t.lower()]
                tags_to_add = [t for t in static_tags if t not in existing_trivias]
                if tags_to_add:
                    print(f"  🏷️  Applying static TriviaTags to {qid}: {tags_to_add}")
                    add_payload = []
                    for t in tags_to_add:
                        try: lms_client.generate_trivia_tag(t)
                        except: pass
                        add_payload.append({"op": "add", "path": "trivias", "value": t})
                    if add_payload:
                        lms_client.patch_question(qid, add_payload)
            
            local_tokens_in = 0
            local_tokens_out = 0
            local_tag_in = 0
            local_tag_out = 0
            local_sol_in = 0
            local_sol_out = 0
            local_sol_text = 0
            local_sol_rsn = 0

            gtt_status = "skip" if not will_tag else "fail"
            sol_status = "skip" if not will_sol else "fail"

            concept_value = None
            if will_tag:
                # Classify with position-based sectional overrides if applicable
                active_allowed = allowed_subjects
                is_sect_map = False
                if section_rules:
                    for start, end, rule_subjects in section_rules:
                        if start <= i <= end:
                            is_sect_map = True
                            active_allowed = resolve_section_subjects(rule_subjects, list(repo_index.keys()))

                            if not active_allowed:
                                print(f"  ⚠️ [SECTION MAPPING] Question {i} (QID {qid}): No matching subject found in GTT Repository for section rule '{rule_subjects}'. Skipping GTT classification.")
                                mapped_list = [internal_q]
                                tag_stats = {"tokens_in": 0, "tokens_out": 0}
                                active_allowed = None
                                break
                            else:
                                clean_matched = [s.split('|')[0].strip() for s in active_allowed]
                                print(f"  🎯 [SECTION MAPPING] Question {i} (QID {qid}) matched section rule {rule_subjects} -> {clean_matched}")
                            break
                if active_allowed is not None:
                    mapped_list, tag_stats = batch_classify_questions([internal_q], repo_index, allowed_subjects=active_allowed, is_section_mapping=is_sect_map, api_key=api_key)
                else:
                    mapped_list, tag_stats = [internal_q], {"tokens_in": 0, "tokens_out": 0}
                local_tag_in += tag_stats.get("tokens_in", 0)
                local_tag_out += tag_stats.get("tokens_out", 0)
                local_tokens_in += tag_stats.get("tokens_in", 0)
                local_tokens_out += tag_stats.get("tokens_out", 0)
                
                q = mapped_list[0]
                objs = q.get("tag_objects", {})

                concept_value = {k: objs.get(k) for k in ["s", "c", "t", "st", "st1", "st2"]}
                concept_value = {k: v for k, v in concept_value.items() if v is not None}
                

                
                # Check if the new concept_value is different from any existing one
                existing_concepts = lms_q.get("globalConcepts", [])
                print(f"     [DEBUG] Identified Concept: {concept_value}")
                print(f"     [DEBUG] Existing Concepts: {existing_concepts}")
                
                is_redundant = False
                if concept_value and existing_concepts and len(existing_concepts) == 1:
                    if concept_value == existing_concepts[0]:
                        is_redundant = True
                
                gtt_subject_name = concept_value.get("s", {}).get("title", "")
                target_subject_lang = get_subject_lang_from_gtt(gtt_subject_name)
                current_subject_lang = lms_q.get("subjectLang")
                
                subject_lang_needs_update = (target_subject_lang is not None) and (target_subject_lang != current_subject_lang)

                tags_ok = True
                gtt_status = "fail"
                if not concept_value:
                    print(f"  ⚠️ No GTT tags identified for {qid}. Skipping tag update.")
                    gtt_status = "skip"
                else:
                    if not is_redundant:
                        gtt_to_push = [concept_value]
                    if subject_lang_needs_update:
                        subj_lang_to_push = target_subject_lang
            else:
                # If GTT is already present, we just use the existing tags for solution prompt lookup
                concepts = lms_q.get("globalConcepts", [])
                if concepts:
                    q["tag_objects"] = {k: concepts[0].get(k) for k in ["s", "c", "t", "st", "st1", "st2"] if concepts[0].get(k)}
                
                if subject_lang_needs_update and target_subject_lang:
                    subj_lang_to_push = target_subject_lang

            # 9. Generate Solution
            gtt_subj_name = concept_value.get("s", {}).get("title", "") if (will_tag and concept_value) else None
            if not gtt_subj_name:
                concepts = lms_q.get("globalConcepts", [])
                if concepts:
                    gtt_subj_name = concepts[0].get("s", {}).get("title", "")
            is_reverse_trans = check_reverse_translation_needed(lms_q, target_subject_lang, gtt_subject_name=gtt_subj_name, target_name=target_name)
            if is_reverse_trans:
                print(f"  ⚠️ QID {qid} requires reverse translation (no subjectLang and >=70% non-English content). Skipping solution generation.")
                with results_lock:
                    if qid not in results["reverse_trans_qids"]:
                        results["reverse_trans_qids"].append(qid)
            else:
                with results_lock:
                    if qid in results["reverse_trans_qids"]:
                        results["reverse_trans_qids"].remove(qid)

            has_global_tags = has_tags or (will_tag and bool(concept_value))
            should_gen_sol = will_sol and has_global_tags and not is_reverse_trans
            
            sol_text = None
            new_co_to_push = None
            v_failed = False
            v_regen = False
            verif_details = None
            has_sol_error = False

            
            if should_gen_sol:
                print(f"  🧠 Generating solution for {qid}...")
                _comp_ctx = None
                try:
                    _en  = lms_q.get("en") or {}
                    _hn  = lms_q.get("hn") or {}
                    _q_text = str(_en.get("value") or _hn.get("value") or "").lower()
                    _subj_str = str(lms_q.get("subjectLang") or q.get("subject") or "").lower()

                    _is_rc = (
                        any(kw in _subj_str or kw in _q_text for kw in ["reading comprehension", "rc passage", "comprehension passage", "गद्यांश", "पद्यांश", "अपठित"]) or
                        (any(s in _subj_str for s in ["english", "hindi", "हिन्दी", "sanskrit", "संस्कृत", "verbal"]) and "comprehension" in _subj_str)
                    ) and not ("cloze" in _subj_str or "cloze" in _q_text or "(" in _q_text)

                    if not _is_rc:
                        _comp_id = (
                            lms_q.get("compId") or
                            _en.get("compId") or
                            _hn.get("compId") or
                            (q.get("raw_lms_q") or {}).get("compId") or
                            (((q.get("raw_lms_q") or {}).get("en")) or {}).get("compId")
                        )
                        if _comp_id:
                            _siblings = lms_client.get_comp_questions(str(_comp_id))
                            if _siblings and len(_siblings) > 1:
                                _comp_ctx = _siblings
                        if not _comp_ctx:
                            _linked = lms_q.get("linkedQIDs") or []
                            if _linked and len(_linked) > 1:
                                _siblings = lms_client.get_questions_by_ids(_linked)
                                if _siblings:
                                    _comp_ctx = _siblings
                except Exception as _ce:
                    print(f"  ⚠️ Could not fetch sibling context: {_ce}")
                
                orig_lms_co = None
                try:
                    co_val = lms_q.get("co") or (lms_q.get("en") or {}).get("co") or (lms_q.get("en") or {}).get("correct_answer") or (lms_q.get("q") or {}).get("correct_answer")
                    if co_val:
                        orig_lms_co = int(co_val)
                except:
                    pass

                res_tuple = generate_solution_for_question(q, solution_prompts, api_key=api_key, comp_set_context=_comp_ctx)
                sol_text, si, so, stxt, srsn, detected_co, current_co_idx, v_failed, v_regen, v_fail_reason, *extra = res_tuple
                verif_details = extra[0] if extra else None

                local_sol_in += si
                local_sol_out += so
                local_sol_text += stxt
                local_sol_rsn += srsn
                local_tokens_in += si
                local_tokens_out += so

                det_co_f = None
                curr_co_f = None

                if v_failed or not detected_co or sol_text is None:
                    fail_msg = f"reason: {v_fail_reason}" if v_fail_reason else "confidence/correctness below threshold or answer not in options"

                    # ── PYP NEAREST-ANSWER FALLBACK ─────────────────────────────────────
                    # Triggers when the verifier disagrees with the LMS answer but the
                    # question is likely PYP-style where the marked option is the "nearest
                    # correct" answer rather than exact.
                    # Covers two failure patterns:
                    #   1. 'correctness' — correctness verifier explicitly says wrong
                    #   2. 'confidence'  — confidence verifier gives low score (<80) for
                    #      semantic reasons (both phase-1 AND retry failed = persistent)
                    #      This is the typical PYP nearest-answer signature.
                    # In both cases: accept phase-1 solution (follows LMS CO), do NOT
                    # update CO, flag QID as review_required.
                    # 'invalid_option' is kept on the strict discard path (no valid sol).
                    _phase1_sol = verif_details.get("solution_phase_1") if verif_details else None
                    _retry_also_failed = (
                        verif_details is not None
                        and verif_details.get("verification_log_2") not in (None, "", "PASS")
                    ) if v_fail_reason == "confidence" else True  # correctness always qualifies
                    _is_review_req = (
                        v_fail_reason in ("correctness", "confidence")
                        and _phase1_sol  # phase-1 solution exists (written for LMS CO)
                        and _retry_also_failed  # for confidence: only when retry also failed
                    )

                    if _is_review_req:
                        from generation.solution_generator import strip_lms_metadata_disclaimers
                        import re as _re
                        _accepted_sol = _phase1_sol
                        _accepted_sol = _re.sub(r'<style[^>]*>.*?</style>', '', _accepted_sol, flags=_re.IGNORECASE | _re.DOTALL).strip()
                        _accepted_sol = _re.sub(r'<co_index>.*?</co_index>', '', _accepted_sol, flags=_re.IGNORECASE | _re.DOTALL).strip()
                        _accepted_sol = strip_lms_metadata_disclaimers(_accepted_sol)
                        sol_text = _accepted_sol
                        new_co_to_push = None  # Never update CO for review-required QIDs
                        has_sol_error = False

                        print(f"  ⚠️ [REVIEW_REQUIRED] QID: {qid} | Verifier disagreed (correctness), but PYP nearest-answer fallback applied. Uploading marked-CO solution & flagging for review.")
                        with results_lock:
                            results["review_req_qids"].append(qid)

                        # Log to 'logs' sheet with review_req category
                        if verif_details:
                            log_row = [
                                verif_details.get("qid", qid),
                                verif_details.get("task_name") or task_name or "",
                                verif_details.get("subject", ""),
                                verif_details.get("lms_co", ""),
                                verif_details.get("solution_phase_1", ""),
                                verif_details.get("verification_log_1", ""),
                                verif_details.get("retry_solution", ""),
                                verif_details.get("verification_log_2", ""),
                                verif_details.get("detected_co_phase_1", ""),
                                verif_details.get("detected_co_retry", ""),
                                "review_req",
                                verif_details.get("co_updated", ""),
                                verif_details.get("timestamp", "")
                            ]
                            logs_batch_writer.add_row(log_row)
                    else:
                        # Standard discard path (invalid_option / confidence / no phase1 sol)
                        if gtt_to_push is not None:
                            print(f"  ⚠️ [VERIFICATION_FAILED_DISCARDED] QID: {qid} ({fail_msg}). Discarding solution & CO, but updating mapped GTT.")
                        else:
                            print(f"  ❌ [VERIFICATION_FAILED_DISCARDED] QID: {qid} ({fail_msg}). Discarding solution & SKIPPING question update (no GTT mapped).")
                        sol_text = None
                        new_co_to_push = None
                        has_sol_error = True

                        # Log failure in batch writer for 'logs' sheet
                        if verif_details:
                            log_row = [
                                verif_details.get("qid", qid),
                                verif_details.get("task_name") or task_name or "",
                                verif_details.get("subject", ""),
                                verif_details.get("lms_co", ""),
                                verif_details.get("solution_phase_1", ""),
                                verif_details.get("verification_log_1", ""),
                                verif_details.get("retry_solution", ""),
                                verif_details.get("verification_log_2", ""),
                                verif_details.get("detected_co_phase_1", ""),
                                verif_details.get("detected_co_retry", ""),
                                verif_details.get("fail_reason_category", ""),
                                verif_details.get("co_updated", ""),
                                verif_details.get("timestamp", "")
                            ]
                            logs_batch_writer.add_row(log_row)

                if sol_text:
                    gemini_co = detected_co if not v_failed else det_co_f
                    current_lms_co = orig_lms_co if not v_failed else curr_co_f

                    # Log CO corrections to the logs sheet for tracking
                    if verif_details and verif_details.get("co_updated") == "YES":
                        co_log_row = [
                            verif_details.get("qid", qid),
                            verif_details.get("task_name") or task_name or "",
                            verif_details.get("subject", ""),
                            verif_details.get("lms_co", ""),
                            verif_details.get("solution_phase_1", ""),
                            verif_details.get("verification_log_1", ""),
                            verif_details.get("retry_solution", ""),
                            verif_details.get("verification_log_2", ""),
                            verif_details.get("detected_co_phase_1", ""),
                            verif_details.get("detected_co_retry", ""),
                            "co_corrected",
                            "YES",
                            verif_details.get("timestamp", "")
                        ]
                        logs_batch_writer.add_row(co_log_row)
                        print(f"  📊 [CO CORRECTION LOG] QID: {qid} | LMS CO={verif_details.get('lms_co')} -> Corrected to Option {detected_co}")

                    if gemini_co and current_lms_co and gemini_co != current_lms_co:
                            enable_co_update = os.getenv("ENABLE_CO_UPDATE", "true").lower() == "true"
                            if enable_co_update:
                                new_co_to_push = gemini_co
                                print(f"  [CO UPDATE] QID: {qid} | LMS={current_lms_co} -> Gemini={gemini_co} (Mismatch! Updating...)")
                            else:
                                new_co_to_push = None
                                print(f"  [CO MISMATCH NOTED] QID: {qid} | LMS={current_lms_co} vs Gemini={gemini_co} (CO auto-update disabled; preserving LMS CO).")
                else:
                    has_sol_error = True

            # 10. Push All Updates At Once
            if gtt_to_push is not None or subj_lang_to_push is not None or sol_text is not None:
                if WRITE_TO_EXTERNAL_SHEET_ONLY:
                    print(f"  📡 Writing solution for {qid} to external Google Sheet (batch mode)...")
                    if sol_text and sheet1_batch_writer:
                        sheet1_batch_writer.add_row([qid, sol_text])
                    res = {"success": True, "status": "success"}
                else:
                    print(f"  📡 Pushing updates all at once for {qid}...")
                    res = lms_client.update_question_all(
                        qid,
                        global_concepts=gtt_to_push,
                        subject_lang=subj_lang_to_push,
                        html_sol=sol_text,
                        new_co=new_co_to_push,
                        api_key=api_key
                    )
                
                success = res.get("success") or res.get("status") in (200, "success")
                if success:
                    print(f"  ✅ Question {qid} updated successfully.")
                    if new_co_to_push is not None and not WRITE_TO_EXTERNAL_SHEET_ONLY and res.get("co_updated", True):
                        with results_lock:
                            results["updated_co_qids"].append(qid)
                    if gtt_to_push is not None or subj_lang_to_push is not None:
                        gtt_status = "updated"
                    
                    # Track verification failed / regenerated
                    with results_lock:
                        if v_failed:
                            results["ver_failed"] += 1
                            results["ver_failed_qids"].append(qid)
                            if v_fail_reason:
                                results["ver_failed_reasons"][qid] = v_fail_reason
                        if v_regen:
                            results["ver_regen"] += 1
                            results["ver_regen_qids"].append(qid)

                    if sol_text is not None:
                        sol_status = "updated"
                        
                        # Translate token stats if returned
                        if isinstance(res, dict):
                            local_sol_in += res.get("tokens_in", 0)
                            local_sol_out += res.get("tokens_out", 0)
                            local_tokens_in += res.get("tokens_in", 0)
                            local_tokens_out += res.get("tokens_out", 0)
                            
                        # Apply Solution Trivia tag only on success
                        if not WRITE_TO_EXTERNAL_SHEET_ONLY:
                            sol_ai_tag = next((t for t in (trivia_tags or []) if "solution_by_dtp_and_gemini" in t.lower()), None)
                            if sol_ai_tag and sol_ai_tag not in lms_q.get("trivias", []):
                                try:
                                    lms_client.generate_trivia_tag(sol_ai_tag)
                                    lms_client.patch_question(qid, [{"op": "add", "path": "trivias", "value": sol_ai_tag}])
                                except: pass
                    
                    # Apply GTT Trivia tag only on success
                    if gtt_to_push is not None and not WRITE_TO_EXTERNAL_SHEET_ONLY:
                        gtt_ai_tag = next((t for t in (trivia_tags or []) if "gtt_by_dtp_and_gemini" in t.lower()), None)
                        if gtt_ai_tag and gtt_ai_tag not in lms_q.get("trivias", []):
                            try:
                                lms_client.generate_trivia_tag(gtt_ai_tag)
                                lms_client.patch_question(qid, [{"op": "add", "path": "trivias", "value": gtt_ai_tag}])
                            except: pass
                            
                    with results_lock:
                        if has_sol_error:
                            results["fail_count"] += 1
                            results["errors"].append(f"{qid}: Solution failed verification check")
                        else:
                            results["success_count"] += 1
                else:
                    msg = res.get('message', 'unknown error')
                    print(f"  ❌ Update failed for {qid} — {msg}")
                    if gtt_to_push is not None or subj_lang_to_push is not None:
                        gtt_status = "fail"
                    if sol_text is not None:
                        sol_status = "fail"
                    with results_lock:
                        results["fail_count"] += 1
                        results["errors"].append(f"{qid}: {msg}")
            else:
                if will_tag and gtt_status != "fail":
                    gtt_status = "skip"
                if will_sol and sol_status != "fail":
                    sol_status = "skip"
                
                with results_lock:
                    if has_sol_error:
                        results["fail_count"] += 1
                        results["errors"].append(f"{qid}: Solution failed verification check")
                        # Also track verification failed count/QID
                        results["ver_failed"] += 1
                        results["ver_failed_qids"].append(qid)
                        if v_fail_reason:
                            results["ver_failed_reasons"][qid] = v_fail_reason
                    else:
                        results["success_count"] += 1

            # Update global counters
            with results_lock:
                if sol_status == "updated": results["sol_updated"] += 1
                elif sol_status == "skip": results["sol_skipped"] += 1
                elif sol_status == "fail": results["fail_count"] += 1

                if gtt_status == "updated": results["gtt_updated"] += 1
                elif gtt_status == "skip": results["gtt_skipped"] += 1
                elif gtt_status == "fail" and sol_status != "fail": 
                    results["fail_count"] += 1
                
                results["tokens_in"] += local_tokens_in
                results["tokens_out"] += local_tokens_out
                results["tag_tokens_in"] += local_tag_in
                results["tag_tokens_out"] += local_tag_out
                results["sol_tokens_in"] += local_sol_in
                results["sol_tokens_out"] += local_sol_out
                results["sol_tokens_text"] += local_sol_text
                results["sol_tokens_rsn"] += local_sol_rsn

                # 1. Reasoning GTT filter: specifically check for subjects including "logical reasoning" or "verbal reasoning"
                gtt_s = ""
                if concept_value and isinstance(concept_value, dict) and concept_value.get("s"):
                    gtt_s = concept_value.get("s", {}).get("title", "")
                elif lms_q.get("globalConcepts") and isinstance(lms_q["globalConcepts"], list) and len(lms_q["globalConcepts"]) > 0:
                    gtt_s = lms_q["globalConcepts"][0].get("s", {}).get("title", "")
                elif internal_q.get("subject"):
                    gtt_s = internal_q.get("subject", "")
                
                s_lower = str(gtt_s or "").strip().lower()
                is_current_affairs = "current affairs" in s_lower
                is_lr_subject = any(kw in s_lower for kw in ["logical reasoning", "verbal reasoning", "reasoning", "mental ability"]) and "digital" not in s_lower
                if is_lr_subject:

                    
                    is_direct = False
                    if verif_details and "is_direct_lr_prompt" in verif_details:
                        is_direct = bool(verif_details.get("is_direct_lr_prompt"))
                    else:
                        path_c = ""
                        if concept_value and isinstance(concept_value, dict) and concept_value.get("c"):
                            path_c = str(concept_value.get("c", {}).get("title", "")).strip().lower()
                        elif lms_q.get("globalConcepts") and isinstance(lms_q["globalConcepts"], list) and len(lms_q["globalConcepts"]) > 0:
                            path_c = str(lms_q["globalConcepts"][0].get("c", {}).get("title", "")).strip().lower()
                        elif internal_q.get("chapter"):
                            path_c = str(internal_q.get("chapter", "")).strip().lower()

                        has_specific_chapter = False
                        if solution_prompts and path_c:
                            for r_alias in ["logical reasoning", "reasoning", "verbal reasoning", "non-verbal reasoning", s_lower]:
                                if (r_alias, path_c, "", "", "", "") in solution_prompts:
                                    has_specific_chapter = True
                                    break
                        if not has_specific_chapter:
                            is_direct = True

                    if is_direct:
                        if qid not in results["lr_review_req_qids"]:
                            results["lr_review_req_qids"].append(qid)
                        if qid in results["lr_direct_upload_qids"]:
                            results["lr_direct_upload_qids"].remove(qid)
                    else:
                        if qid not in results["lr_direct_upload_qids"]:
                            results["lr_direct_upload_qids"].append(qid)
                        if qid in results["lr_review_req_qids"]:
                            results["lr_review_req_qids"].remove(qid)
                    if qid not in results["reasoning_gtt_qids"]:
                        results["reasoning_gtt_qids"].append(qid)

                # 2. SubjectLang marked filter
                final_subj_lang = subj_lang_to_push or lms_q.get("subjectLang")
                is_subj_lang_marked = bool(final_subj_lang and str(final_subj_lang).strip().lower() not in ("", "none", "null", "undefined"))
                if is_subj_lang_marked:
                    if qid not in results["subject_lang_qids"]:
                        results["subject_lang_qids"].append(qid)

                # 3. Translation filters: when subjectLang is NOT marked, solution is updated, and NOT a reverse translation QID
                if not is_subj_lang_marked and sol_status == "updated":
                    if qid not in results.get("reverse_trans_qids", []):
                        has_hn = False
                        has_multi = False
                        for l_key, l_val in lms_q.items():
                            if l_key == "en" or not isinstance(l_val, dict):
                                continue
                            q_val = l_val.get("value") or l_val.get("question") or ""
                            clean_q = re.sub(r'<[^>]+>', ' ', html.unescape(str(q_val))).strip()
                            l_opts = l_val.get("options") or []
                            has_opts = any(bool(re.sub(r'<[^>]+>', ' ', html.unescape(str(opt.get("value") if isinstance(opt, dict) else opt))).strip()) for opt in l_opts)
                            
                            if clean_q or has_opts:
                                if l_key == "hn":
                                    has_hn = True
                                else:
                                    has_multi = True

                        if has_hn or has_multi:
                            if qid not in results["sol_trans_qids"]:
                                results["sol_trans_qids"].append(qid)
                            if has_hn and qid not in results["sw_trans_hn_qids"]:
                                results["sw_trans_hn_qids"].append(qid)
                            if has_multi and qid not in results["sw_trans_multi_qids"]:
                                results["sw_trans_multi_qids"].append(qid)
                        else:
                            if qid not in results["full_trans_qids"]:
                                results["full_trans_qids"].append(qid)

            # Apply 'PYP_Old_CA' trivia tag ONLY when Old CA is ticked on the row AND question is mapped to Current Affairs
            if old_ca and is_current_affairs and not WRITE_TO_EXTERNAL_SHEET_ONLY:
                existing_trivias = lms_q.get("trivias") or []
                if "PYP_Old_CA" not in existing_trivias:
                    try:
                        lms_client.generate_trivia_tag("PYP_Old_CA")
                        patch_res = lms_client.patch_question(qid, [{"op": "add", "path": "trivias", "value": "PYP_Old_CA"}])
                        if isinstance(patch_res, dict) and patch_res.get("success") is False:
                            print(f"  ⚠️ [Old CA] Failed to add 'PYP_Old_CA' to {qid}: {patch_res.get('message')}")
                        else:
                            print(f"  🏷️  [Old CA] Added trivia 'PYP_Old_CA' to {qid} (Subject: {gtt_s})")
                    except Exception as oca_err:
                        print(f"  ⚠️ [Old CA] Exception adding 'PYP_Old_CA' to {qid}: {oca_err}")

        except Exception as exc:
            print(f"  ❌ QID {qid}: Unexpected error — {exc}")
            with results_lock:
                results["fail_count"] += 1
                results["errors"].append(f"{qid}: {exc}")

    # Process batch in parallel
    max_workers = min(7, len(qids))
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            list(executor.map(lambda x: process_single_qid(x[1], x[0]), enumerate(qids, 1)))
    except RuntimeError as e:
        if "interpreter shutdown" in str(e):
            print(f"  ℹ️ [Auto-Tagger] Stopping tagging due to interpreter shutdown.")
        else:
            raise e
    finally:
        # Always flush any remaining buffered log rows to Google Sheets even if a worker raises
        print(f"  📊 [Auto-Tagger] Flushing batch sheet writers...")
        try:
            logs_batch_writer.flush()
            if sheet1_batch_writer:
                sheet1_batch_writer.flush()
        except Exception as fe:
            print(f"  ⚠️ Error flushing batch sheet writers: {fe}")

    print(f"\n✅ [Auto-Tagger] Done. Success: {results['success_count']} | Failed: {results['fail_count']} | Ver Failed: {results.get('ver_failed', 0)} | Ver Regen: {results.get('ver_regen', 0)} | Tokens In: {results['tokens_in']} | Tokens Out: {results['tokens_out']}")
    if results.get("updated_co_qids"):
        print(f"\n=======================================================")
        print(f"🎯 [CO UPDATED QIDs] ({len(results['updated_co_qids'])} QIDs updated in LMS):")
        print(f"   {', '.join(results['updated_co_qids'])}")
        print(f"=======================================================\n")
    if results.get("subject_lang_qids"):
        print(f"🌐 [SUBJECTLANG QIDs] ({len(results['subject_lang_qids'])} QIDs): {', '.join(results['subject_lang_qids'])}")
    if results.get("sol_trans_qids"):
        print(f"🌐 [SOLUTION TRANSLATION QIDs] ({len(results['sol_trans_qids'])} QIDs): {', '.join(results['sol_trans_qids'])}")
    if results.get("sw_trans_hn_qids"):
        print(f"🌐 [SW TRANSLATION HN QIDs] ({len(results['sw_trans_hn_qids'])} QIDs): {', '.join(results['sw_trans_hn_qids'])}")
    if results.get("sw_trans_multi_qids"):
        print(f"🌐 [SW TRANSLATION MULTILINGUAL QIDs] ({len(results['sw_trans_multi_qids'])} QIDs): {', '.join(results['sw_trans_multi_qids'])}")
    if results.get("full_trans_qids"):
        print(f"🌐 [FULL TRANSLATION QIDs] ({len(results['full_trans_qids'])} QIDs): {', '.join(results['full_trans_qids'])}")
    if results.get("lr_review_req_qids"):
        print(f"🔍 [LR REVIEW REQ QIDs] ({len(results['lr_review_req_qids'])} QIDs): {', '.join(results['lr_review_req_qids'])}")
    if results.get("lr_direct_upload_qids"):
        print(f"🚀 [LR DIRECT UPLOAD QIDs] ({len(results['lr_direct_upload_qids'])} QIDs): {', '.join(results['lr_direct_upload_qids'])}")
    if results.get("reasoning_gtt_qids"):
        print(f"🧠 [REASONING GTT QIDs] ({len(results['reasoning_gtt_qids'])} QIDs): {', '.join(results['reasoning_gtt_qids'])}")
    return results


if __name__ == "__main__":
    main()
