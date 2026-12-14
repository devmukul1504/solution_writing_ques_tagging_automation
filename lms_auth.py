import requests
import re
import json
import os
import datetime
import getpass
import time
import threading
from typing import Dict, List, Any
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

BASE_URL = "https://lms-api.testbook.com/api/v2"
TOKEN_CACHE_FILE = "lms_auth.json"

# Global locks for LMS API rate limiting and pacing (allowing 2 concurrent requests)
LMS_API_LOCK = threading.Semaphore(2)
LMS_SLEEP_LOCK = threading.Lock()

def clean_lms_solution_html(html_sol: str) -> str:
    """Strips internal prompt section placeholders, <co_index> tags, and LMS meta notes before pushing solution HTML."""
    if not html_sol:
        return html_sol
    html_sol = re.sub(r'【[^】]*】', '', html_sol)
    html_sol = re.sub(r'\[(?:\d+\.\s*)?(?:FINAL ANSWER|KEY POINTS|ADDITIONAL INFORMATION|OTHER OPTIONS|QUESTION TYPE DETECTION|GLOBAL RULES|EXACT HEADERS|DYNAMIC RULES|FINAL CHECK|OTHER OPTION)[^\]]*\]', '', html_sol, flags=re.IGNORECASE)
    html_sol = re.sub(r'(?:<co_index>|&lt;co_index&gt;|\[co_index\])\s*[^\s<]*\s*(?:</co_index>|&lt;/co_index&gt;|\[/co_index\])', '', html_sol, flags=re.IGNORECASE | re.DOTALL)
    html_sol = re.sub(r'<co_index>.*?</co_index>', '', html_sol, flags=re.IGNORECASE | re.DOTALL)
    for _ in range(3):
        html_sol = re.sub(r'<(p|div|span|code|pre|strong|b|em|i|u)[^>]*>\s*</\1>', '', html_sol, flags=re.IGNORECASE)
    html_sol = re.sub(r'\n{3,}', '\n\n', html_sol)
    return html_sol.strip()

class LMSClient:
    def __init__(self, auth_file=TOKEN_CACHE_FILE):
        self.auth_file = auth_file
        self.base_url = BASE_URL
        self.token = self._load_token()
        self.lock = threading.Semaphore(3) # Ensure thread safety for API calls (allowing 2 concurrent mutations)
        self.login_lock = threading.Lock()

    def _load_token(self):
        if os.path.exists(self.auth_file):
            try:
                with open(self.auth_file, 'r') as f:
                    data = json.load(f)
                    
                    # 1. Dynamic format with 1-day expiry cache
                    if 'token' in data and 'date' in data:
                        token_date_str = data.get('date')
                        if token_date_str:
                            try:
                                token_date = datetime.datetime.strptime(token_date_str, "%Y-%m-%d")
                                days_diff = (datetime.datetime.now() - token_date).days
                                if 0 <= days_diff < 1:
                                    token = data.get('token')
                                    if token:
                                        print(f"[OK] Using cached LMS token from {self.auth_file} (valid for 1 day)")
                                        return token
                            except Exception:
                                pass
                                
                    # 2. Legacy/Static fixed format
                    elif 'LMS_AUTH_TOKEN' in data:
                        token = data.get('LMS_AUTH_TOKEN')
                        if token:
                            print(f"[OK] Using legacy/static LMS token from {self.auth_file}")
                            return token
            except Exception as e:
                print(f"[Warn] Error reading auth file {self.auth_file}: {e}")
        
        # Finally, check environment if file fails
        env_token = os.getenv("LMS_AUTH_TOKEN")
        if env_token:
            print("[OK] Using LMS_AUTH_TOKEN from environment")
            return env_token
            
        return None

    def _save_token(self, token):
        try:
            with open(self.auth_file, 'w') as f:
                json.dump({
                    'token': token,
                    'date': datetime.datetime.now().strftime("%Y-%m-%d"),
                    'LMS_AUTH_TOKEN': token # Write both for backward compatibility
                }, f, indent=4)
        except Exception as e:
            print(f"[Err] Could not save token: {e}")

    def login(self, email=None, password=None, otp=None):
        """Perform console-based login. Matches user-provided working code exactly."""
        # Note: We only return early if we ALREADY HAVE a token and haven't intentionally cleared it
        if self.token:
            return self.token

        with self.login_lock:
            if self.token:
                return self.token

            login_url = f"{BASE_URL.replace('https', 'http')}/admin/login"
            
            while True:
                # Fetch credentials if not provided as arguments
                if not email:
                    email = os.getenv("LMS_EMAIL", "").strip()
                    if not email:
                        email = input("Enter LMS email: ").strip()
                if not password:
                    password = os.getenv("LMS_PASSWORD", "").strip()
                    if not password:
                        password = getpass.getpass("Enter LMS password: ")
                if not otp:
                    otp = os.getenv("LMS_OTP", "").strip()
                    if not otp:
                        otp = input("Enter OTP (leave blank if not needed): ").strip()

                payload = {"email": email, "password": password, "otp": otp}
                headers = {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                }

                try:
                    print(f"  Attempting login for {email}...")
                    response = requests.post(login_url, data=payload, headers=headers, timeout=30)
                    
                    if response.status_code >= 400:
                        print(f"  HTTP {response.status_code} detected. Retrying with HTTPS...")
                        login_url_https = login_url.replace("http://", "https://")
                        response = requests.post(login_url_https, json=payload, headers=headers, timeout=30)

                    if response.status_code < 400:
                        data = response.json()
                        if data.get('data') and data['data'].get('token'):
                            self.token = data['data']['token']
                            self._save_token(self.token)
                            print("[DONE] LMS Login Successful. Token saved.")
                            return self.token
                    
                    # If we reach here, login failed
                    print(f"[FAIL] Login Failed (Status {response.status_code})")
                    if response.text: print(f"  Response: {response.text}")
                    
                    print("\n🔄 Credentials might be invalid or expired.")
                    choice = input("Would you like to enter credentials manually? (y/n): ").strip().lower()
                    if choice == 'y':
                        email = password = otp = None # Force re-prompting
                        continue
                    else:
                        return None

                except Exception as e:
                    print(f"[ERR] LMS Login Error: {e}")
                    return None

    def _api_request(self, method, url, **kwargs):
        """Internal helper to handle requests with automatic 401 re-login and retry."""
        if not self.token:
            self.login()
            
        headers = kwargs.get('headers', {}).copy()
        if self.token:
            headers['Authorization'] = f"Bearer {self.token}"
        kwargs['headers'] = headers
        
        # Only lock and throttle for data-modifying mutations
        # Fetching (GET or POST to /get) can run in parallel
        is_mutation = method.upper() in ["PUT", "PATCH", "DELETE"] or (method.upper() == "POST" and "/get" not in url.lower())

        def perform_request():
            max_retries = 3
            last_resp = None
            relogin_attempted = False
            for attempt in range(max_retries):
                try:
                    # Capture the token we are about to use for this attempt
                    current_request_token = self.token
                    if current_request_token:
                        headers['Authorization'] = f"Bearer {current_request_token}"
                    else:
                        headers.pop('Authorization', None)
                    kwargs['headers'] = headers

                    resp = requests.request(method, url, **kwargs)
                    last_resp = resp
                    
                    # Handle 401 Unauthorized or 403 Forbidden (Expired/Invalid Token)
                    # Note: We do not treat 403 on updatequestion as a token issue since it represents a timestamp conflict handled by the caller
                    if resp.status_code == 401 or (resp.status_code == 403 and "/updatequestion" not in url.lower()):
                        # Check if another thread has already refreshed the token
                        if self.token != current_request_token:
                            print(f"[Warn] Token was updated by another thread for {url}. Retrying with new token...")
                            continue

                        if relogin_attempted:
                            print(f"[ERR] Token still invalid/expired after re-login for {url}. Aborting re-login to prevent loop.")
                            return resp

                        print(f"[Warn] Token expired/invalid ({resp.status_code}) for {url}. Attempting re-login...")
                        with self.login_lock:
                            if self.token == current_request_token:
                                self.token = None
                        
                        relogin_attempted = True
                        if self.login():
                            # Continue to next retry attempt with new token
                            continue 
                    
                    # Retry on server errors or rate limits
                    if resp.status_code in [429, 500, 502, 503, 504] and attempt < max_retries - 1:
                        print(f"[Warn] LMS {resp.status_code} on {url}. Retrying ({attempt+1}/{max_retries})...")
                        time.sleep(2)
                        continue

                    return resp
                except (requests.exceptions.RequestException, Exception) as e:
                    if attempt < max_retries - 1:
                        print(f"[Warn] LMS Request Error: {e}. Retrying ({attempt+1}/{max_retries})...")
                        time.sleep(2)
                        continue
                    raise e
            
            # If the loop finished without returning, return the last response (so caller can call raise_for_status())
            if last_resp is not None:
                return last_resp
            raise requests.exceptions.RequestException(f"LMS request to {url} failed after all retries.")

        with LMS_API_LOCK:
            resp = perform_request()
            with LMS_SLEEP_LOCK:
                time.sleep(0.1)  # Enforce 0.05s pacing sleep between all requests to prevent rate limit hits
            return resp

    def upload_question(self, payload):
        """Uploads a single question payload to the LMS."""
        url = f"{self.base_url}/questions?language=All"
        try:
            if isinstance(payload, dict):
                subj_val = payload.get("subjectLang")
                if subj_val is None or str(subj_val).strip().lower() in ("", "none", "null", "undefined"):
                    payload.pop("subjectLang", None)
            resp = self._api_request("POST", url, json=payload, timeout=60)
            
            # Handle empty successful responses
            if resp.status_code in [200, 201] and not resp.text.strip():
                return {"success": True, "message": "Empty successful response", "data": {}}
                
            res = resp.json()
            return res
        except Exception as e:
            return {"success": False, "message": str(e)}

    def get_question_details(self, qid, lang='en'):
        """Fetches question details from LMS and maps to internal format."""
        if qid:
            qid = str(qid).strip().replace("'", "").replace('"', "")
        url = f"{self.base_url}/questions/get?language=All&limit=1&skip=0"
        payload = {"role": "admin", "ids": [qid]}
        try:
            response = self._api_request("POST", url, json=payload)
            response.raise_for_status()
            data = response.json()
            if not data.get('data') or not data['data'].get('questions'):
                return None
            return data['data']['questions'][0]
        except Exception as e:
            print(f"[ERR] Error fetching QID {qid}: {e}")
            return None

    def add_to_comprehension(self, qid: str, parent_qid: str):
        """Links a question to a parent comprehension question."""
        if qid:
            qid = str(qid).strip().replace("'", "").replace('"', "")
        if parent_qid:
            parent_qid = str(parent_qid).strip().replace("'", "").replace('"', "")
        url = f"{self.base_url}/questions/addtocomp?language=All&newqid={qid}&compqid={parent_qid}"
        try:
            response = self._api_request("POST", url, timeout=30)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"[ERR] Error linking QID {qid} to parent {parent_qid}: {e}")
            return {"success": False, "message": str(e)}

    def get_comp_questions(self, comp_id: str) -> list:
        """Fetches all questions in a comprehension set by compId. Returns list of question dicts."""
        url = f"{self.base_url}/questions"
        params = {"role": "admin", "compId": comp_id, "limit": 50}
        try:
            response = self._api_request("GET", url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            questions = (data.get("data") or {}).get("questions") or data.get("questions") or []
            return questions
        except Exception as e:
            print(f"[ERR] Error fetching comp questions for compId={comp_id}: {e}")
            return []

    def get_questions_by_ids(self, qids: List[str]) -> List[Dict[str, Any]]:
        """Fetches multiple questions at once from the LMS."""
        if not qids: return []
        qids = [str(q).strip().replace("'", "").replace('"', "") for q in qids if q]
        if not qids: return []
        url = f"{self.base_url}/questions/get?language=All&limit={len(qids)}&skip=0"
        payload = {"role": "admin", "ids": qids}
        try:
            response = self._api_request("POST", url, json=payload, timeout=30)
            response.raise_for_status()
            data = response.json()
            return (data.get('data') or {}).get('questions') or []
        except Exception as e:
            print(f"[ERR] Error fetching multiple QIDs: {e}")
            return []

    def update_question_tags(self, qid: str, tags_dict: Dict[str, Any]):
        """Updates the oldTags field of a question in the LMS."""
        if qid:
            qid = str(qid).strip().replace("'", "").replace('"', "")
        url = f"{self.base_url}/questions/{qid}"
        payload = {
            "globalConcepts": tags_dict
        }
        try:
            response = self._api_request("PUT", url, json=payload, timeout=30)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"[ERR] Error updating QID {qid}: {e}")
            if hasattr(e, 'response') and e.response:
                print(f"Response: {e.response.text}")
            return {"success": False, "message": str(e)}

    def patch_question(self, qid: str, patch_payload: List[Dict[str, Any]]):
        """Updates a question using the partial update endpoint (POST with JSON Patch payload)."""
        if qid:
            qid = str(qid).strip().replace("'", "").replace('"', "")
        url = f"{self.base_url}/questions/partial?language=All&qids={qid}"
        try:
            # As per user specification, we use POST to the /partial endpoint
            response = self._api_request("POST", url, json=patch_payload, timeout=30)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"[ERR] Error patching QID {qid} via partial update: {e}")
            if hasattr(e, 'response') and e.response:
                print(f"Response: {e.response.text}")
            return {"success": False, "message": str(e)}

    def update_subject_lang(self, qid: str, subject_lang: str):
        """Updates the subjectLang field of a question in the LMS using PUT /questions/updatequestion."""
        if qid:
            qid = str(qid).strip().replace("'", "").replace('"', "")
        
        max_attempts = 3
        for attempt in range(max_attempts):
            try:
                full_q = self.get_question_details(qid)
                if not full_q:
                    return {"success": False, "message": "Could not fetch question for subjectLang update."}
                    
                full_q["subjectLang"] = subject_lang
                subj_val = full_q.get("subjectLang")
                if subj_val is None or str(subj_val).strip().lower() in ("", "none", "null", "undefined"):
                    full_q.pop("subjectLang", None)
                last_updated = full_q.get('updated', {}).get('on', '')
                url = f"{self.base_url}/questions/updatequestion?language=All&lastUpdatedOn={last_updated}"
                
                response = self._api_request("PUT", url, json=full_q, timeout=30)
                response.raise_for_status()
                return response.json()
            except Exception as e:
                is_retryable = False
                status_code = None
                if hasattr(e, 'response') and e.response is not None:
                    status_code = e.response.status_code
                    if status_code in [400, 403]:
                        is_retryable = True
                
                if is_retryable and attempt < max_attempts - 1:
                    print(f"[Warn] {status_code} Error on update_subject_lang for QID {qid}. Retrying update ({attempt+1}/{max_attempts})...")
                    time.sleep(1)
                    continue
                
                print(f"[ERR] Error updating subjectLang for QID {qid}: {e}")
                if hasattr(e, 'response') and e.response:
                    print(f"Response: {e.response.text}")
                return {"success": False, "message": str(e)}

    def update_question_all(self, qid: str, global_concepts: List[Dict] = None, subject_lang: str = None, html_sol: str = None, new_co: int = None, api_key: str = None, short_sol: str = None):
        """Updates globalConcepts, subjectLang, correct option, solution, and shortSol at once in a single PUT request."""
        if qid:
            qid = str(qid).strip().replace("'", "").replace('"', "")
        # --- NEW: Convert SVGs to PNGs and clean prompt placeholders before any processing ---
        if html_sol:
            html_sol = clean_lms_solution_html(html_sol)
            try:
                from svg_fixer_util import replace_svgs_with_pngs
                html_sol = replace_svgs_with_pngs(html_sol, self.token)
            except Exception as e:
                print(f"  ⚠️ SVG Fixer Utility failed: {e}")

        max_attempts = 3
        for attempt in range(max_attempts):
            try:
                total_in = 0
                total_out = 0

                # 1. Fetch details
                full_q = self.get_question_details(qid)
                if not full_q:
                    return {"success": False, "message": "Could not fetch question for update."}

                # 2. Update globalConcepts if provided
                if global_concepts is not None:
                    full_q["globalConcepts"] = global_concepts

                # 3. Update subjectLang if provided
                if subject_lang is not None:
                    full_q["subjectLang"] = subject_lang

                subj_val = full_q.get("subjectLang")
                if subj_val is None or str(subj_val).strip().lower() in ("", "none", "null", "undefined"):
                    full_q.pop("subjectLang", None)

                # 4. Update Correct Option (co) if provided
                if new_co is not None:
                    full_q["co"] = str(new_co)
                    full_q["correct_answer"] = str(new_co)
                    
                    # Synchronize root-level options if they exist
                    if "options" in full_q and isinstance(full_q["options"], list):
                        for idx, opt in enumerate(full_q["options"]):
                            if isinstance(opt, dict):
                                opt_prompt = str(opt.get("prompt") or "").strip()
                                is_this_correct = (opt_prompt == str(new_co)) if opt_prompt else ((idx + 1) == int(new_co))
                                opt["isCorrect"] = is_this_correct
                                opt["correct"] = is_this_correct
                    
                    lang_keys = [k for k in full_q.keys() if len(k) <= 3 and isinstance(full_q[k], dict) and full_q[k].get("value", "").strip()]
                    for lang in lang_keys:
                        full_q[lang]["co"] = str(new_co)
                        full_q[lang]["correct_answer"] = str(new_co)
                        
                        # Synchronize correctness state inside the options array to prevent duplicate marking in UI
                        options_list = full_q[lang].get("options") or []
                        for idx, opt in enumerate(options_list):
                            if isinstance(opt, dict):
                                opt_prompt = str(opt.get("prompt") or "").strip()
                                is_this_correct = (opt_prompt == str(new_co)) if opt_prompt else ((idx + 1) == int(new_co))
                                opt["isCorrect"] = is_this_correct
                                opt["correct"] = is_this_correct

                # 5. Translate and Update Solution if provided
                total_in = 0
                total_out = 0
                if html_sol:
                    from google import genai
                    from google.genai import types
                    target_languages = ['en']
                    lang_map = {
                        'hn': 'Hindi', 'hi': 'Hindi', 'mr': 'Marathi', 'gu': 'Gujarati', 'ta': 'Tamil', 
                        'te': 'Telugu', 'kn': 'Kannada', 'ml': 'Malayalam', 'bn': 'Bengali', 
                        'pa': 'Punjabi', 'or': 'Odia', 'as': 'Assamese', 'ur': 'Urdu'
                    }

                    for lang in target_languages:
                        val = full_q[lang].get('value', '').strip()
                        if not val:
                            continue

                        final_sol = html_sol
                        if lang != 'en' and lang in lang_map:
                            try:
                                current_api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("API_KEY") or os.getenv("GOOGLE_API_KEY")
                                if current_api_key:
                                    key_suffix = "unknown"
                                    suffix = str(current_api_key)[-4:]
                                    sanitized = "".join([c.lower() for c in suffix if c.isalnum() or c in ('_', '-')])
                                    if sanitized:
                                        key_suffix = f"k_{sanitized}"
                                    custom_labels = f"project=pyp_processing,workflow=mcq_extraction,api_key={key_suffix}"
                                    client = genai.Client(vertexai=False, api_key=current_api_key, http_options=types.HttpOptions(headers={'X-Custom-Labels': custom_labels}, timeout=300000, client_args={'http2': False}))
                                    
                                    prompt = (
                                        f"Translate the following HTML text into {lang_map[lang]}. "
                                        f"Keep all HTML tags, styles, and math formulas exactly as they are. "
                                        f"Translate only the visible text content.\n"
                                        f"CRITICAL RULES:\n"
                                        f"- DO NOT add any conversational filler, explanations, or introductory text (e.g., do NOT say 'Here is the translation' or 'There is no text to translate').\n"
                                        f"- DO NOT output your thought process or thinking steps. Do NOT write '*Wait, the text is...*' or 'I will translate it to'.\n"
                                        f"- Output ONLY the final translated HTML block and absolutely nothing else.\n"
                                        f"- If the HTML contains only images, equations, or no translatable text, simply return the exact original HTML as the output with no extra words.\n\n"
                                        f"HTML:\n{html_sol}"
                                    )
                                    
                                    response = client.models.generate_content(
                                        model="gemini-3-flash-preview",
                                        contents=prompt,
                                        config=types.GenerateContentConfig(
                                            temperature=0.0,
                                            safety_settings=[
                                                types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE"),
                                                types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_NONE"),
                                                types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_NONE"),
                                                types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_NONE"),
                                            ]
                                        )
                                    )
                                    
                                    translated_text = ""
                                    if response.text:
                                        translated_text = response.text
                                    elif response.candidates and response.candidates[0].content.parts:
                                        translated_text = "".join([p.text for p in response.candidates[0].content.parts if p.text])
                                    
                                    if translated_text.strip():
                                        clean_text = translated_text.strip()
                                        if "```" in clean_text:
                                            clean_text = re.sub(r"```[a-z]*\n?", "", clean_text)
                                            clean_text = clean_text.replace("```", "")
                                        final_sol = clean_text.strip()
                                        
                                        if response.usage_metadata:
                                            total_in += (response.usage_metadata.prompt_token_count or 0)
                                            total_out += (response.usage_metadata.candidates_token_count or 0)
                            except Exception as trans_err:
                                print(f"  ⚠️ Translation to {lang} failed: {trans_err}")

                        if 'sol' in full_q[lang]:
                            new_sol_list = []
                            found = False
                            for sol_entry in full_q[lang]['sol']:
                                if sol_entry.get('type') == 'tb':
                                    updated_entry = dict(sol_entry)
                                    updated_entry['value'] = final_sol
                                    new_sol_list.append(updated_entry)
                                    found = True
                                else:
                                    new_sol_list.append(sol_entry)
                            if not found:
                                new_sol_list.append({"type": "tb", "value": final_sol, "id": -1})
                            full_q[lang]['sol'] = new_sol_list
                        else:
                            full_q[lang]['sol'] = [{"type": "tb", "value": final_sol, "id": -1}]

                # 5b. Update shortSol if provided (only write to the English 'en' language block)
                if short_sol:
                    if 'en' in full_q and isinstance(full_q['en'], dict):
                        full_q['en']["shortSol"] = {
                            "value": short_sol,
                            "isShortSolutionPresent": True
                        }

                # 6. Put to updatequestion
                last_updated = full_q.get('updated', {}).get('on', '')
                url = f"{self.base_url}/questions/updatequestion?language=All&lastUpdatedOn={last_updated}"
                response_put = self._api_request("PUT", url, json=full_q, timeout=60)
                response_put.raise_for_status()
                return {
                    "success": True, 
                    "tokens_in": total_in, 
                    "tokens_out": total_out,
                    "data": response_put.json()
                }
            except Exception as e:
                is_retryable = False
                status_code = None
                if hasattr(e, 'response') and e.response is not None:
                    status_code = e.response.status_code
                    if status_code in [400, 403]:
                        is_retryable = True
                
                if is_retryable and attempt < max_attempts - 1:
                    print(f"[Warn] {status_code} Error on update_question_all for QID {qid}. Retrying update ({attempt+1}/{max_attempts})...")
                    time.sleep(1)
                    continue
                
                print(f"[ERR] Error updating question details for QID {qid}: {e}")
                if hasattr(e, 'response') and e.response:
                    print(f"Response: {e.response.text}")
                return {"success": False, "message": str(e), "tokens_in": total_in if 'total_in' in locals() else 0, "tokens_out": total_out if 'total_out' in locals() else 0}

    def update_correct_option(self, qid: str, correct_option: int):
        """Updates the correct option (co) in all language blocks of a question via full PUT."""
        if qid:
            qid = str(qid).strip().replace("'", "").replace('"', "")
        
        max_attempts = 3
        for attempt in range(max_attempts):
            try:
                full_q = self.get_question_details(qid)
                if not full_q:
                    return {"success": False, "message": "Could not fetch question for co update."}

                # 1. Update root-level correctness fields (CRITICAL for UI display and backend scoring)
                full_q["co"] = str(correct_option)
                full_q["correct_answer"] = str(correct_option)

                # Also synchronize root-level options if they exist
                if "options" in full_q and isinstance(full_q["options"], list):
                    for idx, opt in enumerate(full_q["options"]):
                        if isinstance(opt, dict):
                            opt_prompt = str(opt.get("prompt") or "").strip()
                            is_this_correct = (opt_prompt == str(correct_option)) if opt_prompt else ((idx + 1) == int(correct_option))
                            opt["isCorrect"] = is_this_correct
                            opt["correct"] = is_this_correct

                # 2. Update co and correct_answer in every language block that has question content
                lang_keys = [k for k in full_q.keys() if len(k) <= 3 and isinstance(full_q[k], dict) and full_q[k].get("value", "").strip()]
                for lang in lang_keys:
                    full_q[lang]["co"] = str(correct_option)
                    full_q[lang]["correct_answer"] = str(correct_option)
                    
                    # 3. Synchronize correctness state inside the options array to prevent duplicate marking in UI
                    options_list = full_q[lang].get("options") or []
                    for idx, opt in enumerate(options_list):
                        if isinstance(opt, dict):
                            opt_prompt = str(opt.get("prompt") or "").strip()
                            is_this_correct = (opt_prompt == str(correct_option)) if opt_prompt else ((idx + 1) == int(correct_option))
                            opt["isCorrect"] = is_this_correct
                            opt["correct"] = is_this_correct

                # 4. Construct URL - matching the successful solution update pattern
                subj_val = full_q.get("subjectLang")
                if subj_val is None or str(subj_val).strip().lower() in ("", "none", "null", "undefined"):
                    full_q.pop("subjectLang", None)
                last_updated = full_q.get('updated', {}).get('on', '')
                url = f"{self.base_url}/questions/updatequestion?language=All&lastUpdatedOn={last_updated}"
                
                response = self._api_request("PUT", url, json=full_q, timeout=30)
                response.raise_for_status()
                return response.json()
            except Exception as e:
                is_retryable = False
                status_code = None
                if hasattr(e, 'response') and e.response is not None:
                    status_code = e.response.status_code
                    if status_code in [400, 403]:
                        is_retryable = True
                
                if is_retryable and attempt < max_attempts - 1:
                    print(f"[Warn] {status_code} Error on update_correct_option for QID {qid}. Retrying update ({attempt+1}/{max_attempts})...")
                    time.sleep(1)
                    continue
                
                print(f"[ERR] Error updating correct option for QID {qid}: {e}")
                if hasattr(e, 'response') and e.response:
                    print(f"Response: {e.response.text}")
                return {"success": False, "message": str(e)}

    def update_question_solution(self, qid: str, html_sol: str, api_key: str = None, new_co: int = None):
        """Updates the explanation (solution) of a question in the LMS using the full-object PUT method.
           Optionally updates the correct option (co) in the same request to prevent API caching/race conditions.
        """
        if qid:
            qid = str(qid).strip().replace("'", "").replace('"', "")
        # --- NEW: Convert SVGs to PNGs and clean prompt placeholders before any processing ---
        if html_sol:
            html_sol = clean_lms_solution_html(html_sol)
            try:
                from svg_fixer_util import replace_svgs_with_pngs
                html_sol = replace_svgs_with_pngs(html_sol, self.token)
            except Exception as e:
                print(f"  ⚠️ SVG Fixer Utility failed: {e}")

        max_attempts = 3
        for attempt in range(max_attempts):
            try:
                # 1. Start with a fresh fetch logic (Helper uses _api_request inside)
                full_q = self.get_question_details(qid)
                if not full_q:
                    return {"success": False, "message": "Could not fetch question for update."}
                    
                # 1.5 Apply the new Correct Option (co) if provided (CRITICAL: Do this here to avoid sequential PUT race conditions)
                if new_co is not None:
                    full_q["co"] = str(new_co)
                    full_q["correct_answer"] = str(new_co)
                    
                    # Synchronize root-level options if they exist
                    if "options" in full_q and isinstance(full_q["options"], list):
                        for idx, opt in enumerate(full_q["options"]):
                            if isinstance(opt, dict):
                                opt_prompt = str(opt.get("prompt") or "").strip()
                                is_this_correct = (opt_prompt == str(new_co)) if opt_prompt else ((idx + 1) == int(new_co))
                                opt["isCorrect"] = is_this_correct
                                opt["correct"] = is_this_correct
                    
                    lang_keys = [k for k in full_q.keys() if len(k) <= 3 and isinstance(full_q[k], dict) and full_q[k].get("value", "").strip()]
                    for lang in lang_keys:
                        full_q[lang]["co"] = str(new_co)
                        full_q[lang]["correct_answer"] = str(new_co)
                        
                        # Synchronize correctness state inside the options array to prevent duplicate marking in UI
                        options_list = full_q[lang].get("options") or []
                        for idx, opt in enumerate(options_list):
                            if isinstance(opt, dict):
                                opt_prompt = str(opt.get("prompt") or "").strip()
                                is_this_correct = (opt_prompt == str(new_co)) if opt_prompt else ((idx + 1) == int(new_co))
                                opt["isCorrect"] = is_this_correct
                                opt["correct"] = is_this_correct

                    
                # 2. Modify the solution field for 'en' block ONLY (do not translate or update other languages as requested)
                target_languages = ['en']
                
                total_in = 0
                total_out = 0

                # Translation Map for Gemini
                lang_map = {
                    'hn': 'Hindi', 'hi': 'Hindi', 'mr': 'Marathi', 'gu': 'Gujarati', 'ta': 'Tamil', 
                    'te': 'Telugu', 'kn': 'Kannada', 'ml': 'Malayalam', 'bn': 'Bengali', 
                    'pa': 'Punjabi', 'or': 'Odia', 'as': 'Assamese', 'ur': 'Urdu'
                }

                for lang in target_languages:
                    # ONLY translate/update if the language block has actual question content
                    val = full_q[lang].get('value', '').strip()
                    if not val:
                        continue

                    # Determine which solution text to use
                    final_sol = html_sol
                    if lang != 'en' and lang in lang_map:
                        try:
                            # Use provided api_key or fallback to environment
                            current_api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("API_KEY") or os.getenv("GOOGLE_API_KEY")
                            if not current_api_key:
                                print(f"    ⚠️ No API Key found (checked GEMINI_API_KEY, API_KEY, GOOGLE_API_KEY). Skipping translation for {lang}.")
                            else:
                                key_suffix = "unknown"
                                if current_api_key:
                                    suffix = str(current_api_key)[-4:]
                                    sanitized = "".join([c.lower() for c in suffix if c.isalnum() or c in ('_', '-')])
                                    if sanitized:
                                        key_suffix = f"k_{sanitized}"
                                custom_labels = f"project=pyp_processing,workflow=mcq_extraction,api_key={key_suffix}"
                                client = genai.Client(vertexai=False, api_key=current_api_key, http_options=types.HttpOptions(headers={'X-Custom-Labels': custom_labels}, timeout=300000, client_args={'http2': False}))
                                
                                # Simplified, more direct prompt
                                prompt = (
                                    f"Translate the following HTML text into {lang_map[lang]}. "
                                    f"Keep all HTML tags, styles, and math formulas exactly as they are. "
                                    f"Translate only the visible text content.\n"
                                    f"CRITICAL RULES:\n"
                                    f"- DO NOT add any conversational filler, explanations, or introductory text (e.g., do NOT say 'Here is the translation' or 'There is no text to translate').\n"
                                    f"- DO NOT output your thought process or thinking steps. Do NOT write '*Wait, the text is...*' or 'I will translate it to'.\n"
                                    f"- Output ONLY the final translated HTML block and absolutely nothing else.\n"
                                    f"- If the HTML contains only images, equations, or no translatable text, simply return the exact original HTML as the output with no extra words.\n\n"
                                    f"HTML:\n{html_sol}"
                                )
                                
                                response = client.models.generate_content(
                                    model="gemini-3-flash-preview",
                                    contents=prompt,
                                    config=types.GenerateContentConfig(
                                        temperature=0.0,
                                        safety_settings=[
                                            types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE"),
                                            types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_NONE"),
                                            types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_NONE"),
                                            types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_NONE"),
                                        ]
                                    )
                                )
                                
                                # Extract text
                                translated_text = ""
                                try:
                                    if response.text:
                                        translated_text = response.text
                                    elif response.candidates and response.candidates[0].content.parts:
                                        translated_text = "".join([p.text for p in response.candidates[0].content.parts if p.text])
                                except Exception as e:
                                    print(f"    ⚠️ Could not extract text from Gemini: {e}")
                                
                                if translated_text.strip():
                                    # Clean up markdown fences
                                    clean_text = translated_text.strip()
                                    if "```" in clean_text:
                                        clean_text = re.sub(r"```[a-z]*\n?", "", clean_text)
                                        clean_text = clean_text.replace("```", "")
                                    
                                    final_sol = clean_text.strip()
                                    
                                    # Track usage
                                    if response.usage_metadata:
                                        total_in += (response.usage_metadata.prompt_token_count or 0) or 0
                                        total_out += (response.usage_metadata.candidates_token_count or 0) or 0
                                else:
                                    print(f"    ⚠️ Gemini returned an empty response. Response metadata: {response.usage_metadata}")
                        except Exception as trans_err:
                            print(f"  ⚠️ Translation to {lang} failed: {trans_err}")

                    if 'sol' in full_q[lang]:
                        # Update existing or add new 'tb' solution for this language
                        found = False
                        # Use a new list to avoid reference issues
                        new_sol_list = []
                        for sol_entry in full_q[lang]['sol']:
                            if sol_entry.get('type') == 'tb':
                                # Create a fresh copy for this specific language
                                updated_entry = dict(sol_entry)
                                updated_entry['value'] = final_sol
                                new_sol_list.append(updated_entry)
                                found = True
                            else:
                                new_sol_list.append(sol_entry)
                        
                        if not found:
                            new_sol_list.append({"type": "tb", "value": final_sol, "id": -1})
                        
                        full_q[lang]['sol'] = new_sol_list
                    else:
                        # If sol key doesn't exist but the language block does, initialize it
                        full_q[lang]['sol'] = [{"type": "tb", "value": final_sol, "id": -1}]
                
                subj_val = full_q.get("subjectLang")
                if subj_val is None or str(subj_val).strip().lower() in ("", "none", "null", "undefined"):
                    full_q.pop("subjectLang", None)
                # 3. Extract lastUpdatedOn
                last_updated = full_q.get('updated', {}).get('on', '')
                
                # 4. Construct URL - send per-language to ensure all language updates are accepted
                url = f"{self.base_url}/questions/updatequestion?language=All&lastUpdatedOn={last_updated}"
                response_put = self._api_request("PUT", url, json=full_q, timeout=60)
                response_put.raise_for_status()
                
                # Return combined result with token tracking
                return {
                    "success": True, 
                    "tokens_in": total_in, 
                    "tokens_out": total_out,
                    "data": response_put.json()
                }
            except Exception as e:
                is_retryable = False
                status_code = None
                if hasattr(e, 'response') and e.response is not None:
                    status_code = e.response.status_code
                    if status_code in [400, 403]:
                        is_retryable = True
                
                if is_retryable and attempt < max_attempts - 1:
                    print(f"[Warn] {status_code} Error on update_question_solution for QID {qid}. Retrying update ({attempt+1}/{max_attempts})...")
                    time.sleep(1)
                    continue
                
                print(f"[ERR] Error updating solution for QID {qid}: {e}")
                if hasattr(e, 'response') and e.response:
                    print(f"Response: {e.response.text}")
                return {"success": False, "message": str(e), "tokens_in": total_in if 'total_in' in locals() else 0, "tokens_out": total_out if 'total_out' in locals() else 0}

    def generate_source_tag(self, tag_text: str):
        """Generates a source tag in the LMS using query parameters."""
        url = f"{self.base_url}/tags"
        params = {
            "language": "All",
            "type": "source",
            "text": tag_text
        }
        
        try:
            resp = self._api_request("POST", url, params=params, timeout=30)
            if resp.status_code in [200, 201]:
                return resp.json()
            elif resp.status_code in [400, 409] and ("exists" in resp.text.lower() or "duplicate" in resp.text.lower()):
                return {"success": True, "message": "Tag already exists", "already_exists": True}
            else:
                return {"success": False, "status": resp.status_code, "message": resp.text}
        except Exception as e:
            return {"success": False, "message": str(e)}
    def generate_trivia_tag(self, tag_text: str):
        """Generates a trivia tag in the LMS using query parameters."""
        url = f"{self.base_url}/tags"
        params = {
            "language": "All",
            "type": "trivia",
            "text": tag_text,
            "forCustomMCQPage": "false"
        }
        
        try:
            resp = self._api_request("POST", url, params=params, timeout=30)
            if resp.status_code in [200, 201]:
                return resp.json()
            elif resp.status_code in [400, 409] and ("exists" in resp.text.lower() or "duplicate" in resp.text.lower()):
                return {"success": True, "message": "Tag already exists", "already_exists": True}
            else:
                return {"success": False, "status": resp.status_code, "message": resp.text}
        except Exception as e:
            return {"success": False, "message": str(e)}
