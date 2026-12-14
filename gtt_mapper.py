import re
import json
import os
import logging
import difflib
from typing import List, Dict, Any, Optional
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging to show in console, set to WARNING to suppress underlying httpx and google_genai logs
logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("gtt_mapper")
logger.setLevel(logging.INFO)

# Minimum confidence score to accept a fully-resolved tag path.
# Below this, only the subject-level tag is returned.
MIN_TAG_CONFIDENCE = 40.0

def load_repo_data(spreadsheet, allowed_subjects=None):
    """Fetch gttRepo and index it by the top-level 'subject' column."""
    try:
        ws = spreadsheet.worksheet("gttRepo")
        if not ws:
            return {}
        
        values = ws.get_all_values()
        if len(values) < 2: return {}
            
        repo_index = {}
        for row in values[1:]:
            if not row: continue
            raw_subj = str(row[0]).strip()
            if not raw_subj: continue
            
            # Extract name to check against allowed_subjects
            subj_name = raw_subj.split("|")[0].strip()
            
            if allowed_subjects:
                # Strict exact match (case-insensitive) after removing potential |ID suffix
                allowed_clean = [str(s).split("|")[0].strip().lower() for s in allowed_subjects]
                if subj_name.lower() not in allowed_clean:
                    continue

            if raw_subj not in repo_index:
                repo_index[raw_subj] = []
            repo_index[raw_subj].append(row)
            
        return repo_index
    except Exception as e:
        return {}

def load_solution_prompts(spreadsheet):
    """Fetch specialized solution prompts from solutionWritingPrompts sheet."""
    try:
        ws = spreadsheet.worksheet("solutionWritingPrompts")
        if not ws:
            return {}
            
        values = ws.get_all_values()
        if len(values) < 2: 
            return {}
        
        # Determine column indices from header
        headers = [h.strip().lower() for h in values[0]]
        prompt_idx = -1
        for i, h in enumerate(headers):
            if "prompt" in h:
                prompt_idx = i
                break
        
        if prompt_idx == -1:
            prompt_idx = len(headers) - 1
            
        prompt_map = {}
        for row in values[1:]:
            if not row or len(row) <= prompt_idx: continue
            path_parts = []
            for i in range(6):
                val = row[i] if (i < len(row) and i < prompt_idx) else ""
                path_parts.append(_clean_label(val).strip().lower())
            
            prompt_content = str(row[prompt_idx]).strip()
            if prompt_content:
                prompt_map[tuple(path_parts)] = prompt_content
                
        return prompt_map
    except Exception as e:
        logger.error(f"Error loading solution prompts: {e}")
        return {}

def load_short_sol_prompts(spreadsheet):
    """Fetch specialized short solution prompts from solutionWritingPrompts sheet using strictly 'shortPrompt' header."""
    try:
        ws = None
        for name in ["solutionWritingPrompts", "shortSolPrompts", "shortSolutionPrompts", "shortsolprompts"]:
            try:
                ws = spreadsheet.worksheet(name)
                if ws: break
            except: pass
        if not ws:
            return {}
            
        values = ws.get_all_values()
        if len(values) < 2: 
            return {}
        
        headers = [h.strip().lower() for h in values[0]]
        prompt_idx = -1
        # Look EXCLUSIVELY for 'shortPrompt' header column (no fallback to prompt)
        for i, h in enumerate(headers):
            if "shortprompt" in h or "short_prompt" in h or "short prompt" in h:
                prompt_idx = i
                break
        
        if prompt_idx == -1:
            logger.warning("No 'shortPrompt' header column found in sheet. Skipping short solution prompts.")
            return {}
            
        prompt_map = {}
        for row in values[1:]:
            if not row or len(row) <= prompt_idx: continue
            path_parts = []
            for i in range(6):
                val = row[i] if (i < len(row) and i < prompt_idx) else ""
                path_parts.append(_clean_label(val).strip().lower())
            
            prompt_content = str(row[prompt_idx]).strip()
            if prompt_content:
                prompt_map[tuple(path_parts)] = prompt_content
                
        return prompt_map
    except Exception as e:
        logger.error(f"Error loading short solution prompts: {e}")
        return {}

def _clean_label(val: Any) -> str:
    """Removes |ID from 'Name|ID' strings. For internal storage, we use names."""
    s = str(val).strip()
    if "|" in s:
        return s.split("|")[0].strip()
    return s

def _get_tag_object(val: Any) -> Dict[str, str]:
    """Returns a dict with title and id from 'Name|ID' strings."""
    s = str(val).strip()
    if "|" in s:
        parts = s.split("|")
        return {"title": parts[0].strip(), "id": parts[1].strip()}
    return {"title": s, "id": ""}

def _get_genai_client():
    raw_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    api_key = raw_key.split(",")[0].strip() if raw_key else None
    key_suffix = "unknown"
    if api_key:
        suffix = str(api_key)[-4:]
        sanitized = "".join([c.lower() for c in suffix if c.isalnum() or c in ('_', '-')])
        if sanitized:
            key_suffix = f"k_{sanitized}"
    custom_labels = f"project=pyp_processing,workflow=gtt_mapping,api_key={key_suffix}"
    return genai.Client(vertexai=False, api_key=api_key, http_options=types.HttpOptions(headers={'X-Custom-Labels': custom_labels}))

def _build_full_paths(repo_index: Dict[str, List[List[str]]], allowed_subjects: Optional[List[str]] = None) -> Dict[str, List[str]]:
    """Build taxonomy paths from repo_index, ensuring each path is unique."""
    subject_paths = {}
    for raw_subject, rows in repo_index.items():
        subject_name = _clean_label(raw_subject)
        
        if allowed_subjects is not None:
            # Strict exact match (case-insensitive) after removing potential |ID suffix
            allowed_clean = [_clean_label(s).lower().strip() for s in allowed_subjects]
            if subject_name.lower() not in allowed_clean:
                continue
                
        paths = set() # Use a set for automatic deduplication
        for row in rows:
            parts = [_clean_label(c) for c in row[0:6] if str(c).strip() and str(c).lower() != 'nan']
            if parts:
                # Add full path and all parent prefix paths
                for length in range(1, len(parts) + 1):
                    paths.add(" > ".join(parts[:length]))
        
        subject_paths[raw_subject] = sorted(list(paths)) # Sorted list for consistency
    return subject_paths


def batch_classify_questions(questions: List[Dict], repo_index: dict, allowed_subjects: List[str] = None, extra_instructions: str = "", api_key: Optional[str] = None, is_section_mapping: bool = False) -> tuple[List[Dict], dict]:
    """
    Highly accurate question classifier using Single-Step Filtered LLM approach.
    Ported from TagManager functionality.
    """
    if not questions or not repo_index:
        return questions, {"in": 0, "out": 0}

    # Automatically expand allowed_subjects to include Data Interpretation if Quantitative Aptitude is present
    if allowed_subjects:
        allowed_subjects = list(allowed_subjects)
        allowed_clean = [_clean_label(s).lower().strip() for s in allowed_subjects]
        if "quantitative aptitude" in allowed_clean and "data interpretation" not in allowed_clean:
            di_raw = None
            for k in repo_index.keys():
                if _clean_label(k).lower().strip() == "data interpretation":
                    di_raw = k
                    break
            if di_raw:
                allowed_subjects.append(di_raw)

        # Automatically expand allowed_subjects to include Verbal Reasoning if Logical Reasoning is present (Strictly exclude Digital Logic / Digital Electronics)
        if any(("reasoning" in s or "logical" in s or s == "logic") and "digital" not in s for s in allowed_clean) and "verbal reasoning" not in allowed_clean:
            vr_raw = None
            for k in repo_index.keys():
                if _clean_label(k).lower().strip() == "verbal reasoning":
                    vr_raw = k
                    break
            if vr_raw:
                allowed_subjects.append(vr_raw)

    # Use provided api_key or fallback to environment
    if not api_key:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if api_key and "," in api_key:
        api_key = api_key.split(",")[0].strip()
    elif api_key:
        api_key = api_key.strip()
        
    key_suffix = "unknown"
    if api_key:
        suffix = str(api_key)[-4:]
        sanitized = "".join([c.lower() for c in suffix if c.isalnum() or c in ('_', '-')])
        if sanitized:
            key_suffix = f"k_{sanitized}"
    custom_labels = f"project=pyp_processing,workflow=gtt_mapping,api_key={key_suffix}"
    client = genai.Client(vertexai=False, api_key=api_key, http_options=types.HttpOptions(headers={'X-Custom-Labels': custom_labels}))
    
    # CRITICAL: Pass allowed_subjects here to ensure ONLY those paths are built
    subject_paths_map = _build_full_paths(repo_index, allowed_subjects=allowed_subjects)
    all_tag_paths = []
    for paths in subject_paths_map.values():
        all_tag_paths.extend(paths)

    total_in = 0
    total_out = 0
    def _call_llm_for_tag(question_text: str, candidate_list: List[str], phase: int = 2, subject: str = "") -> tuple[str, float, int, int]:
        """
        Generic LLM call for either Subject identification (Phase 1) or Deep Taxonomy (Phase 2).
        """
        # Ensure candidates are unique and non-empty
        candidate_list = sorted(list(set([str(c).strip() for c in candidate_list if str(c).strip()])))

        # Determine prefix to strip for Phase 2 to save tokens
        prefix_to_strip = f"{subject} > " if (phase == 2 and subject) else ""
        
        llm_candidates = []
        for c in candidate_list:
            if prefix_to_strip and c.startswith(prefix_to_strip):
                llm_candidates.append(c[len(prefix_to_strip):])
            else:
                llm_candidates.append(c)

        candidate_list_str = "\n".join([f"{i+1}. {c}" for i, c in enumerate(llm_candidates)])

        if phase == 1:
            task_desc = "select the most appropriate SUBJECT (domain) from the provided list."
            criteria = """
   - 90-100: Certain about the subject domain.
   - < 50: The question doesn't fit any provided subject."""
            education_prioritization = ""
            if any("education" in c.lower() for c in candidate_list):
                education_prioritization = "- EDUCATION PRIORITIZATION: If the question relates to education, teaching methodologies, child development/pedagogy, school administration, education policies/committees, or educational history, and 'Education' is in the candidates list, you MUST select 'Education' instead of 'General Knowledge' or 'General Awareness'.\n"

            rules = f"""
CRITICAL RULES FOR SUBJECT CLASSIFICATION:
{education_prioritization}- STATE GK PRIORITIZATION: If the question explicitly mentions a specific state (e.g., "Gujarat", "Rajasthan", "Bihar", "Uttar Pradesh", etc.) and the candidates contain a matching state GK subject (e.g., "Gujarat GK" — NOTE: language subjects like "Gujarati" or "Hindi" are NOT state GK subjects), you MUST select that State GK subject instead of "General Knowledge" or "Current Affairs".
- GUJARATI VS GENERAL KNOWLEDGE:
  - Do NOT classify general knowledge, history, geography, landmarks (e.g. heritage city), or national awards questions related to Gujarat under the subject "Gujarati". The subject "Gujarati" is strictly for Gujarati language grammar, vocabulary, comprehension, and language mechanics questions. All general knowledge questions about Gujarat must be mapped to "General Knowledge" (or a specific "Gujarat GK" subject if available).
- HINDI VS HINDI LITERATURE (हिन्दी vs हिन्दी साहित्य):
  - General Hindi grammar, vocabulary, reading comprehension (गद्यांश / पद्यांश) questions, or fill-in-the-blanks MUST be classified under the subject "हिन्दी".
  - If a reading comprehension question (based on a गद्यांश or पद्यांश passage) asks about a literary concept (such as छन्द, अलंकार, रस, या संधि) within that passage, you MUST still classify its subject as "हिन्दी" so that it can be correctly mapped to the passage comprehension GTT tags under "हिन्दी".
  - Classify as "हिन्दी साहित्य" ONLY if the question is a standalone question purely testing Hindi literature history (e.g. आदिकाल, भक्तिकाल, रीतिकाल), author biographies, literary works, or standalone poetic theory.
- DIGITAL LOGIC VS REASONING (STRICT SEPARATION):
  - "Digital Logic" / "Digital Electronics": Technical Engineering, Computer Science, and Electronics questions dealing with:
    * Boolean algebra, truth tables, logic minimization, Karnaugh maps (K-maps)
    * Logic gates (AND, OR, NOT, NAND, NOR, XOR, XNOR)
    * Combinational circuits (multiplexers, demultiplexers, encoders, decoders, half/full adders)
    * Sequential circuits (latches, flip-flops: SR, JK, D, T, master-slave, counters, shift registers)
    * Number systems (binary, octal, hexadecimal, BCD, binary arithmetic, 1's and 2's complement)
    * Logic families (TTL, CMOS, ECL)
    MUST be classified under "Digital Logic" (or "Digital Electronics" / Computer Science) whenever available.
  - NEVER classify "Digital Logic" questions as "Logical Reasoning" or "Verbal Reasoning", and NEVER apply Verbal Reasoning or General Aptitude GTT tags to Digital Logic.
- VERBAL REASONING VS LOGICAL REASONING:
  - "Verbal Reasoning": Questions based on real-world textual statements, critical reasoning, and deductive verbal logic MUST be classified under "Verbal Reasoning" whenever "Verbal Reasoning" is an available candidate subject. This includes:
    * Statement and Conclusion / Statements and Conclusions (real-world situations/policies/reports, e.g. "Study the statement and determine which of the given conclusions logically follows...")
    * Statement and Assumption / Statements and Assumptions (e.g. "which of the assumptions is/are implicit...")
    * Statement and Argument / Statements and Arguments (e.g. "which argument is strong/weak...")
    * Statement and Course of Action / Course of Action
    * Cause and Effect
    * Assertions and Reasons / Assertion and Reason
    * Statements and Inferences / Drawing Inferences / Critical Reasoning
    Do NOT classify any of these as "Logical Reasoning".
  - "Logical Reasoning": Reserved for structural, algorithmic, formal symbolic, or diagrammatic puzzles, including:
    * SYLLOGISMS (CRITICAL DISTINCTION): Any question featuring categorical quantifiers ("All", "Some", "No", "Few", "Only", "Only a few", "Possibility", e.g. "All cats are dogs", "Some pens are books") MUST be classified under "Logical Reasoning" (Chapter: Syllogism). Even though syllogism questions mention "statements" and "conclusions", they are formal logic questions and must NEVER be classified under "Verbal Reasoning".
    * Letter clusters, alphabet test, sequence patterns, number series
    * Coding-decoding, mathematical operations / inequalities
    * Puzzles, seating arrangement (circular, linear, polygon, floor)
    * Blood relations, direction and distance, ranking and ordering
    * Venn diagrams
    * Non-verbal reasoning, mirror images, paper folding, counting figures
- QUANT VS SCIENCE: Physical/scientific phenomena without formulas/calculations MUST be "General Science".
- ADDRESS MATCHING & DATA VERIFICATION (STRICTLY MAP TO LOGICAL REASONING):
  - Questions asking to verify, compare, or find the exact match of an address, name, pin code, or string of alphanumeric data (e.g., "Which of the following options matches the given address exactly?", "Find the exact match of the given address / name / roll number / code"):
    * You MUST classify these questions under "Logical Reasoning" (or "Reasoning" / "General Intelligence").
    * NEVER classify these questions under "English", "General English", "Verbal English", "Verbal Ability", or "Verbal Reasoning". These questions test observational accuracy and character-by-character visual comparison, NOT English grammar, vocabulary, or comprehension.
"""
        else:
            task_desc = "select the SINGLE most appropriate deep taxonomy tag from the provided list."
            criteria = """
   - 90-100: Perfect match for subject, topic, and sub-topic.
   - 70-89: Subject and topic match well, but sub-topic is a best guess.
   - 50-69: Only the broad subject matches; the topic seems incorrect or missing.
   - < 50: The subject itself seems completely wrong for this question."""
            
            # Dynamically filter rules to only include what's relevant to the current subject to save tokens
            subj_lower = subject.lower()
            rules_list = []
            
            if "english" in subj_lower or "verbal ability" in subj_lower:
                rules_list.append("""CRITICAL RULES FOR ENGLISH QUESTIONS:
- "Reading Comprehension": Choose this (or a path containing "Reading Comprehension") for any question based on a reading passage, article, or poem where the student is asked to answer questions about the text (e.g., main idea, facts, tone, or word meanings in context of the passage). If the question has multiple choice options (MCQs), you MUST select "Verbal Ability > Reading Comprehension" (or a path under Verbal Ability). Do NOT select "Descriptive > Reading Comprehension" if the question contains options, as Descriptive paths are strictly for subjective questions without options. Do NOT choose "Cloze Test" unless the passage contains numbered blanks.
- "Error Spotting": Choose this if the directions ask to find the segment of the sentence that contains a grammatical error.
- "Sentence Improvement" / "Sentence Correction": Choose this if the directions ask to REPLACE a highlighted/bracketed phrase to make the sentence correct.
- "Cloze Test": Choose this for ANY question that is part of a reading comprehension passage containing numbered blanks or numbered word references (e.g., (1), (2), (3)...). Even if the question asks for a word's meaning, if it refers to a number in the Cloze passage, tag it as "Cloze Test".
- "Sentence Completion" / "Fill in the Blanks": Choose this (or a path containing "Sentence Completion" / "Fill in the Blanks" / "Fill in the Blank") for any single isolated sentence containing blank spaces (e.g. "_", "_______"). You MUST map these questions to "Sentence Completion" or "Fill in the Blanks", regardless of the specific grammatical topic (such as prepositions, articles, tenses, conjunctions, or vocabulary) being tested. Do NOT select the specific grammatical topic (e.g., do NOT choose "Prepositions" or "Articles") for these questions.
- NEVER map "Address Matching" or "Data Checking" questions to English/Verbal Ability. Questions asking to find the exact match of an address, name, or pin code belong strictly to "Logical Reasoning".""")

            if "clerical" in subj_lower:
                rules_list.append("""CRITICAL RULES FOR CLERICAL APTITUDE:
- "Data Checking" / "Attention to Detail" / "Comparison Ability": Choose this for any question asking to find an exact match of an address, name, code, combination of numbers/letters, or verify clerical discrepancies (e.g. "Which of the following options matches the given address exactly?").""")
            
            if "quant" in subj_lower or "math" in subj_lower or "data int" in subj_lower:
                rules_list.append("""CRITICAL RULES FOR QUANT/DI QUESTIONS:
- If the question involves reading a chart, graph, or data table, you MUST select a "Data Interpretation" tag if available. Always prioritize mapping any data interpretation question to "Data Interpretation" instead of "Quantitative Aptitude" when both are available.
- Do NOT select "Data Interpretation" or "Caselet DI" for standard arithmetic word problems (e.g., LCM, HCF, Time & Work, Profit & Loss), even if they contain numbers or short paragraphs.
- "Profit, Loss and Discount": If the question contains terms like "shopkeeper", "marked price", "selling price", "cost price", "discount", "markup", or "profit" (even if solved using successive percentage changes, e.g. "offers a discount of 25% and then increases price by 20%"), you MUST classify it under "Profit, Loss and Discount" (or related Discount/Profit sub-topics). Do NOT classify it under general "Percentage" or "Successive Percentage Change".
- "Mathematical Operations" (Operator/Operand Interchange): If the question asks to solve an equation AFTER interchanging mathematical signs (operators) or operands (numbers), or using symbols to represent them (e.g., 'A' means '+', '5' and '6' are interchanged), you MUST classify this as "Logical Reasoning". Do NOT classify as "Quantitative Aptitude".
- "Number Series" (Missing/Wrong/Mixed): Classify these as "Logical Reasoning" unless they specifically involve AP, GP, or HP formulas.
- "Number Arrangement / Digit Manipulation": Classify questions about adding/subtracting from specific digits in a number (e.g., "1 is added to even digits"), or rearranging positions within a number, as "Logical Reasoning".
- "Coding System / Hashing System / Roll Number System": Classify questions describing custom coding rulesets or formatting rules as "Logical Reasoning".
- "Simple Number Puzzles": Classify basic number sequence square equations as "Logical Reasoning".
- Simplification Chapter Sub-topic Routing Rules (Based on Visual Markers & Prioritization):
  - "Fractions": Select this if the question visually contains any fraction format—including normal fractions (e.g., "3/4", "/"), mixed fractions, or LaTeX fractions (e.g., "\frac{a}{b}")—even if the solving process requires BODMAS rules.
  - "Decimals": Select this if the question visually contains any decimal numbers (e.g., "0.5", "1.25"), even if the solving process requires BODMAS rules.
  - "Bodmas Rule": Select this ONLY for pure, multi-operational calculations containing brackets, division, multiplication, addition, and subtraction involving INTEGERS/WHOLE NUMBERS ONLY.
  - PRIORITIZE FRACTIONS & DECIMALS: If a question has characteristics of both BODMAS (e.g., nested brackets, multiple operators) and Fractions/Decimals (e.g., standard or LaTeX fractions, decimals), you MUST prioritize mapping it to "Fractions" or "Decimals" over "Bodmas Rule".
  - "Approx Value": Select this if the question explicitly contains words like "approximate value", "approximately", "approx", or asks for an estimated/nearest result.
  - "Surds and Indices": Select this if the calculation contains powers, exponents, indices, surds, square roots, or cube roots (e.g., 2³, √16, 5^(1/2)).
  - "Percentage": Select this if the simplification expression primarily involves calculating percentages (e.g., "25% of 400").
  - "Basic Operation": Select this for simple, single-step additions, subtractions, or basic equations that do not involve brackets or complex multi-level operations.
  - "Simplification" vs Word Problems / Other Chapters: Do NOT map a question to any Simplification sub-topic if it is a word problem or belongs to another specific math chapter (e.g., Profit & Loss, Simple/Compound Interest, Averages, Time & Work, Speed Time & Distance, Mensuration, Algebra). Only map to Simplification sub-topics if the question is a pure, abstract calculation/expression.""")
                
            if "verbal reasoning" in subj_lower:
                rules_list.append("""CRITICAL RULES FOR VERBAL REASONING QUESTIONS:
- "Statements and Conclusions": Select this whenever the question gives a real-world, context-driven statement followed by numbered conclusions (e.g. Conclusion I, Conclusion II, or Conclusions: I, II) and asks "which of the given conclusions logically follows / follow?". Even if the statement describes an event, policy, action, cause, or survey, if the task is evaluating whether Conclusion I or II follows, you MUST select "Statements and Conclusions" (NOT "Cause and Effect"). NOTE: Do NOT select this for Syllogisms containing quantifiers ("All A are B", "Some X are Y", "No P is Q") — Syllogisms belong strictly to "Logical Reasoning > Syllogism".
- "Statements and Assumptions": Select this if the question gives a statement followed by assumptions (e.g. Assumption I, Assumption II) and asks "which of the assumptions is/are implicit?".
- "Statements and Arguments": Select this if the question gives a statement/issue followed by arguments and asks "which argument is strong/weak?".
- "Statements and Inferences": Select this if the question asks what can be deduced/inferred from the passage or statement.
- "Course of Action": Select this if the question presents a problem/situation followed by courses of action to solve it.
- "Cause and Effect": Select this ONLY when the question gives two statements (Statement I and Statement II) and the question or options specifically ask whether one statement is the cause and the other is its effect (e.g. "Statement I is the cause and Statement II is the effect"). Do NOT select Cause and Effect when the question asks which conclusion follows.
- "Assertions and Reasons": Select this if the question gives an Assertion (A) and a Reason (R) and asks if R is the correct explanation of A.
- "Critical Reasoning": Select this for other general textual reasoning questions assessing premises, flaws, paradoxes, or strengthening/weakening arguments.""")

            if ("logic" in subj_lower or "reasoning" in subj_lower) and "verbal" not in subj_lower and "digital" not in subj_lower:
                rules_list.append("""CRITICAL RULES FOR SERIES & REASONING QUESTIONS:
- "Address Matching / Data Checking": For questions asking to find the exact match of a given address, name, pin code, or string of letters/digits (e.g. "Which of the following options matches the given address exactly?"):
  * Select "Similarity and Differences > Similarity > Letter and Number based" (or "Similarity and Differences > Similarity" / "Similarity and Differences").
  * If "Similarity and Differences" is not available in the candidates, select "Arrangement and Pattern" or "Alphabet or Word Test".
- "Syllogism": Select this for all formal categorical syllogisms featuring quantifiers like "All", "Some", "No", "Few", "Only", "Only a few", or possibility cases (e.g., "All A are B", "Some X are Y", "No P is Q").
- "Missing Term": Select this category/tag if the question presents a series and asks to find a term located BETWEEN the first term and the last term in the series.
- "Complete the Series": Select this category/tag if the question presents a series and asks to find the LAST term in the series.
- "Similarity and Differences": Select this category/tag for questions presenting multiple pairs where you need to identify which pairs share the same transformation pattern.
- "Classification": Select this category/tag for "Odd One Out" or grouping questions.
- "Coding and Decoding in Fictitious Language": Select this category/tag for questions that provide code mappings for specific words.
- "Family Tree Problems": Select this category/tag for Blood Relation questions defining a direct chain of relationships between variables.
- "General Blood Relation Problems": Select this category/tag for Blood Relation questions where a person is pointing to or discussing another person.""")

            if "knowledge" in subj_lower or "current" in subj_lower or "gk" in subj_lower or "affairs" in subj_lower:
                rules_list.append("""CRITICAL RULES FOR GK / CURRENT AFFAIRS:
- "Current Affairs": Choose this for any question about recent news, government schemes, national achievements, or recent appointments.
- "Government Schemes / National Affairs": Prioritize tags under "Current Affairs" or "General Knowledge > National Affairs".
- "Famous Places": Choose this (or a path containing "Famous Places") for questions about geographical landmarks, monuments, cities, states, heritage sites, national parks, wildlife sanctuaries, historical sites, structures, and tourist destinations (e.g. declaring a city as a heritage city).
- "Awards and Honours": Classify questions about awards, prizes, honors, and recognitions (e.g., Jnanpith Award, Nobel Prize, Padma Awards, Sahitya Akademi Award, etc.) under "Awards and Honours" (or specific sub-topics like "Awards and Honours > Writers Award" or "Awards and Honours > National Awards") even if the question mentions authors, creators, books, or famous people. Do NOT classify them under "Books and Authors" unless they are specifically asking about a book title, publication, or authorship of a specific work.
- "Books and Authors": Do NOT classify general questions about politicians, inaugurations, public facilities, transport infrastructure, landmarks, or government projects under "Books and Authors" even if the options contain names of famous leaders. Only choose "Books and Authors" (or related sub-topics) if the question explicitly asks about a book title, novel, autobiography, biography, author, writer, poet, or publication.""")

            if ("hindi" in subj_lower or "हिन्दी" in subj_lower) and not ("english" in subj_lower or "gujarati" in subj_lower):
                rules_list.append("""CRITICAL RULES FOR HINDI QUESTIONS:
- "पत्र लेखन": If the question relates to official letters or communication terms, select candidate path containing "पत्र लेखन".
- "गद्यांश / पद्यांश" (Comprehension/Passage-based Questions): If the question has a passage/comprehension context, look at the passage text. If the passage mentions "गद्यांश", you MUST map the question to "हिन्दी > पाठ बोधन > गद्यांश". If the passage mentions "पद्यांश", you MUST map the question to "हिन्दी > पाठ बोधन > पद्यांश". Do NOT map based on the individual question items if the parent passage is a prose (गद्यांश) or poetry (पद्यांश) text.
- "रिक्त स्थानों की पूर्ति": Select ONLY when no other specific grammatical topic is being tested. रिक्त स्थान की पूर्ती के प्रश्न में अगर किसी व्याकरण के टॉपिक (जैसे क्रिया, विशेषण, संज्ञा, सर्वनाम, कारक, संधि, समास, पर्यायवाची, विलोम आदि) से प्रश्न पूछता है, तो हम उस व्याकरण के टॉपिक की GTT लगाते हैं न कि "रिक्त स्थानों की पूर्ति" की। If the stem asks to fill the blank with a specific category (e.g., "क्रिया शब्द का चयन करें" or "उचित सर्वनाम"), you MUST select that specific grammatical topic (e.g., "क्रिया" or "विशेषण") instead of "रिक्त स्थानों की पूर्ति".""")

            rules = "\n\n".join(rules_list) if rules_list else "Use the taxonomy structure and match based on the question subject, topic, and details."

        # Refresh prompt with cleaned list
        prompt = f"""Analyze the following exam question and {task_desc}
 
QUESTION:
{question_text}
 
CANDIDATE LIST ({len(candidate_list)} options):
{candidate_list_str}
 
INSTRUCTIONS:
1. Select the exact text from the candidate list.
2. If the question does not fit any deep sub-topic perfectly (for example, if a Compound Interest question is compounded annually but the only deep option in the candidates is "Compound Interest > Half - Yearly"), you MUST select a matching parent prefix path (e.g., "Quantitative Aptitude > Interest > Compound Interest" or "Quantitative Aptitude > Interest") instead of choosing a wrong deep tag.
3. Provide an objective confidence score (0 to 100) based on this criteria:
{criteria}

{rules}

{f'ADDITIONAL INSTRUCTIONS: {extra_instructions}' if extra_instructions else ''}
"""
        schema = {
            "type": types.Type.OBJECT,
            "properties": {
                "selected_tag": {
                    "type": types.Type.STRING,
                    "description": "The exact full path from the candidate list"
                },
                "confidence": {
                    "type": types.Type.NUMBER,
                    "description": "Objective confidence score from 0.0 to 100.0 based on criteria"
                }
            },
            "required": ["selected_tag", "confidence"]
        }

        try:
            def _call_gemini(s):
                return client.models.generate_content(
                    model="gemini-3-flash-preview", 
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=s,
                        temperature=0.0
                    )
                )

            try:
                response = _call_gemini(schema)
            except Exception as e:
                if "400" in str(e) or "INVALID_ARGUMENT" in str(e):
                    if "enum" in schema["properties"]["selected_tag"]:
                        del schema["properties"]["selected_tag"]["enum"]
                    response = _call_gemini(schema)
                else:
                    raise e
            
            # Track tokens
            ti = response.usage_metadata.prompt_token_count or 0
            to = response.usage_metadata.candidates_token_count or 0
            
            result_data = json.loads(response.text)
            selected_path = result_data.get("selected_tag", "").strip()
            confidence = float(result_data.get("confidence", 0.0))

            # EXACT MATCH GUARANTEE against the stripped list (llm_candidates)
            if selected_path not in llm_candidates and llm_candidates:
                closest = difflib.get_close_matches(selected_path, llm_candidates, n=1, cutoff=0.0)
                if closest:
                    selected_path = closest[0]
                else:
                    selected_path = llm_candidates[0]
            
            # Reconstruct the full hierarchical path by prepending the subject prefix back
            if prefix_to_strip and not selected_path.startswith(prefix_to_strip):
                selected_path = prefix_to_strip + selected_path
            
            return selected_path, confidence, ti, to
        except Exception as e:
            logger.error(f"LLM Error: {e}")
            return candidate_list[0] if candidate_list else "", 0.0, 0, 0

    def _get_valid_prefixes(subject_str: str) -> List[str]:
        s_clean = subject_str.strip().lower()
        valid = []
        if "quant" in s_clean or "math" in s_clean or "data int" in s_clean:
            valid.extend(["Quantitative Aptitude", "Data Interpretation"])
        elif "english" in s_clean or "verbal" in s_clean:
            valid.extend(["English", "Verbal Reasoning"])
        elif ("logic" in s_clean or "reasoning" in s_clean) and "digital" not in s_clean:
            valid.extend(["Logical Reasoning", "Verbal Reasoning"])
        elif "general" in s_clean or "knowledge" in s_clean or "current" in s_clean:
            valid.extend(["General Knowledge", "Current Affairs"])
            if subject_str:
                valid.append(_clean_label(subject_str))
        else:
            if subject_str:
                valid.append(_clean_label(subject_str))
        return valid

    def _get_row_by_path(path: str):
        """Find the exact or prefix-matching row in repo_index using normalized strings."""
        target_parts = [p.strip().lower() for p in path.split(">") if p.strip()]
        target_len = len(target_parts)
        if target_len == 0:
            return None

        # 1. Try exact normalized match first
        for raw_subject, rows in repo_index.items():
            for row in rows:
                clean_parts = [_clean_label(c).strip().lower() for c in row[0:6] if str(c).strip() and str(c).lower() != 'nan']
                if clean_parts == target_parts:
                    return row

        # 2. Try prefix match (find row where the first target_len elements match target_parts)
        for raw_subject, rows in repo_index.items():
            for row in rows:
                clean_parts = [_clean_label(c).strip().lower() for c in row[0:6] if str(c).strip() and str(c).lower() != 'nan']
                if clean_parts[:target_len] == target_parts:
                    return row

        # 3. Last fallback: Find first row of target subject
        target_subject = target_parts[0]
        for raw_subject, rows in repo_index.items():
            if _clean_label(raw_subject).strip().lower() == target_subject:
                if rows:
                    return rows[0]
        return None

    # Step 1: Infer initial subjects for all questions (Phase 1)
    unique_subject_keys = list(repo_index.keys())
    
    if allowed_subjects is not None:
        expanded_allowed = list(allowed_subjects)
        # If Logical Reasoning or Reasoning is in allowed_subjects, also include Verbal Reasoning if available in repo (Strictly exclude Digital Logic / Digital Electronics)
        if any(("reasoning" in str(s).lower() or "logical" in str(s).lower() or str(s).lower() == "logic") and "digital" not in str(s).lower() for s in allowed_subjects):
            for raw_k in unique_subject_keys:
                clean_k = _clean_label(raw_k).strip().lower()
                if "verbal reasoning" in clean_k:
                    if raw_k not in expanded_allowed and _clean_label(raw_k) not in expanded_allowed:
                        expanded_allowed.append(_clean_label(raw_k))

        # Normalize to lower case for 100% strict matching
        allowed_clean = [_clean_label(s).lower().strip() for s in expanded_allowed]
        filtered_keys = [s for s in unique_subject_keys if _clean_label(s).lower().strip() in allowed_clean]
        unique_subject_keys = filtered_keys

    clean_subjects = [_clean_label(s) for s in unique_subject_keys]

    for q in questions:
        # CONTEXT IMPROVEMENT: Include Options in question text
        stmt = (q.get("comp_en") or "") + " " + (q.get("statement_en") or q.get("question_html") or "")
        opts = []
        for o in q.get("options", []):
            if isinstance(o, dict):
                # Handle dictionary options from LMS
                o_text = o.get("option_en") or o.get("option_html") or ""
                opts.append(o_text)
            else:
                opts.append(str(o))
        
        # Combine Statement + Options for better reasoning (essential for Mixture/Election context)
        q_text_full = f"{stmt} OPTIONS: {' | '.join(opts)}"
        q_text_clean = re.sub('<[^<]+?>', ' ', q_text_full).strip()
        
        # Use full clean question text (no slicing) so that passage, question, and options are never cut off
        q_text_slice = q_text_clean
        
        # Inject prompt-level hint if the question has MCQ options
        if opts and any(str(o).strip() for o in opts):
            q_text_slice += "\n\nCRITICAL NOTE: This question contains multiple-choice options (MCQs). Therefore, you MUST NOT map this to 'Descriptive > Reading Comprehension'. You MUST map this to 'Verbal Ability > Reading Comprehension' (or a path under Verbal Ability)." 
        
        # --- PHASE 1: SUBJECT IDENTIFICATION (LLM) ---
        if not unique_subject_keys:
            q["subject"] = q["chapter"] = q["topic"] = q["subTopic"] = q["subTopic1"] = q["subTopic2"] = ""
            q["confidence"] = 0
            logger.warning(f"No subject candidates found for QID {q.get('_id', 'unknown')} — skipping GTT mapping.")
            continue

        if len(unique_subject_keys) == 1:
            chosen_subject_label = clean_subjects[0]
            chosen_raw_subject = unique_subject_keys[0]
        else:
            path1, conf1, ti1, to1 = _call_llm_for_tag(q_text_slice, clean_subjects, phase=1)
            total_in += ti1
            total_out += to1
            
            # Retry Phase 1 if low confidence (< 60.0)
            if conf1 < 60.0:
                path1_r, conf1_r, ti1_r, to1_r = _call_llm_for_tag(q_text_slice, clean_subjects, phase=1)
                total_in += ti1_r
                total_out += to1_r
                if conf1_r > conf1:
                    path1, conf1 = path1_r, conf1_r
            
            chosen_subject_label = path1
            
            # Map back to raw subject key (Name|ID)
            chosen_raw_subject = ""
            for raw_s in unique_subject_keys:
                if _clean_label(raw_s) == chosen_subject_label:
                    chosen_raw_subject = raw_s
                    break
            
            if not chosen_raw_subject:
                closest = difflib.get_close_matches(chosen_subject_label, clean_subjects, n=1, cutoff=0.0)
                if closest:
                    chosen_subject_label = closest[0]
                    for raw_s in unique_subject_keys:
                        if _clean_label(raw_s) == chosen_subject_label:
                            chosen_raw_subject = raw_s
                            break
                else:
                    chosen_raw_subject = unique_subject_keys[0]



        # --- PHASE 2: DEEP TAXONOMY IDENTIFICATION (LLM) ---
        candidates = subject_paths_map.get(chosen_raw_subject, [])
        
        candidates = sorted(list(set(candidates)))
        try:
            with open("gtt_candidates_debug.txt", "w", encoding="utf-8") as f:
                f.write(f"Chosen raw subject: {chosen_raw_subject}\n")
                f.write(f"Chosen subject label: {chosen_subject_label}\n")
                f.write("Candidates:\n")
                for c in candidates:
                    f.write(f"  - {c}\n")
        except:
            pass

        path, conf, ti, to = _call_llm_for_tag(q_text_slice, candidates, phase=2, subject=chosen_subject_label)
        total_in += ti
        total_out += to
        
        # Retry Phase 2 if low confidence (< 80.0)
        if conf < 80.0:
            path_r, conf_r, ti_r, to_r = _call_llm_for_tag(q_text_slice, candidates, phase=2, subject=chosen_subject_label)
            total_in += ti_r
            total_out += to_r
            if conf_r > conf:
                path, conf = path_r, conf_r
        
        # Final Processing
        if conf < MIN_TAG_CONFIDENCE:
            q["subject"] = path.split(" > ")[0] if " > " in path else ""
            q["chapter"] = q["topic"] = q["subTopic"] = q["subTopic1"] = q["subTopic2"] = ""
            q["confidence"] = conf
        else:
            row = _get_row_by_path(path)
            q["confidence"] = conf
            if row:
                selected_parts = [p.strip() for p in path.split(">") if p.strip()]
                depth = len(selected_parts)
                
                def clean(v): return _clean_label(v) if v else ""
                def to_obj(v): return _get_tag_object(v) if v else {"title": "", "id": ""}
                
                q["subject"]   = clean(row[0]) if depth >= 1 else ""
                q["chapter"]   = clean(row[1]) if depth >= 2 and len(row) > 1 else ""
                q["topic"]     = clean(row[2]) if depth >= 3 and len(row) > 2 else ""
                q["subTopic"]  = clean(row[3]) if depth >= 4 and len(row) > 3 else ""
                q["subTopic1"] = clean(row[4]) if depth >= 5 and len(row) > 4 else ""
                q["subTopic2"] = clean(row[5]) if depth >= 6 and len(row) > 5 else ""
                
                q["solution_prompt"] = str(row[6]).strip() if len(row) > 6 else ""
                q["tag_objects"] = {
                    "s": to_obj(row[0]) if depth >= 1 else {"title": "", "id": ""},
                    "c": to_obj(row[1]) if depth >= 2 and len(row) > 1 else {"title": "", "id": ""},
                    "t": to_obj(row[2]) if depth >= 3 and len(row) > 2 else {"title": "", "id": ""},
                    "st": to_obj(row[3]) if depth >= 4 and len(row) > 3 else {"title": "", "id": ""},
                    "st1": to_obj(row[4]) if depth >= 5 and len(row) > 4 else {"title": "", "id": ""},
                    "st2": to_obj(row[5]) if depth >= 6 and len(row) > 5 else {"title": "", "id": ""},
                }
            else:
                q["subject"] = path.split(" > ")[0]
                q["tag_objects"] = {"s": {"title": q["subject"], "id": ""}}

    return questions, {"tokens_in": total_in, "tokens_out": total_out}
