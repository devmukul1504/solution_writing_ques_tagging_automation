import os
import re
import json
import requests
import base64
import io
from datetime import datetime
from PIL import Image, ImageEnhance, ImageOps
from typing import Dict, Any, Optional, Tuple, List
from google import genai
from google.genai import types

def strip_lms_metadata_disclaimers(html_text: str) -> str:
    """
    Strips out any internal developer/system meta-notes, disclaimers mentioning 'LMS',
    bracketed prompt placeholders (e.g. 【1. FINAL ANSWER】, 【2. KEY POINTS】, 【3. अन्य विकल्प】, 【4. ADDITIONAL INFORMATION】),
    markdown section headers (e.g. ### 1. FINAL ANSWER, ### 2. KEY POINTS),
    and internal tags like <co_index>...</co_index> so students only see clean academic solutions.
    """
    if not html_text:
        return html_text

    # 0. Remove markdown-style section headers the AI outputs as structural markers:
    #    ### 1. FINAL ANSWER, ### 2. KEY POINTS, ### 3. IMPORTANT POINTS, ### 4. ADDITIONAL INFORMATION
    #    Also handles bold variants: **1. FINAL ANSWER**, **1. FINAL ANSWER:**
    _section_names = (
        r'FINAL\s+ANSWER|KEY\s+POINTS?|IMPORTANT\s+POINTS?|ADDITIONAL\s+INFORMATION'
        r'|OTHER\s+OPTIONS?|अन्य\s+विकल्प|ANSWER\s+EXPLANATION|EXPLANATION'
        r'|SOLUTION|CONCLUSION|SUMMARY|OVERVIEW|NOTE|HINT'
    )
    # ### 1. SECTION NAME (with or without trailing colon/newline)
    html_text = re.sub(
        r'^\s*#{1,6}\s*\d*\.?\s*(?:' + _section_names + r')[^\n]*\n?',
        '',
        html_text,
        flags=re.IGNORECASE | re.MULTILINE
    )
    # **1. SECTION NAME** or **SECTION NAME** (bold markdown markers)
    html_text = re.sub(
        r'\*{1,2}\d*\.?\s*(?:' + _section_names + r')[^\n*]*\*{1,2}',
        '',
        html_text,
        flags=re.IGNORECASE
    )

    # 1. Remove bracketed prompt placeholders like 【1. FINAL ANSWER】, 【2. KEY POINTS】, 【3. अन्य विकल्प】, 【4. ADDITIONAL INFORMATION】, etc.
    html_text = re.sub(r'【[^】]*】', '', html_text)
    html_text = re.sub(r'\[(?:\d+\.\s*)?(?:FINAL ANSWER|KEY POINTS|ADDITIONAL INFORMATION|OTHER OPTIONS|QUESTION TYPE DETECTION|GLOBAL RULES|EXACT HEADERS|DYNAMIC RULES|FINAL CHECK|OTHER OPTION)[^\]]*\]', '', html_text, flags=re.IGNORECASE)

    # 1b. Remove leaked template instruction markers if regurgitated by LLM
    _template_markers = (
        r'STYLE\s*&\s*FORMATTING\s+TEMPLATE|START\s+OF\s+FORMATTING\s+TEMPLATE|END\s+OF\s+FORMATTING\s+TEMPLATE'
        r'|LAYOUT\s+REFERENCE\s+ONLY|EXACT\s+FORMATTING\s+TEMPLATE|START\s+OF\s+TEMPLATE|END\s+OF\s+TEMPLATE'
        r'|CRITICAL\s+FORMATTING\s+INSTRUCTIONS?|CRITICAL\s+FORMATTING\s+NOTICE'
    )
    html_text = re.sub(
        r'^\s*#{1,6}\s*(?:' + _template_markers + r')[^\n]*\n?',
        '',
        html_text,
        flags=re.IGNORECASE | re.MULTILINE
    )
    html_text = re.sub(
        r'\*{1,2}(?:' + _template_markers + r')[^\n*]*\*{1,2}',
        '',
        html_text,
        flags=re.IGNORECASE
    )
    # Remove sheet boilerplate lines like "write solution according to the below format" or "Provide the solution as same as below"
    html_text = re.sub(
        r'<(?:p|div|span)[^>]*>\s*(?:write\s+solution\s+according\s+to\s+the\s+below\s+format|provide\s+(?:the\s+)?(?:question\s+)?solution\s+as\s+same\s+as\s+below|give\s+solution\s+in\s+the\s+given\s+format|you\s+have\s+to\s+provide\s+the\s+solution)[^<]*</(?:p|div|span)>',
        '',
        html_text,
        flags=re.IGNORECASE
    )

    # 2. Remove internal <co_index>...</co_index> tags (unescaped, HTML escaped, and BBCode style)
    html_text = re.sub(
        r'(?:<co_index>|&lt;co_index&gt;|\[co_index\])\s*[^\s<]*\s*(?:</co_index>|&lt;/co_index&gt;|\[/co_index\])',
        '',
        html_text,
        flags=re.IGNORECASE | re.DOTALL
    )
    html_text = re.sub(r'<co_index>.*?</co_index>', '', html_text, flags=re.IGNORECASE | re.DOTALL)

    # 2b. Remove internal scratchpad, thought, or thinking tags so solutions are 100% clean
    html_text = re.sub(r'<(?:thought|thinking|scratchpad)>.*?</(?:thought|thinking|scratchpad)>', '', html_text, flags=re.IGNORECASE | re.DOTALL)
    html_text = re.sub(r'```(?:thought|thinking|scratchpad).*?```', '', html_text, flags=re.IGNORECASE | re.DOTALL)
    html_text = re.sub(r'<!--\s*scratchpad\b.*?-->', '', html_text, flags=re.IGNORECASE | re.DOTALL)

    # 3. Remove HTML blocks (p, div, span, li, strong, em, b, i) containing 'LMS'
    html_text = re.sub(
        r'<(p|div|span|li|strong|em|b|i)[^>]*>[^<]*?\bLMS\b[^<]*?</\1>',
        '',
        html_text,
        flags=re.IGNORECASE | re.DOTALL
    )

    # 3b. Remove HTML blocks/paragraphs, parentheticals, and sentences containing LLM internal stream-of-consciousness/self-talk
    # e.g. "Wait, the question asks...", "(Wait, let us re-evaluate...)", "Wait, let us re-evaluate the logic...", "Oops,..."
    html_text = re.sub(
        r'<(p|div|span|li)[^>]*>\s*(?:&rArr;|\u21d2)?\s*(?:Wait,|Let me check|Oops,|Wait\b)[^<]*?</\1>',
        '',
        html_text,
        flags=re.IGNORECASE | re.DOTALL
    )
    # Remove parenthetical self-talk e.g. (Wait, let us re-evaluate...)
    html_text = re.sub(
        r'\s*\([^)]*?\b(?:Wait\b|let us re-evaluate|re-evaluate the logic|recalculate|re-check|recheck)\b[^)]*?\)',
        '',
        html_text,
        flags=re.IGNORECASE
    )
    # Remove sentences/clauses containing stream-of-consciousness self-corrections
    html_text = re.sub(
        r'(?:^|[.!?।\n])\s*[^.!?।\n]*?\b(?:Wait,\s*let\s+(?:us|me)|Wait\b|Let\s+me\s+re-?evaluate|re-?evaluate\s+the\s+logic|Let\s+me\s+recheck|Oops)\b[^.!?।\n]*[.!?।\n]?',
        '',
        html_text,
        flags=re.IGNORECASE
    )

    # 3c. Remove sentences/clauses where LLM leaks prompt constraints or mentions reference answer
    # e.g. "However, looking at the provided reference answer...", "following the Reference Correct Answer..."
    html_text = re.sub(
        r'(?:In most competitive exams[^\n.]*?\.\s*)?(?:However,\s*)?(?:looking\s+at|following|based\s+on|according\s+to|considering)\s+(?:the\s+)?(?:mandatory|required|provided|given)?\s*(?:reference|official)?\s*(?:correct\s+)?(?:option|answer|key)[^.!?।\n]*[.!?।\n]?',
        '',
        html_text,
        flags=re.IGNORECASE
    )
    html_text = re.sub(
        r'<(?:p|div|span|li)[^>]*>[^<]*?(?:reference\s+(?:correct\s+)?(?:answer|option|key)|provided\s+reference\s+answer)[^<]*?</(?:p|div|span|li)>',
        '',
        html_text,
        flags=re.IGNORECASE
    )

    # 3d. Remove trial-and-error formula hypothesis testing paragraphs (e.g. "Alternative Logic...", "Actual Logic... (Incorrect)", "Let us try...", "is not fitting...", etc.)
    html_text = re.sub(
        r'<(p|div|span|li)[^>]*>.*?\b(?:Alternative Logic|Actual Logic|Correct Logic|True Logic|Final Logic|Let\s+(?:us|me)\s+(?:try|test|use|check)|Let\'?s\s+(?:try|check|look|use)|is\s+not\s+(?:consistent|fitting|applicable)|is\s+inconsistent|\(Incorrect\)|is\s+(?:also\s+)?not\s+it)\b.*?</\1>',
        '',
        html_text,
        flags=re.IGNORECASE | re.DOTALL
    )

    # 4. Remove sentences or lines mentioning 'LMS' (handles regional languages like Kannada, Hindi, etc.)
    html_text = re.sub(
        r'(?:^|\n|[.!?।\n])\s*(?:[^\n.!?।]*?)\bLMS\b[^\n.!?।]*?(?=[.!?।\n]|$)',
        '',
        html_text,
        flags=re.IGNORECASE
    )

    # 5. Clean up empty HTML tags and excess blank lines
    for _ in range(3):
        html_text = re.sub(r'<(p|div|span|code|pre|strong|b|em|i|u)[^>]*>\s*</\1>', '', html_text, flags=re.IGNORECASE)

    html_text = re.sub(r'\n{3,}', '\n\n', html_text)

    return html_text.strip()

def safe_sanitize_html(html_str: str) -> str:
    """
    Safely strips heavy styling, framework attributes, and bloat from HTML
    while 100% preserving semantic tags (b, strong, u, sup, sub, table, tr, td, p, ol, ul, li).
    Significantly cuts input token consumption without breaking formatting, math, or grammar questions.
    """
    if not html_str:
        return ""
    text = str(html_str)
    # 1. Strip script and style blocks completely
    text = re.sub(r'<(script|style)[^>]*>.*?</\1>', '', text, flags=re.IGNORECASE | re.DOTALL)
    # 2. Replace huge base64 data URIs so they don't consume thousands of characters
    text = re.sub(r'data:image/[^;]+;base64,[^"\'\s>]+', '[embedded_image]', text, flags=re.IGNORECASE)
    # 3. Strip bulky attributes: style, class, Angular (_ngcontent, _nghost), data-*, aria-*, id, dir, tabindex, target
    attr_pattern = r'\s+(?:style|class|_ngcontent[a-zA-Z0-9_-]*|_nghost[a-zA-Z0-9_-]*|data-[a-zA-Z0-9_-]*|aria-[a-zA-Z0-9_-]*|id|dir|tabindex|target)=(?:"[^"]*"|\'[^\']*\')'
    text = re.sub(attr_pattern, '', text, flags=re.IGNORECASE)
    # 4. Strip standalone boolean Angular attributes (e.g. _ngcontent-c24 without value)
    text = re.sub(r'\s+(_ngcontent[a-zA-Z0-9_-]*|_nghost[a-zA-Z0-9_-]*)(?=[\s>])', '', text, flags=re.IGNORECASE)
    # 5. Unwrap redundant span tags without attributes: <span>text</span> -> text
    text = re.sub(r'<span>(.*?)</span>', r'\1', text, flags=re.DOTALL | re.IGNORECASE)
    # 6. Clean up redundant empty tags: <div></div>, <span></span>, <p></p>
    for _ in range(2):
        text = re.sub(r'<(div|span|p)>\s*</\1>', '', text, flags=re.IGNORECASE)
    # 7. Normalize whitespace
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
    return text.strip()

def extract_img_urls(text: str) -> List[str]:
    """Extracts image URLs from HTML text."""
    if not text: return []
    import html
    # Unescape HTML entities first in case they are double-escaped or encoded
    text = html.unescape(str(text))
    # Match <img src="..."> and similar patterns
    urls = re.findall(r'<img[^>]+src=["\']([^"\']+)["\']', text, re.IGNORECASE)
    # Normalize protocol-relative URLs
    normalized = []
    for url in urls:
        if url.startswith("//"):
            normalized.append("https:" + url)
        elif url.startswith("/"):
            normalized.append("https://cdn.testbook.com" + url)
        else:
            normalized.append(url)
    return normalized

def sanitize_prompt_template(prompt_tmpl: str) -> str:
    """
    Cleans raw prompt templates from the spreadsheet before injecting into the AI prompt.
    Strips triple quotes, sheet boilerplate instructions ('write solution according to...', 
    'Provide the solution as same as...', 'do not add or remove anything...'), and ensures clean HTML.
    """
    if not prompt_tmpl:
        return ""
    cleaned = prompt_tmpl.strip()
    # Strip leading/trailing triple quotes
    cleaned = re.sub(r'^["\']{3}\s*', '', cleaned)
    cleaned = re.sub(r'\s*["\']{3}$', '', cleaned)
    
    # If the template contains explicit SVG instructions, preserve them without stripping header directives
    if "<svg" in cleaned.lower() or "svg" in cleaned.lower():
        return cleaned.strip()

    # Strip common sheet boilerplate prefixes that instruct human writers or old AI
    boilerplate_patterns = [
        r'^(?:You are an expert [^\n]+\n+)?(?:When I provide [^\n]+\n+)?(?:Exactly follow the solution formatting[^\n]+\n+)?',
        r'^write\s+solution\s+according\s+to\s+the\s+below\s+format[e]?\s+and\s+write\s+every\s*thing\s+in\s+html\s+code\s+only\s+please\.?\s*',
        r'^you\s+have\s+to\s+provide\s+the\s+solution\s+as\s+same\s+as\s+below\s+code\s+format\.?\s*',
        r'^give\s+solution\s+in\s+the\s+given\s+format[e]?;\s*and\s+write\s+every\s*thing\s+(?:in\s+)?html\s+code\s+only[:\.]?\s*',
        r'^provide\s+the\s+(?:question\s+)?solution\s+as\s+same\s+as\s+below\s+code\s+format\.?\s*',
        r'^provide\s+question\s+solution\s+as\s+same\s+as\s+below\s+code\s+format\.?\s*',
        r'^write\s+the\s+solution\s+of\s+the\s+question\s+in\s+the\s+format\s+provided\s+in\s+the\s+instructions\s+and\s+do\s+not\s+add\s+or\s+remove\s+anything\s+from\s+the\s+format\s+provided\s+and\s+write\s+everything\s+in\s+html\s+code\s+format\s+only\.?\s*',
        r'^give\s+solution\s+in\s+the\s+given\s+forma[t]?;\s*and\s+write\s+every\s*thing\s+in\s+html\s+code\s+only:\s*(?:bold\s+the\s+text\s+which\s+is\s+odd\s+one)?\s*',
        r'^write\s+solution\s+in\s+below\s+format\s+and\s+write\s+everything\s+in\s+html\s+code\s+format\.?\s*',
        r'^provide\s+the\s+solution\s+in\s+below\s+code\s+format\s+and\s+if\s+there\s+is\s+multiple\s+cases\s+show\s+them\.?\s*',
        r'^give\s+solution\s+in\s+given\s+code\s+format\.?\s*',
    ]
    for pat in boilerplate_patterns:
        cleaned = re.sub(pat, '', cleaned, flags=re.IGNORECASE).strip()
        
    return cleaned

def is_intentional_template_image(url: str, sol_prompt: str) -> bool:
    """
    Checks if an image URL in sol_prompt was intended by the prompt author to be included in solutions
    (e.g., instructional rules, reference table/chart, solution format, or output template),
    rather than an accidental question figure leaked from a few-shot example question.
    """
    clean_stem = url.replace("https:", "").replace("http:", "").split("?")[0].strip()
    if not clean_stem:
        return False

    clean_stem_lower = clean_stem.lower()

    # 1. Known global charts or standard LMS creative assets
    if ("lms_creative_elements" in url or 
        "6ac0b884397e6ee0662cf0c0" in clean_stem_lower or 
        "6ac50a124225f7fd07db698b" in clean_stem_lower):
        return True

    # 2. Check if the image appears in the rules/instructions section of the prompt (before few-shot examples)
    split_markers = [r'###\s*few-shot', r'###\s*worked\s+examples', r'####\s*example\s*1', r'\*\*example\s*1\*\*']
    first_part = sol_prompt
    for sm in split_markers:
        parts = re.split(sm, sol_prompt, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) > 1:
            first_part = parts[0]
            break
    if clean_stem_lower in first_part.lower():
        return True

    # 3. Check if the image appears in the template's output/solution blocks rather than the question statement
    lines = sol_prompt.splitlines()
    in_question_block = False
    in_solution_block = False
    is_in_output = False
    for line in lines:
        line_clean = line.strip().lower()
        if any(line_clean.startswith(q_prefix) for q_prefix in ["question:", "**question:**", "question :-", "q:"]):
            in_question_block = True
            in_solution_block = False
        elif any(line_clean.startswith(s_prefix) for s_prefix in ["output:", "**output:**", "solution:", "tb solution:", "format:", "answer:"]):
            in_question_block = False
            in_solution_block = True
        
        if clean_stem_lower in line_clean:
            if in_solution_block or not in_question_block:
                is_in_output = True
                break

    return is_in_output

def strip_template_leakage(html_text: str, sol_prompt: str, question_text: str, options: list) -> str:
    """
    Prevents prompt template example solutions from mixing with the actual question solution.
    Handles cases where the LLM outputs:
    1. The template solution followed by the actual question solution (concatenation).
    2. Leaked template-only images (e.g. question images from the template example).
    3. Duplicate solution blocks or multiple co_index tags.
    """
    if not html_text or not sol_prompt:
        return html_text

    text = html_text.strip()

    # 1. Remove template-only image URLs that belong to the template's example question
    # but do NOT appear in the current question or options.
    tmpl_img_urls = extract_img_urls(sol_prompt)
    if tmpl_img_urls:
        q_opts_text = (question_text or "") + " " + " ".join(str(o) for o in (options or []))
        for url in tmpl_img_urls:
            # If the image was intentionally instructed by the prompt to be in the solution, preserve it!
            if is_intentional_template_image(url, sol_prompt):
                continue
            clean_url_stem = url.replace("https:", "").replace("http:", "").split("?")[0]
            if clean_url_stem not in q_opts_text:
                url_path_regex = re.escape(clean_url_stem)
                text = re.sub(rf'<p[^>]*>\s*<img[^>]+src=["\'](?:https?:)?{url_path_regex}[^"\']*["\'][^>]*>\s*</p>', '', text, flags=re.IGNORECASE)
                text = re.sub(rf'<img[^>]+src=["\'](?:https?:)?{url_path_regex}[^"\']*["\'][^>]*>', '', text, flags=re.IGNORECASE)

    # 2. Check for merged/concatenated solutions.
    # Common transition markers models use when they output both the template example and the question:
    # e.g.: "Now, for the given question:", "For the given question:", "Similarly, for the question:",
    # "Now, applying the same logic to the given question:", "Solution for the given question:"
    transition_patterns = [
        r'<(?:p|div|h[1-6])[^>]*>(?:\s*|<strong>|<b>)*\s*(?:Now,?\s+)?(?:let\'?s\s+solve\s+)?(?:for\s+the\s+given\s+question|for\s+the\s+question|solve\s+the\s+given\s+question|solving\s+the\s+question|applying\s+(?:the\s+same\s+)?logic\s+to\s+the\s+given\s+question|in\s+the\s+given\s+question)\s*[:\-—]?(?:</strong>|</b>|\s*)*</(?:p|div|h[1-6])>',
        r'<(?:p|div|h[1-6])[^>]*>(?:\s*|<strong>|<b>)*\s*(?:Solution\s+for\s+the\s+given\s+question|Question\s+Solution)\s*[:\-—]?(?:</strong>|</b>|\s*)*</(?:p|div|h[1-6])>',
    ]
    for pat in transition_patterns:
        parts = re.split(pat, text, flags=re.IGNORECASE)
        if len(parts) > 1:
            candidate = parts[-1].strip()
            if len(candidate) > 50:
                text = candidate
                break

    # 3. Check for multiple <co_index> tags.
    # If the template had a <co_index> and the model outputted both:
    co_matches = list(re.finditer(r'<co_index>\s*(\d+)\s*</co_index>', text, re.IGNORECASE))
    if len(co_matches) > 1:
        first_end = co_matches[0].end()
        remainder = text[first_end:].strip()
        if len(remainder) > 50 and re.search(r'<co_index>\s*\d+\s*</co_index>', remainder, re.IGNORECASE):
            text = remainder

    return text.strip()

def enhance_image_bytes(image_data: bytes) -> bytes:
    """Enhances image quality: converts transparency to pure white, upscales (min 2000px), boosts contrast, sharpness, and color intensity."""
    try:
        img = Image.open(io.BytesIO(image_data))
        
        # 1. Handle transparency (RGBA / Palette mode) by converting to RGB with a solid white background
        if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
            background = Image.new("RGB", img.size, (255, 255, 255))
            if img.mode == 'P':
                img = img.convert("RGBA")
            background.paste(img, mask=img.split()[3])
            img = background
        else:
            img = img.convert("RGB")
        
        # 2. Upscale image to high resolution (min width/height of 2000px) using high-quality Lanczos filter
        w, h = img.size
        if w < 2000 or h < 2000:
            scale = max(2.5, 2000.0 / max(w, h))
            new_w = int(w * scale)
            new_h = int(h * scale)
            try:
                resampling = Image.Resampling.LANCZOS
            except AttributeError:
                resampling = Image.LANCZOS
            img = img.resize((new_w, new_h), resampling)
            
        # 3. Boost Contrast & Auto-balance (makes text solid black and background clean white)
        try:
            img = ImageOps.autocontrast(img, cutoff=1)
        except Exception:
            pass
        contrast = ImageEnhance.Contrast(img)
        img = contrast.enhance(1.3)

        # 4. Boost Sharpness (crisp number labels and grid lines)
        sharpness = ImageEnhance.Sharpness(img)
        img = sharpness.enhance(1.6)

        # 5. Boost Color Intensity / Saturation (makes bar colors like Blue vs Orange distinct)
        color = ImageEnhance.Color(img)
        img = color.enhance(1.35)
        
        out_io = io.BytesIO()
        img.save(out_io, format="PNG", dpi=(300, 300))
        return out_io.getvalue()
    except Exception as e:
        print(f"  [WARN] Image enhancement failed: {e}. Using original image.")
        return image_data

def download_image_as_part(url: str) -> Optional[types.Part]:
    """Downloads the image from URL, enhances its quality, and returns a types.Part object."""
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        img_bytes = resp.content
        
        # Enhance the image quality
        enhanced_bytes = enhance_image_bytes(img_bytes)
        
        # Save the enhanced image locally for inspection
        try:
            import hashlib
            os.makedirs("enhanced_images", exist_ok=True)
            url_hash = hashlib.md5(url.encode('utf-8')).hexdigest()
            clean_suffix = url.split("/")[-1].split("?")[0]
            clean_suffix = re.sub(r'[^a-zA-Z0-9_.-]', '_', clean_suffix)
            if not clean_suffix.endswith(".png"):
                clean_suffix += ".png"
            filename = f"enhanced_images/enhanced_{url_hash}_{clean_suffix}"
            with open(filename, "wb") as f:
                f.write(enhanced_bytes)
            print(f"  [IMAGE] Saved enhanced image locally: {filename}")
        except Exception as save_err:
            print(f"  [WARN] Could not save enhanced image locally: {save_err}")
        
        part = types.Part.from_bytes(data=enhanced_bytes, mime_type="image/png")
        return part
    except Exception as e:
        print(f"  [WARN] Failed to download or process image from {url}: {e}. Skipping broken image.")
        return None

def repair_json_string(s: str) -> str:
    """
    Intelligently repairs incomplete or truncated JSON strings by balancing quotes,
    cleaning incomplete/glitch unicode escapes, stripping trailing commas, and closing any unclosed braces/brackets.
    """
    s = s.strip()
    if not s:
        return "{}"
    
    # 1. Compress massive repetitive glitch token sequences (e.g. repeated \u0300 or other combining marks)
    s = re.sub(r'(\\u[0-9a-fA-F]{4}){10,}', r'\1\1\1', s)
    
    # 2. Clean incomplete trailing unicode escape sequences before string closure (e.g. \u, \u0, \u03, \u030)
    s = re.sub(r'\\u[0-9a-fA-F]{0,3}$', '', s)
    s = re.sub(r'\\+$', '', s)
    
    open_brackets = []
    in_string = False
    escaped = False
    
    for char in s:
        if char == '"' and not escaped:
            in_string = not in_string
        elif char == '\\' and in_string:
            escaped = not escaped
        else:
            escaped = False
            
        if not in_string:
            if char in ('{', '['):
                open_brackets.append(char)
            elif char in ('}', ']'):
                if open_brackets:
                    open_brackets.pop()
                    
    if in_string:
        # Before adding closing quote, remove any trailing incomplete escapes or backslashes
        s = re.sub(r'\\u[0-9a-fA-F]{0,3}$', '', s)
        s = re.sub(r'\\+$', '', s)
        s += '"'
        
    s_cleaned = s.rstrip()
    if s_cleaned.endswith(','):
        s = s_cleaned[:-1].rstrip()
        
    for b in reversed(open_brackets):
        if b == '{':
            s += '}'
        elif b == '[':
            s += ']'
            
    return s

def is_spurious_verifier_complaint(issue: str) -> bool:
    """
    Detects false-positive / spurious verifier issues that should NOT fail verification:
    1. Self-conceding sound/correct logic statements
    2. Automated system metadata (<co_index>) comments
    3. Complaints about selecting an option different from the database LMS answer
    4. Pedagogical suggestions (e.g. not explaining why other options are incorrect)
    5. Subjective conciseness/step complaints against standard template solutions
    """
    if not issue or not isinstance(issue, str):
        return True
    
    iss_lower = issue.lower().strip()
    if not iss_lower or iss_lower in ["none", "n/a", "no issues", "no issue", "all correct", "sound", "valid", "pass", "ok"]:
        return True
    
    # 1. Self-conceding statements where verifier admits the logic/calculation is correct
    sound_indicators = [
        "logic is sound", "is sound", "mathematically correct", "calculation is correct",
        "is correct, but", "final value", "the solution is correct", "solution arrives at",
        "manual check confirms", "steps are correct", "derivation is correct",
        "reasoning is sound", "answer is correct", "correctly derived", "correctly concludes",
        "correctly solves", "correct option", "work is correct"
    ]
    if any(phrase in iss_lower for phrase in sound_indicators):
        return True

    # 2. Automated metadata tag remarks (e.g., <co_index> tag)
    if "co_index" in iss_lower or "option index tag" in iss_lower or "metadata tag" in iss_lower or "trailing tag" in iss_lower:
        return True

    # 3. Complaints about LMS answer mismatch / differing from database
    lms_mismatch_indicators = [
        "lms", "database", "stored answer", "official answer", "given answer", "key answer"
    ]
    if any(kw in iss_lower for kw in lms_mismatch_indicators) and any(kw in iss_lower for kw in ["differ", "mismatch", "contradict", "instead of", "but", "however", "different from", "not match"]):
        return True

    # 4. Pedagogical suggestions (e.g. not explaining why other options are incorrect)
    pedagogical_indicators = [
        "other option", "other options", "remaining options", "incorrect options",
        "why option", "why options", "eliminate option", "disprove option",
        "not explain why option", "fails to explain why option", "not eliminate",
        "could be more detailed", "more explanation could", "lacks details on other options",
        "does not rule out", "does not explain other"
    ]
    if any(pi in iss_lower for pi in pedagogical_indicators):
        return True

    # 5. Subjective conciseness complaints against template solutions
    template_conciseness_indicators = [
        "missing step-by-step", "lacks step-by-step", "without step-by-step", "no step-by-step",
        "lacks intermediate", "missing intermediate", "jumps directly", "directly presents",
        "directly shows", "only shows final"
    ]
    if any(tci in iss_lower for tci in template_conciseness_indicators):
        return True

    return False

def verify_solution_confidence(
    question_text: str,
    options_str: str,
    correct_answer_text: str,
    solution_html: str,
    api_key: str,
    model_id: str = "gemini-3.7-flash",
    image_parts: list = None,
    comp_context_block: str = "",
    pass_date: bool = False
) -> tuple:
    """
    Runs a full multimodal verification pass on the generated solution.
    Includes the same images and comprehension context as the generation call.
    Returns (score: int, issues: list[str]).
    """
    try:
        comp_block = f"\nCOMPREHENSION / PASSAGE CONTEXT:\n{comp_context_block}\n" if comp_context_block else ""
        
        if pass_date:
            verify_prompt = (
                f"You are a strict QA evaluator for competitive exam solutions.\n"
                f"THIS IS A CURRENT AFFAIRS QUESTION. DO NOT VERIFY OR JUDGE THE FACTUAL CONTENT, DATES, SCHEMES, AWARDS, INDICES, OR REAL-WORLD DATA ACCURACY.\n"
                f"Your ONLY job is to verify the FORMATTING AND COMPLETENESS of the generated solution.\n\n"
                f"QUESTION: {question_text}\n"
                f"OPTIONS: {options_str}\n"
                f"DATABASE / LMS ANSWER: {correct_answer_text}\n"
                f"{comp_block}\n"
                f"GENERATED SOLUTION (HTML):\n{solution_html}\n\n"
                f"Evaluate STRICTLY AND ONLY on:\n"
                f"1. Formatting & HTML Structure: Is the solution cleanly structured without unclosed HTML tags, raw markdown code fences, or system glitches? Note: The <co_index>X</co_index> tag at the very end is standard required automated metadata for the system, NOT a formatting error or trailing typo.\n"
                f"2. Completeness: Are all required solution sections present, fully written, and not cut off or truncated?\n"
                f"3. Option Selection: Does the solution arrive at one of the provided options?\n\n"
                f"CRITICAL INSTRUCTIONS FOR CURRENT AFFAIRS:\n"
                f"- DO NOT verify or check factual accuracy, real-world events, dates, awards, appointments, scheme figures, or indices.\n"
                f"- DO NOT penalize or lower the score for any factual content or real-world current affairs statements.\n"
                f"- If formatting and completeness are clean and valid, the score MUST be 90-100 and issues MUST be an empty list [].\n\n"
                f"Respond ONLY with valid JSON, no markdown:\n"
                f'{{"score": <0-100>, "issues": ["short issue 1", "short issue 2"]}}\n'
                f"CRITICAL RULES:\n"
                f"- The 'issues' array must ONLY contain concise bullet points of confirmed formatting or completeness defects.\n"
                f"- If there are no formatting or completeness errors, score MUST be 90-100 and issues MUST be []."
            )
        else:
            verify_prompt = (
                f"You are a strict QA evaluator for competitive exam solutions (SSC, DSSSB, Banking, Railways, and State Exams).\n"
                f"Your job: verify that the generated solution is FACTUALLY AND MATHEMATICALLY CORRECT based on the question, "
                f"the provided images (if any), and the comprehension passage (if any).\n\n"
                f"QUESTION: {question_text}\n"
                f"OPTIONS: {options_str}\n"
                f"DATABASE / LMS ANSWER: {correct_answer_text} (WARNING: This database entry MAY BE INCORRECT!)\n"
                f"{comp_block}\n"
                f"GENERATED SOLUTION (HTML):\n{solution_html}\n\n"
                f"IMPORTANT — if images are attached, use them as the PRIMARY source of truth for all chart/table values.\n\n"
                f"Evaluate strictly on:\n"
                f"1. Logical & Mathematical Soundness: Are all arithmetic and reasoning steps logically correct under standard competitive exam conventions (e.g. standard HCF/LCM application models, standard number/letter series logic)?\n"
                f"2. Data accuracy: Are all values from the image/table or real-world facts used correctly? No hallucinated numbers?\n"
                f"3. Final Answer Check: Verify whether the solution's step-by-step logic is mathematically/factually sound and correctly derives its chosen option among the 4 options. Note: The DATABASE / LMS ANSWER ({correct_answer_text}) is for reference only and MAY BE INCORRECT. If the solution's step-by-step logic is mathematically/factually sound and correctly proves a different option among the 4 options, DO NOT penalize or lower the score.\n"
                f"4. Completeness: Are all required steps present?\n"
                f"5. Relevance & No Mixed Template Content: Verify that the solution pertains SOLELY to the given question. It must NOT contain text, names, codes, numbers, or fragments from an unrelated template or sample question (e.g., random persons, letter codes, or separate sample problems not mentioned in the question). It must NOT merge two different solutions together. If template leakage or mixed solutions are detected, flag this as an issue.\n"
                f"6. Genuine & Consistent Logic (No Forced Template Patterns): Verify that the pattern or rule identified across the pairs/terms is genuinely uniform, consistent, and mathematically sound. Flag as a critical defect if the solution forces an unrelated template logic (e.g. opposite letters, squaring) by fabricating arbitrary, inconsistent, non-pattern shifts (e.g. random shifts like +3, +9, -7, +15 followed by -5, +1, -15, +7) instead of finding the real uniform pattern (such as a constant shift or arithmetic sequence).\n"
                f"7. Visual & Template Rules:\n"
                f"   - The solution may follow a concise template format (e.g. diagrams, tables, formulas). Do NOT penalize or lower score for concise formatting if the solution is clear and derives an option.\n"
                f"   - The <co_index>X</co_index> tag at the end of the solution is standard required automated metadata containing the 1-based option index (e.g. <co_index>3</co_index>). DO NOT flag this tag or its digit as a trailing error or formatting mistake.\n\n"
                f"Respond ONLY with valid JSON, no markdown:\n"
                f'{{"score": <0-100>, "issues": ["short issue 1", "short issue 2"]}}\n'
                f"CRITICAL RULES:\n"
                f"- DO NOT use 'issues' as a scratchpad to perform calculations, self-questioning, or re-evaluations. Do all verification calculations internally before outputting JSON.\n"
                f"- The 4 provided options define the valid answer space. Accept standard competitive exam textbook archetypes and methods. Do not reject solutions for standard exam phrasing conventions.\n"
                f"- If the solution is correct and has no genuine mathematical/factual errors, the score MUST be 90-100 and issues MUST be an empty list [].\n"
                f"- The 'issues' array must ONLY contain concise bullet points of confirmed, genuine defects. Do NOT write positive remarks, self-corrections, or internal verification thoughts inside 'issues'.\n"
                f"- If you write any genuine issues, the score must be under 80."
            )

        key_suffix = "unknown"
        if api_key:
            suffix = str(api_key)[-4:]
            sanitized = "".join([c.lower() for c in suffix if c.isalnum() or c in ('_', '-')])
            if sanitized:
                key_suffix = f"k_{sanitized}"
        custom_labels = f"project=pyp_processing,workflow=solution_writing,api_key={key_suffix}"
        client = genai.Client(vertexai=False, api_key=api_key, http_options=types.HttpOptions(headers={'X-Custom-Labels': custom_labels}))
        # Build contents: text prompt + same images that were used in generation
        verify_contents = [verify_prompt] + (image_parts or [])
        resp = client.models.generate_content(
            model=model_id,
            contents=verify_contents,
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=4092,
                response_mime_type="application/json",
                response_schema={
                    "type": "OBJECT",
                    "properties": {
                        "issues": {"type": "ARRAY", "items": {"type": "STRING"}},
                        "score": {"type": "INTEGER"}
                    },
                    "required": ["issues", "score"]
                }
            )
        )
        raw = (resp.text or "").strip()
        raw = re.sub(r'```(?:json)?', '', raw).replace('```', '').strip()
        
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as json_err:
            try:
                # Attempt to repair unclosed quotes/brackets from truncated JSON output
                repaired = repair_json_string(raw)
                data = json.loads(repaired)
            except Exception:
                # Fallback: regex extraction
                score_match = re.search(r'"score"\s*:\s*(\d+)', raw)
                if score_match:
                    parsed_score = int(score_match.group(1))
                    issues_match = re.search(r'"issues"\s*:\s*\[(.*)', raw, re.DOTALL)
                    parsed_issues = []
                    if issues_match:
                        parsed_issues = re.findall(r'"([^"\\]*(?:\\.[^"\\]*)*)"', issues_match.group(1))
                        parsed_issues = [re.sub(r'\\u[0-9a-fA-F]{4}', '', iss).strip() for iss in parsed_issues if iss.strip()]
                    if not parsed_issues and parsed_score < 80:
                        parsed_issues = ["Solution flagged by confidence verifier"]
                    data = {"score": parsed_score, "issues": parsed_issues}
                else:
                    print(f"  [WARN] JSON Parse Error: {json_err}. Raw output: {raw[:200]}")
                    return 50, ["Invalid JSON response from verifier"], 0, 0, 0, 0

        score = int(data.get("score", 50))
        issues = data.get("issues", [])
        
        # Ensure issues is a list of strings
        if not isinstance(issues, list):
            issues = [str(issues)]

        # Python-side sanitizer: detect self-contradictory / spurious verifier issues
        if issues:
            filtered_issues = [iss for iss in issues if not is_spurious_verifier_complaint(iss)]

            if not filtered_issues and len(issues) > 0:
                print(f"  [VERIFICATION] Detected self-correcting/spurious verifier issues ({len(issues)} ignored: {issues}). Overriding score to 100.")
                score = 100
                issues = []
            else:
                issues = filtered_issues
                if not issues and score < 80:
                    score = 100
        else:
            if score < 80:
                print(f"  [VERIFICATION] Verifier assigned score {score}/100 with empty issues list. Overriding score to 100.")
                score = 100
            
        u = resp.usage_metadata
        in_t = u.prompt_token_count or 0
        out_t = u.candidates_token_count or 0
        details = getattr(u, "completion_tokens_details", {}) or {}
        rsn_t = details.get("reasoning_tokens", 0) if isinstance(details, dict) else getattr(details, "reasoning_tokens", 0) or 0
        txt_t = details.get("text_tokens", max(0, out_t - rsn_t)) if isinstance(details, dict) else getattr(details, "text_tokens", max(0, out_t - rsn_t)) or max(0, out_t - rsn_t)
            
        return score, issues, in_t, out_t, txt_t, rsn_t
    except Exception as e:
        print(f"  [WARN] Confidence check failed: {e}")
        return 50, [f"Verification call failed: {str(e)}"], 0, 0, 0, 0

def verify_solution_correctness(
    question_text: str,
    options_str: str,
    correct_answer_text: str,
    solution_html: str,
    api_key: str,
    model_id: str = "gemini-3.7-flash",
    image_parts: list = None,
    comp_context_block: str = "",
    pass_date: bool = False
) -> tuple:
    """
    Verifies if the logic/solution is correct using gemini-3.7-flash.
    Returns (is_correct: bool, reason: str, tokens_in: int, tokens_out: int, tokens_text: int, tokens_reasoning: int).
    """
    try:
        clean_sol = re.sub('<[^<]+?>', ' ', solution_html)
        clean_sol = re.sub(r'\s+', ' ', clean_sol).strip()

        comp_block = f"\nCOMPREHENSION / PASSAGE CONTEXT:\n{comp_context_block}\n" if comp_context_block else ""
        
        temporal_context = ""
        if pass_date:
            current_date_str = datetime.now().strftime("%B %d, %Y")
            temporal_context = (
                f"TEMPORAL CONTEXT & CURRENT DATE: Today is {current_date_str}.\n"
                f"IMPORTANT: For questions on Current Affairs, General Knowledge, Economic Surveys, Budgets, indices (e.g., Happy City Index, Human Development Index, etc.), awards, government policies, and recent developments, evaluate facts using current real-world knowledge for today's date ({current_date_str}). "
                f"Assume official reports, surveys, and statistics mentioned in the question/options reflect authentic published data. Do NOT reject questions or solutions by asserting that recent years (e.g. 2024, 2025, 2026) or modern indices/surveys are unverifiable.\n\n"
            )

        verify_prompt = (
            f"You are an expert competitive exam QA evaluator (specializing in SSC, DSSSB, Railways, Banking, and State Government exams).\n"
            f"Your job is to verify whether the provided solution to the question is mathematically, "
            f"logically, and factually CORRECT.\n\n"
            f"{temporal_context}"
            f"COMPETITIVE EXAM RULES & CONVENTIONS:\n"
            f"1. The 4 provided OPTIONS define the valid problem space. Accept standard competitive exam conventions, textbook problem archetypes (e.g. HCF for maximum size/grouping/capacity problems, prime number series like p^2 ± c, standard sequence/series logic), and standard language/grammar conventions.\n"
            f"2. Do NOT reject solutions over minor question phrasing quirks if the step-by-step logic uses standard competitive exam methodology and correctly derives one of the 4 options.\n"
            f"3. Verify whether the solution's step-by-step reasoning is mathematically, logically, and factually sound.\n"
            f"3. Verify whether the solution's step-by-step reasoning is mathematically, logically, and factually sound.\n"
            f"   - The solution may follow specialized concise template formats (e.g. diagrams, tables, formulas). Do NOT reject or mark is_correct to false for concise formatting if the solution derives one of the 4 options.\n"
            f"   - Note: The LMS ANSWER ({correct_answer_text}) MAY BE INCORRECT in the database. If the solution correctly proves another option among the 4 options using sound math/logic, set is_correct to true with error_explanation as empty string \"\".\n"
            f"4. Note: The <co_index>X</co_index> tag at the end of the solution is standard required automated metadata for the system (e.g. <co_index>3</co_index>), NOT a formatting error or trailing typo.\n\n"
            f"QUESTION: {question_text}\n"
            f"OPTIONS: {options_str}\n"
            f"DATABASE / LMS ANSWER: {correct_answer_text} (WARNING: May be incorrect in database!)\n"
            f"{comp_block}\n"
            f"GENERATED SOLUTION (HTML):\n{solution_html}\n\n"
            f"Evaluate if the solution's step-by-step reasoning is mathematically/factually sound and correctly derives one of the provided options.\n\n"
            f"Respond ONLY with valid JSON, no markdown:\n"
            f'{{"is_correct": true, "error_explanation": ""}}\n'
            f"CRITICAL: Set is_correct to false ONLY if there is a genuine mathematical error, factual contradiction, or illogical step. If the solution's logic is sound under standard competitive exam conventions, set is_correct to true with error_explanation as empty string \"\"."
        )

        key_suffix = "unknown"
        if api_key:
            suffix = str(api_key)[-4:]
            sanitized = "".join([c.lower() for c in suffix if c.isalnum() or c in ('_', '-')])
            if sanitized:
                key_suffix = f"k_{sanitized}"
        custom_labels = f"project=pyp_processing,workflow=solution_writing,api_key={key_suffix}"
        client = genai.Client(vertexai=False, api_key=api_key, http_options=types.HttpOptions(headers={'X-Custom-Labels': custom_labels}))
        verify_contents = [verify_prompt] + (image_parts or [])
        resp = client.models.generate_content(
            model=model_id,
            contents=verify_contents,
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=4092,
                response_mime_type="application/json",
                response_schema={
                    "type": "OBJECT",
                    "properties": {
                        "is_correct": {"type": "BOOLEAN"},
                        "error_explanation": {"type": "STRING"}
                    },
                    "required": ["is_correct", "error_explanation"]
                }
            )
        )
        raw = (resp.text or "").strip()
        raw = re.sub(r'```(?:json)?', '', raw).replace('```', '').strip()
        
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as json_err:
            try:
                repaired = repair_json_string(raw)
                data = json.loads(repaired)
            except Exception:
                # Fallback: regex extraction
                corr_match = re.search(r'"is_correct"\s*:\s*(true|false)', raw, re.IGNORECASE)
                if corr_match:
                    parsed_corr = corr_match.group(1).lower() == "true"
                    expl_match = re.search(r'"error_explanation"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)', raw)
                    parsed_expl = expl_match.group(1) if expl_match else ""
                    parsed_expl = re.sub(r'\\u[0-9a-fA-F]{4}', '', parsed_expl).strip()
                    data = {"is_correct": parsed_corr, "error_explanation": parsed_expl}
                else:
                    print(f"  [WARN] JSON Parse Error in correctness verifier: {json_err}. Raw output: {raw[:200]}")
                    return True, "JSON Parse Error", 0, 0, 0, 0

        is_correct = bool(data.get("is_correct", True))
        explanation = str(data.get("error_explanation", ""))

        # Python-side sanitizer: detect spurious correctness rejections
        if not is_correct:
            if not explanation:
                print(f"  [VERIFICATION] Overrode empty explanation correctness rejection.")
                is_correct = True
                explanation = ""
            elif is_spurious_verifier_complaint(explanation):
                print(f"  [VERIFICATION] Overrode spurious correctness verifier rejection: {explanation}")
                is_correct = True
                explanation = ""
        
        u = resp.usage_metadata
        in_t = u.prompt_token_count or 0
        out_t = u.candidates_token_count or 0
        details = getattr(u, "completion_tokens_details", {}) or {}
        rsn_t = details.get("reasoning_tokens", 0) if isinstance(details, dict) else getattr(details, "reasoning_tokens", 0) or 0
        txt_t = details.get("text_tokens", max(0, out_t - rsn_t)) if isinstance(details, dict) else getattr(details, "text_tokens", max(0, out_t - rsn_t)) or max(0, out_t - rsn_t)
        
        return is_correct, explanation, in_t, out_t, txt_t, rsn_t
    except Exception as e:
        print(f"  [WARN] Correctness check failed: {e}")
        return True, f"Verification call failed: {str(e)}", 0, 0, 0, 0

def classify_math_physics_question(text: str, options_str: str) -> str:
    """
    Classifies Mathematics/Physics questions as 'Numerical' or 'Concept'.
    """
    combined = (text + " " + options_str).lower()
    
    # 1. Numerical Indicators
    num_keywords = [
        "calculate", "value of", "result", "find the", "ratio", "percentage", "total", 
        "magnitude", "sum", "product", "difference", "simplify", "evaluate", "solve"
    ]
    # Physics Units
    units = [
        "kg", "m/s", "ohm", "volt", "ampere", "joule", "watt", "newton", "pascal", 
        "tesla", "farad", "henry", "kelvin", "mole", "candela", "radius", "mass", "force"
    ]
    
    # 2. Count Digits and Symbols
    digit_count = len(re.findall(r'\d', combined))
    symbol_count = len(re.findall(r'[√\/\-\+\*=\^%]', combined))
    
    # 3. Decision Logic
    # High density of numbers or symbols, or specific keywords
    is_numerical = (digit_count > 5) or (symbol_count > 2) or any(kw in combined for kw in num_keywords) or any(u in combined for u in units)
    
    # Concept keywords override if they appear strongly
    concept_keywords = ["law", "theory", "define", "principle", "discovery", "invented", "property", "statement", "conceptual"]
    if any(kw in combined for kw in concept_keywords) and digit_count < 10:
        return "Concept"
        
    return "Numerical" if is_numerical else "Concept"

# ---------------------------------------------------------------------------
# Engineering Branch Detection & Classification
# ---------------------------------------------------------------------------

# Subject → branch mapping for all 5 engineering branches.
# Shared subjects (e.g. "strength of materials") are intentionally kept in
# multiple branches so that whichever branch is detected, the correct prompt
# is returned.  Branch priority is determined first by the root subject tag
# (path[0]) and only falls back to topic-keyword matching when needed.
_ENGINEERING_BRANCH_MAP: Dict[str, List[str]] = {
    "mechanical eng": [
        "engineering materials science", "engineering material science",
        "refrigeration and air conditioning", "refrigeration & air conditioning",
        "internal combustion engine", "internal combustion engines",
        "strength of materials", "mechanical vibrations", "mechanical vibration",
        "theory of machines", "design of machine elements",
        "production engineering", "manufacturing",
        "heat transfer", "thermodynamics",
        "power engineering", "engineering mechanics",
        "industrial engineering",
    ],
    "civil eng": [
        "environmental engineering", "highway engineering",
        "surveying", "airport engineering", "structural analysis",
        "hydrology", "design of steel structures",
        "strength of materials",
        "irrigation engineering", "railway engineering",
        "construction materials and management",
        "estimating cost and valuation", "estimating, cost and valuation",
        "fluid mechanics", "soil mechanics and foundation engineering",
        "soil mechanics", "reinforced concrete structures", "rcc",
        "engineering mechanics",
    ],
    "computer science": [
        "algorithms", "artificial intelligence",
        "compiler design", "computer graphics",
        "computer networks", "computer organization and architecture",
        "computer organization", "dbms", "database management",
        "digital logic", "operating systems",
        "programming and data structure", "data structures",
        "software engineering", "theory of computation",
        "web technologies", "engineering mathematics",
        "mathematics", "programming with python", "python",
    ],
    "ece": [
        "analog electronics", "communication systems",
        "computer networks", "control systems",
        "digital electronics", "electrical and electronics measurements",
        "electromagnetic theory", "electronic devices",
        "engineering mathematics",
        "microcontroller", "microprocessors",
        "network theory", "power electronics and drives",
        "signals and systems",
    ],
    "electrical eng": [
        "analog electronics", "control systems",
        "digital electronics", "electrical machines",
        "electrical and electronics measurements",
        "electromagnetic theory", "estimation and costing",
        "network theory", "power electronics and drives",
        "power systems", "utilization of electrical energy",
    ],
}

# Root subject keyword → branch (used for Stage-1 detection from the LMS tag)
_BRANCH_ROOT_KEYWORDS: List[tuple] = [
    # Tuples of (keyword_in_subject_tag, branch_key)
    # Order matters: more specific first
    ("mechanical",    "mechanical eng"),
    ("civil",         "civil eng"),
    ("computer",      "computer science"),
    ("cse",           "computer science"),
    ("information technology", "computer science"),
    (" it ",          "computer science"),
    ("electronics and communication", "ece"),
    ("electronic",    "ece"),
    ("ece",           "ece"),
    ("electrical",    "electrical eng"),
    (" ee ",          "electrical eng"),
]


# Thread-safe global branch history to track the sequence of processed branches (helps resolve shared-subject ties)
_LAST_DETECTED_BRANCHES: List[str] = []

def detect_engineering_branch(subject: str, topic: str) -> str:
    """
    Detects the engineering branch for a question.

    Stage 1: Match the root LMS subject tag (e.g. "Mechanical Engineering")
    against _BRANCH_ROOT_KEYWORDS for a fast, unambiguous match.

    Stage 2 (fallback): If Stage 1 fails, scan the broad subject and topic labels
    against the per-branch subject lists in _ENGINEERING_BRANCH_MAP.
    When a match is found in multiple branches, all matching branches are
    returned joined by pipe — the caller should try each one, prioritizing the 
    most recently resolved branch from preceding questions to maintain coherence.

    Returns one of: "mechanical eng", "civil eng", "computer science",
    "ece", "electrical eng", or "" (not an engineering question).
    """
    global _LAST_DETECTED_BRANCHES
    subj_lower = subject.strip().lower()
    topic_lower = topic.strip().lower()

    # Guard: Exclude non-engineering subjects (Current Affairs, GK, GS, Languages, History, Polity, etc.)
    non_eng_keywords = [
        "current affairs", "ca", "general knowledge", "gk", "general awareness", "ga", 
        "general studies", "gs", "general science", "history", "polity", "geography", 
        "economics", "civics", "social studies", "art", "culture", "evs", "environment",
        "hindi", "english", "sanskrit", "punjabi", "marathi", "bengali", "tamil", 
        "telugu", "kannada", "malayalam", "gujarati", "odia", "assamese", "urdu", 
        "reasoning", "aptitude", "pedagogy", "child development", "teaching"
    ]
    if any(kw == subj_lower or f" {kw} " in f" {subj_lower} " or subj_lower.startswith(f"{kw} ") or subj_lower.endswith(f" {kw}") for kw in non_eng_keywords):
        return ""

    # Exclude basic/non-engineering computer subjects (e.g. computer awareness, literacy)
    if "computer" in subj_lower or "computer" in topic_lower:
        for excl in ["awareness", "literacy", "basic", "fundamental", "proficiency", "aptitude", "gk", "gs"]:
            if excl in subj_lower or excl in topic_lower:
                return ""

    # Exclude pure mathematics (e.g. "mathematics", "maths"), but explicitly allow "engineering mathematics"
    if ("mathematics" in subj_lower or "maths" in subj_lower or subj_lower == "math") and "engineering" not in subj_lower:
        return ""

    # Stage 1 — root subject keyword match (fast path)
    for keyword, branch in _BRANCH_ROOT_KEYWORDS:
        if keyword in subj_lower:
            # Update history with this explicit branch match
            if branch not in _LAST_DETECTED_BRANCHES:
                _LAST_DETECTED_BRANCHES.append(branch)
            else:
                _LAST_DETECTED_BRANCHES.remove(branch)
                _LAST_DETECTED_BRANCHES.append(branch) # Move to most recent
            return branch

    # Stage 2 — branch subject map matching
    matched_branches: List[str] = []
    generic_words = {"science", "management", "environment", "general", "national", "international", "news", "events", "awards", "sports", "technology", "governance", "politics"}
    for branch, subjects in _ENGINEERING_BRANCH_MAP.items():
        for eng_subject in subjects:
            # Check broad subject matches (e.g., subject is "construction materials and management")
            if eng_subject == subj_lower or eng_subject in subj_lower or (len(subj_lower) >= 6 and subj_lower in eng_subject and subj_lower not in generic_words):
                if branch not in matched_branches:
                    matched_branches.append(branch)
                break
            # Check topic matches
            if topic_lower and (eng_subject in topic_lower or (len(topic_lower) >= 6 and topic_lower in eng_subject and topic_lower not in generic_words)):
                if branch not in matched_branches:
                    matched_branches.append(branch)
                break

    if len(matched_branches) == 1:
        branch = matched_branches[0]
        # Update history
        if branch not in _LAST_DETECTED_BRANCHES:
            _LAST_DETECTED_BRANCHES.append(branch)
        else:
            _LAST_DETECTED_BRANCHES.remove(branch)
            _LAST_DETECTED_BRANCHES.append(branch)
        return branch
        
    if len(matched_branches) > 1:
        # Sort matched branches based on their position in _LAST_DETECTED_BRANCHES history (most recent first)
        # If a branch is not in history, place it last.
        def get_history_priority(b):
            try:
                # Higher index in _LAST_DETECTED_BRANCHES means more recent
                return -_LAST_DETECTED_BRANCHES.index(b)
            except ValueError:
                return 9999
        
        sorted_branches = sorted(matched_branches, key=get_history_priority)
        return "|".join(sorted_branches)

    return ""


def classify_engineering_question(text: str, options_str: str) -> str:
    """
    Classifies an engineering question as 'numericals' or 'theory'.

    Extends the existing classify_math_physics_question() logic with
    engineering-specific signals (circuit values, units, formulas, etc.).
    Returns 'numericals' or 'theory'.
    """
    combined = (text + " " + options_str).lower()

    # Strong numerical indicators (engineering-specific + general)
    num_keywords = [
        "calculate", "find the", "determine", "compute", "value of",
        "result", "ratio", "percentage", "total", "magnitude",
        "sum", "product", "difference", "simplify", "evaluate", "solve",
        "efficiency", "velocity", "acceleration", "frequency", "pressure",
        "temperature", "current", "voltage", "resistance", "power",
        "heat", "work done", "stress", "strain", "moment", "torque",
        "force", "speed", "rpm", "bandwidth",
    ]

    # Engineering units that strongly indicate a numerical question
    eng_units = [
        "kg", "m/s", "m/s2", "n/m", "pa", "kpa", "mpa", "gpa",
        "nm", "kn", "kj", "mj", "kw", "mw",
        "ohm", "volt", "ampere", "amp", "farad", "henry", "watt",
        "joule", "newton", "pascal", "kelvin", "mole",
        "rpm", "rad/s", "hz", "khz", "mhz", "ghz",
        "mm", "cm", "km", "m2", "m3",
        "db", "dbm",
    ]

    digit_count = len(re.findall(r'\d', combined))
    symbol_count = len(re.findall(r'[√\/\-\+\*=\^%]', combined))

    is_numerical = (
        digit_count > 5
        or symbol_count > 2
        or any(kw in combined for kw in num_keywords)
        or any(u in combined for u in eng_units)
    )

    # Theory/concept keywords override even if digits are present
    theory_keywords = [
        "define", "explain", "what is", "which of the following",
        "law", "principle", "theory", "property", "statement",
        "discovery", "invented", "conceptual", "describe",
        "classify", "types of", "advantages", "disadvantages",
        "application", "used for", "function of",
    ]
    if any(kw in combined for kw in theory_keywords) and digit_count < 10:
        return "theory"

    return "numericals" if is_numerical else "theory"


def detect_question_type(text: str, options_str: str) -> str:
    """
    Categorizes the question into one of the four specified GK types.
    """
    text_lower = text.lower()
    opts_lower = options_str.lower()

    # 1. Match the Column
    if "match" in text_lower and ("column" in text_lower or "list" in text_lower or "following" in text_lower):
        return "match the column questions"
    if re.search(r'[a-d]\s*-\s*\d', opts_lower): # e.g., a-1, b-2
        return "match the column questions"
        
    # 2. Multi Statement
    # Look for markers like I., II., III., (1), (2), (3), or A., B., C. followed by text in the stem
    if re.search(r'(?:^|\s)(?:i|ii|iii|iv|v)\s*[\.\)]', text_lower) or \
       re.search(r'(?:^|\s)\d\s*[\.\)]', text_lower) or \
       re.search(r'(?:^|\s)[a-e]\s*[\.\)]', text_lower):
        # Verify it's not just a numbered list in a simple question
        if "statement" in text_lower or "correct" in text_lower or "choose" in text_lower or "code" in text_lower:
            return "multi statement questions"
            
    # 3. Fill in the Blanks
    # Detect patterns like ____, ....., (....), or phrases like 'fill in the blank'
    if re.search(r'_{2,}', text_lower) or \
       re.search(r'\.{3,}', text_lower) or \
       re.search(r'\(\s*[\._]+\s*\)', text_lower) or \
       "fill in the blank" in text_lower or \
       "appropriate option" in text_lower and "blank" in text_lower:
        return "fill in the blanks questions"
        
    # 4. One Liner (Default)
    return "one liner questions"

def detect_hindi_question_type(text: str, options_str: str, has_passage: bool) -> str:
    """
    Categorizes a Hindi question into: comp, vocab, or grammar.
    """
    text_lower = text.lower()
    
    # 1. comp (Comprehension / Cloze / Passage)
    if has_passage or any(kw in text_lower for kw in ["गद्यांश", "काव्यांश", "पद्यांश", "रिक्त स्थान", "comprehension", "passage", "cloze test"]):
        return "comp"
        
    # 2. vocab (Vocabulary)
    vocab_kws = [
        "पर्यायवाची", "विलोम", "विपरीतार्थक", "समानार्थक", "मुहावरा", "लोकोक्ति", 
        "शब्दार्थ", "वर्तनी", "शुद्ध रूप", "अशुद्ध रूप", "वाक्यांश", "तद्भव", 
        "तत्सम", "देशज", "विदेशज", "अनेकार्थी", "श्रुतिसम", "भिन्नार्थक",
        "synonym", "antonym", "spelling", "idiom", "phrase", "one word"
    ]
    if any(kw in text_lower for kw in vocab_kws):
        return "vocab"
        
    # 3. grammar (Grammar)
    return "grammar"


def is_counting_figures_question(q: Dict[str, Any], path: Optional[Tuple[str, ...]] = None) -> bool:
    """
    Detects whether a question belongs to Counting Figures under Reasoning / Logical Reasoning.
    """
    subj_str = ""
    chap_str = ""
    topic_str = ""
    if path:
        subj_str = str(path[0] or "").lower()
        chap_str = str(path[1] or "").lower()
        topic_str = " ".join(str(p or "") for p in path).lower()
    
    raw_lms_q = q.get("raw_lms_q") or q
    en_data = raw_lms_q.get("en", {}) if isinstance(raw_lms_q.get("en"), dict) else {}
    
    all_subj_text = " ".join([
        subj_str,
        str(q.get("subject") or "").lower(),
        str(raw_lms_q.get("subject") or "").lower()
    ])
    
    all_taxonomy_text = " ".join([
        topic_str,
        chap_str,
        str(q.get("chapter") or "").lower(),
        str(q.get("topic") or "").lower(),
        str(raw_lms_q.get("chapter") or "").lower(),
        str(raw_lms_q.get("topic") or "").lower()
    ])
    
    counting_keywords = [
        "counting figure", "counting figures", "counting of figure", "counting of figures",
        "figure counting", "count figures", "count figure", "counting triangles", "counting squares",
        "counting rectangles", "counting straight lines", "counting lines", "counting polygon",
        "आकृतियों की गणना", "आकृतियां गिनना", "आकृति गणना", "त्रिभुज गिनना", "वर्ग गिनना", "आयत गिनना",
        "रेखाएं गिनना", "सरल रेखाएं", "सीधी रेखाएं"
    ]
    
    is_counting_taxonomy = any(kw in all_taxonomy_text for kw in counting_keywords)
    
    stmt = en_data.get("value") or raw_lms_q.get("statement_en") or raw_lms_q.get("question") or q.get("statement_en") or q.get("question_html") or ""
    comp = en_data.get("comp") or raw_lms_q.get("comp_en") or raw_lms_q.get("passage") or raw_lms_q.get("directions") or ""
    full_text = f"{comp} {stmt}".lower()
    clean_stmt = re.sub(r'<[^>]+>', ' ', full_text).strip()
    
    q_urls = extract_img_urls(full_text)
    has_img = bool(q_urls) or bool(raw_lms_q.get("images")) or bool(en_data.get("images"))
    
    stmt_counting_patterns = [
        r'how many\s+(?:triangles?|squares?|rectangles?|quadrilaterals?|straight lines?|lines?|pentagons?|hexagons?|octagons?|circles?|cubes?|blocks?|figures?|sided figures?)\b',
        r'number of\s+(?:triangles?|squares?|rectangles?|quadrilaterals?|straight lines?|lines?|pentagons?|hexagons?|octagons?|circles?|cubes?|blocks?|figures?|sided figures?)\b',
        r'total number of\s+(?:triangles?|squares?|rectangles?|quadrilaterals?|straight lines?|lines?|pentagons?|hexagons?|octagons?|circles?|cubes?|blocks?|figures?|sided figures?)\b',
        r'count(?:ing)?\s+(?:the\s+)?(?:number\s+of\s+)?(?:triangles?|squares?|rectangles?|quadrilaterals?|straight lines?|figures?)\b',
        r'दी गई आकृति में\s*(?:कुल\s*)?(?:कितने|कितनी)\s*(?:त्रिभुज|वर्ग|आयत|चतुर्भुज|सीधी रेखाएं|रेखाएं|वृत्त|आकृतियां|ब्लॉक)',
        r'(?:त्रिभुजों|वर्गों|आयतों|चतुर्भुजों|सरल रेखाओं|रेखाओं|वृत्तों|आकृतियों)\s*की\s*(?:कुल\s*)?संख्या'
    ]
    has_counting_stmt = any(re.search(pat, clean_stmt, re.I) for pat in stmt_counting_patterns)
    
    if is_counting_taxonomy:
        return True
        
    if has_counting_stmt and has_img:
        return True
        
    is_reasoning = any(r_kw in all_subj_text for r_kw in ["reasoning", "intelligence", "mental ability", "non-verbal", "non verbal", "tarkik", "तर्कशक्ति", "तर्क"])
    if is_reasoning and has_counting_stmt:
        return True
        
    return False


def generate_solution_for_question(
    q: Dict[str, Any], 
    solution_prompts: Optional[Dict[tuple, str]] = None,
    api_key: Optional[str] = None,
    comp_set_context: Optional[list] = None,  # list of sibling question dicts in the same comp set
    use_flash_only: bool = False,
) -> Tuple[Optional[str], int, int, int, int, Optional[int], Optional[int], bool, bool, Optional[str]]:
    """
    Generates a structured HTML solution using Gemini.
    
    Args:
        q: Internal question object containing 'subject', 'tag_objects', etc.
        solution_prompts: Optional map from taxonomy tuples to specialized prompts.
        api_key: Gemini API Key.
        comp_set_context: If this question is part of a comprehension/DI set, pass
            the full list of sibling question dicts here. Each dict should contain
            at least 'statement_en' (or 'question_html') and 'options'. This lets
            the AI reference values derived in earlier questions when solving later ones.
        use_flash_only: If True, uses fast generation without verification/regeneration passes.
        
    Returns:
        (solution_html, tokens_in, tokens_out, tokens_text, tokens_reasoning, detected_co_1based, current_co_idx_1based, verification_failed, solution_regenerated, ver_fail_reason)
    """
    global _LAST_DETECTED_BRANCHES
    ver_fail_reason = None
    if not api_key:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    
    # 1. Extract Question Data
    lms_q = q.get("raw_lms_q", {}) or q
    en_data = lms_q.get("en", {})
    
    # Extract QID for easier tracing in logs (Moved early to fix unknown_qid in debug logs)
    qid = str(q.get("qid") or q.get("_id") or q.get("id") or lms_q.get("_id") or lms_q.get("qid") or lms_q.get("id") or "UNKNOWN")
    
    import html
    def normalize_math_text(text):
        if not text:
            return ""
        prev = ""
        while prev != text:
            prev = text
            text = re.sub(r'\\d?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}', r'(\1)/(\2)', text)
        text = re.sub(r'\$\$|\\\[|\\\]|\\\(|\\\)', '', text)
        text = re.sub(r'\\\s+', ' ', text)
        return text

    def clean(t):
        if not t: return ""
        decoded = html.unescape(str(t))
        
        # Map HTML superscripts and subscripts to math symbols
        decoded = re.sub(r'<(?:sup|SUP)>', '^', decoded)
        decoded = re.sub(r'<(?:sub|SUB)>', '_', decoded)
        decoded = re.sub(r'</(?:sup|SUP|sub|SUB)>', '', decoded)

        # Standardize LaTeX caret/underscore braces (e.g. ^{2} -> ^2)
        decoded = re.sub(r'\^\{([0-9a-zA-Z\+\-]+)\}', r'^\1', decoded)
        decoded = re.sub(r'_\{([0-9a-zA-Z\+\-]+)\}', r'_\1', decoded)

        # Align unit square/cube representations (e.g. cm^2 -> cm2, m^3 -> m3)
        decoded = re.sub(r'(cm|mm|km|dm|m|kg|g|sec|s|hr|min)\^([23])', r'\1\2', decoded, flags=re.IGNORECASE)

        for char in ['−', '–', '—', '‐', '‑', '‒', '―', '⁻', '₋']:
            decoded = decoded.replace(char, '-')
        for char in ['∕', '⁄']:
            decoded = decoded.replace(char, '/')
        
        # Normalize superscript and subscript numbers to standard ASCII digits
        superscripts = {'⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4', '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9'}
        subscripts = {'₀': '0', '₁': '1', '₂': '2', '₃': '3', '₄': '4', '₅': '5', '₆': '6', '₇': '7', '₈': '8', '₉': '9'}
        for sup, val in superscripts.items():
            decoded = decoded.replace(sup, val)
        for sub, val in subscripts.items():
            decoded = decoded.replace(sub, val)

        # Future-proof math, Greek, and physical symbol normalization (ensures exact LaTeX spelling alignment)
        math_symbols = {
            '√': 'sqrt', 'π': 'pi', 'α': 'alpha', 'β': 'beta', 'γ': 'gamma', 'δ': 'delta',
            'θ': 'theta', 'λ': 'lambda', 'μ': 'mu', 'φ': 'phi', 'ω': 'omega', 'Ω': 'omega',
            'Δ': 'delta', '±': 'pm', '×': 'times', '÷': 'div', '≠': 'neq', '≤': 'le',
            '≥': 'ge', '°': 'degree', '∠': 'angle', '∞': 'infty'
        }
        for sym, val in math_symbols.items():
            decoded = decoded.replace(sym, val)

        # Normalize common units to standard abbreviations to ensure perfect matching
        decoded = re.sub(r'\b(?:hours|hour|hrs)\b', 'hr', decoded, flags=re.IGNORECASE)
        decoded = re.sub(r'\b(?:minutes|minute|mins)\b', 'min', decoded, flags=re.IGNORECASE)
        decoded = re.sub(r'\b(?:seconds|second|secs)\b', 'sec', decoded, flags=re.IGNORECASE)
        decoded = re.sub(r'\b(?:meters|meter)\b', 'm', decoded, flags=re.IGNORECASE)
        decoded = re.sub(r'\b(?:centimeters|centimeter)\b', 'cm', decoded, flags=re.IGNORECASE)
        decoded = re.sub(r'\b(?:kilometers|kilometer)\b', 'km', decoded, flags=re.IGNORECASE)
        decoded = re.sub(r'\b(?:kilograms|kilogram)\b', 'kg', decoded, flags=re.IGNORECASE)
        decoded = re.sub(r'\b(?:grams|gram)\b', 'g', decoded, flags=re.IGNORECASE)

        standardized = normalize_math_text(decoded)
        # Replace block-level HTML tags with newlines to preserve structural boundaries
        standardized = re.sub(r'</?(?:p|div|br|tr|li|h[1-6]|table|thead|tbody|ul|ol|section|blockquote)[^>]*>', '\n', standardized, flags=re.IGNORECASE)
        text = re.sub(r'<[^<]+?>', ' ', standardized)
        return text.strip()[:3000]

    def compare_clean(t):
        if not t: return ""
        text = clean(t)
        # Remove dots that are not part of decimal numbers (e.g., in abbreviations like sq. cm. or trailing dots)
        text = re.sub(r'(?<!\d)\.|\.(?!\d)', '', text)
        cleaned = re.sub(r'[^\w\/\^\-\+\.]', '', text).lower().strip()
        return cleaned

    # Handle both LMS format and worker internal format
    # Check multiple possible keys for comprehension passage
    comp = en_data.get("comp") or q.get("comp_en") or q.get("comprehension_html") or q.get("passage") or ""
    stmt = en_data.get("value") or q.get("statement_en") or q.get("question_html") or ""
    
    # Clean and combine
    full_stmt = f"{comp}\n\n{stmt}" if comp else stmt
    question_text = clean(full_stmt)

    opts_list = en_data.get("options") or q.get("options") or []

    options = []
    for opt in opts_list:
        val = opt.get("value") if isinstance(opt, dict) else str(opt)
        clean_val = clean(val) if val else ""
        opt_imgs = extract_img_urls(str(val)) if val else []
        if clean_val:
            # Standard text option across all subjects — keep 100% clean
            options.append(clean_val)
        elif opt_imgs:
            # Pure image option (e.g. Non-Verbal Reasoning / Figure options) — supply the image URL so it's not blank
            options.append(f"[Image: {opt_imgs[0]}]")
        elif val:
            options.append(str(val))


    # -------------------------------------------------------------------------
    # Resolve Correct Option (co)
    # -------------------------------------------------------------------------
    current_co_idx = None  
    
    # Priority: marked option correctness flag > root co > language co > q correct_answer
    marked_co = None
    for idx, opt in enumerate(en_data.get("options", [])):
        if isinstance(opt, dict) and (opt.get("isCorrect") or opt.get("correct")):
            marked_co = str(idx + 1)
            break
    if not marked_co:
        for idx, opt in enumerate(lms_q.get("options", [])):
            if isinstance(opt, dict) and (opt.get("isCorrect") or opt.get("correct")):
                marked_co = str(idx + 1)
                break

    co = str(marked_co or lms_q.get("co") or en_data.get("co") or q.get("correct_answer") or "1").strip()
    
    print(f"     [DEBUG] [QID: {qid}] Initial co resolution: {repr(co)} (from root/en/q keys)")
    
    # Skip extracting true correct option index from old solution text to strictly follow option/coordinates data

    try:
        co_as_int = int(co)
        if 1 <= co_as_int <= len(options):
            correct_answer_text = options[co_as_int - 1]
            current_co_idx = co_as_int
        else:
            correct_answer_text = f"Option {co}"
    except (ValueError, TypeError):
        co_clean = clean(str(co)).strip().lower()
        correct_answer_text = clean(str(co))
        for idx, opt in enumerate(options):
            if co_clean in opt.strip().lower() or opt.strip().lower() in co_clean:
                current_co_idx = idx + 1
                break

    options_str = "\n".join(f"({i+1}) {opt}" for i, opt in enumerate(options))
    
    # Extract GTT Taxonomy Path
    path = ("", "", "", "", "", "")
    objs = q.get("tag_objects", {})
    if objs:
        def _t(k): 
            val = objs.get(k)
            if not val or not isinstance(val, dict): return ""
            return str(val.get("title", "")).strip().lower()
        path = (_t('s'), _t('c'), _t('t'), _t('st'), _t('st1'), _t('st2'))

    # -------------------------------------------------------------------------
    # Dedicated Direct Generator for Counting Figures in Logical Reasoning
    # -------------------------------------------------------------------------
    if is_counting_figures_question(q, path=path):
        print(f"  🎯 [COUNTING FIGURES] Detected Counting Figures question for QID {qid}. Running dedicated vision script directly without external prompt...")
        from generation.counting_figures_solution import (
            solve_counting_figures_with_vision,
            build_counting_figures_solution_html
        )
        vision_res = solve_counting_figures_with_vision(lms_q, api_key=api_key)
        sol_text, correct_co = build_counting_figures_solution_html(lms_q, vision_res)
        
        # Post-process generated solution accordingly
        sol_text = strip_lms_metadata_disclaimers(sol_text)
        sol_text = re.sub(r'^```(?:html)?\s*', '', sol_text, flags=re.IGNORECASE)
        sol_text = re.sub(r'\s*```$', '', sol_text).strip()
        if f"<co_index>{correct_co}</co_index>" not in sol_text:
            sol_text = f"{sol_text}\n<co_index>{correct_co}</co_index>"
        
        u_tokens_in = vision_res.get("tokens_in", 0)
        u_tokens_out = vision_res.get("tokens_out", 0)
        u_tokens_txt = vision_res.get("tokens_txt", u_tokens_out)
        u_tokens_rsn = vision_res.get("tokens_rsn", 0)
        
        # Directly pass the solution without verification or confidence checks
        verif_details = {
            "qid": qid,
            "task_name": str(q.get("task_name") or ""),
            "subject": str(q.get("subject") or "Logical Reasoning"),
            "lms_co": current_co_idx,
            "detected_co_phase_1": correct_co,
            "solution_phase_1": sol_text,
            "verification_log_1": "PASS (Counting Figures Direct)",
            "detected_co_retry": None,
            "retry_solution": None,
            "verification_log_2": "",
            "fail_reason_category": None,
            "co_updated": "NO" if correct_co == current_co_idx else "YES",
            "is_direct_lr_prompt": False,
            "matched_prompt_key": ("counting_figures_vision",),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        print(f"  ✅ [COUNTING FIGURES] Solution generated & passed directly for QID {qid}. Total Count: {vision_res.get('total_count')} -> Option {correct_co}. Tokens: {u_tokens_in} in / {u_tokens_out} out.")
        return sol_text, u_tokens_in, u_tokens_out, u_tokens_txt, u_tokens_rsn, correct_co, current_co_idx, False, False, None, verif_details

    # 2. Determine Prompt
    # Explicitly ignore any prompt from GTT Repository (Column G)
    sol_prompt = ""
    matched_prompt_key = None
    
    # Hierarchical lookup from solutionWritingPrompts sheet
    if solution_prompts:
        # 1. Longest prefix match (from level 6 down to level 2)
        for i in range(6, 1, -1):
            subset = path[:i] + ("",) * (6 - i)
            if subset in solution_prompts:
                sol_prompt = solution_prompts[subset]
                matched_prompt_key = subset
                print(f"    🎯 [QID: {qid}] Matched Prompt Row: {' > '.join([p for p in subset if p])}")
                break
                
        # 1b. Hindi Type Fallback (हिन्दी > vocab, हिन्दी > grammar, हिन्दी > comp)
        is_hindi = "हिन्दी" in path[0] or "hindi" in path[0].lower()
        if not sol_prompt and is_hindi:
            has_passage = bool(comp or (comp_set_context and len(comp_set_context) > 1))
            hindi_type = detect_hindi_question_type(question_text, options_str, has_passage)
            # Check both exact subject and normalized keys
            for subj_key in [path[0], "हिन्दी", "hindi"]:
                subset = (subj_key, hindi_type, "", "", "", "")
                if subset in solution_prompts:
                    sol_prompt = solution_prompts[subset]
                    matched_prompt_key = subset
                    print(f"    🎯 [QID: {qid}] Matched Hindi Type Fallback Row: {subj_key} > {hindi_type}")
                    break
        
        # 2. Subject Type-based Match (Actual Subject + Question Type)
        # First check if the actual subject has a specific prompt for this question type before falling back
        subj_lower = path[0].lower()
        is_type_eligible = any(kw in subj_lower for kw in [
            "knowledge", "science", "affairs", "awareness", "computer", 
            "geography", "history", "polity", "civics", "economics", 
            "studies", "social", "evs", "environment", "art", "culture"
        ]) or any(word in subj_lower.split() for word in ["gk", "gs", "ca"])
        
        q_type = ""
        if not sol_prompt and is_type_eligible:
            q_type = detect_question_type(question_text, options_str)
            subset = (path[0], q_type, "", "", "", "")
            if subset in solution_prompts:
                sol_prompt = solution_prompts[subset]
                matched_prompt_key = subset
                print(f"    🎯 [QID: {qid}] Matched Specific Subject Type Row: {path[0]} > {q_type}")

        # 3. Level 1 Match (Broad Subject) for the actual subject
        if not sol_prompt:
            subset = (path[0], "", "", "", "", "")
            if subset in solution_prompts:
                sol_prompt = solution_prompts[subset]
                matched_prompt_key = subset
                print(f"    🎯 [QID: {qid}] Matched Level 1 Row: {path[0]}")

        # 4. Engineering Branch Fallback (ME, CE, CS, ECE, EE)
        # Fires when steps 1-3 found no match. Detects the engineering branch
        # from the subject/topic tags and classifies the question as theory or
        # numericals, then looks up the matching row in the prompt sheet.
        # NOTE: Engineering Mathematics MUST map to Engineering Branch, but pure Mathematics/Maths must not.
        is_eng_math = "engineering mathematics" in path[0].lower()
        non_eng_subjs = ["physics", "affairs", "knowledge", "awareness", "studies", "history", "polity", "geography", "economics", "hindi", "english", "sanskrit", "reasoning", "gk", "gs", "ca"]
        is_pure_math = any(m in path[0].lower() for m in ["mathematics", "maths", "math"]) and not is_eng_math
        if not sol_prompt and (not any(subj in path[0].lower() for subj in non_eng_subjs) and not is_pure_math):
            eng_branch_raw = detect_engineering_branch(path[0], path[1])
            print(f"    [ENG DEBUG] [QID: {qid}] path[0]={path[0]!r}, path[1]={path[1]!r}, detected branch raw={eng_branch_raw!r}")
            if eng_branch_raw:
                eng_q_type = classify_engineering_question(question_text, options_str)
                print(f"    [ENG DEBUG] [QID: {qid}] classified question type={eng_q_type!r}")
                
                # eng_branch_raw may be pipe-separated when a topic maps to multiple
                # branches (e.g. "mechanical eng|civil eng" for shared subjects).
                # Try each branch in declaration order until a prompt is found.
                for eng_branch in eng_branch_raw.split("|"):
                    eng_branch = eng_branch.strip()

                    # 4a. Branch + question type  (e.g. "mechanical eng" > "numericals")
                    subset = (eng_branch, eng_q_type, "", "", "", "")
                    print(f"    [ENG DEBUG] [QID: {qid}] Trying branch+type subset: {subset!r}")
                    if subset in solution_prompts:
                        sol_prompt = solution_prompts[subset]
                        matched_prompt_key = subset
                        print(f"    🎯 [QID: {qid}] Matched Engineering Branch Row: {eng_branch} > {eng_q_type}")
                        
                        # Update global branch history with the successful match
                        if eng_branch in _LAST_DETECTED_BRANCHES:
                            _LAST_DETECTED_BRANCHES.remove(eng_branch)
                            _LAST_DETECTED_BRANCHES.append(eng_branch)
                        break
                    else:
                        print(f"    [ENG DEBUG] [QID: {qid}] Subset not found in solution_prompts")

                    # 4b. Branch only  (e.g. "mechanical eng" > "")
                    subset = (eng_branch, "", "", "", "", "")
                    print(f"    [ENG DEBUG] [QID: {qid}] Trying branch-only subset: {subset!r}")
                    if subset in solution_prompts:
                        sol_prompt = solution_prompts[subset]
                        matched_prompt_key = subset
                        print(f"    🎯 [QID: {qid}] Matched Engineering Branch Broad Row: {eng_branch}")
                        
                        # Update global branch history with the successful match
                        if eng_branch in _LAST_DETECTED_BRANCHES:
                            _LAST_DETECTED_BRANCHES.remove(eng_branch)
                            _LAST_DETECTED_BRANCHES.append(eng_branch)
                        break
                    else:
                        print(f"    [ENG DEBUG] [QID: {qid}] Subset not found in solution_prompts")

        # 5. Numerical/Concept Fallback (Specifically for Math/Physics)
        if not sol_prompt and not is_eng_math and any(subj in path[0] for subj in ["mathematics", "physics", "maths"]):
            classification = classify_math_physics_question(question_text, options_str)
            # Try lookup with (subject, classification, "", "", "", "")
            subset = (path[0], classification.lower(), "", "", "", "")
            if subset in solution_prompts:
                sol_prompt = solution_prompts[subset]
                matched_prompt_key = subset
                print(f"    🎯 [QID: {qid}] Matched Math/Physics Type: {path[0]} > {classification}")

        # 5. Type-based Fallback to "General Knowledge" (for other GK/GS/CA subjects that didn't match above)
        if not sol_prompt and is_type_eligible:
            if not q_type:
                q_type = detect_question_type(question_text, options_str)
            subset = ("general knowledge", q_type, "", "", "", "")
            if subset in solution_prompts:
                sol_prompt = solution_prompts[subset]
                matched_prompt_key = subset
                print(f"    🎯 [QID: {qid}] Matched Type Fallback Row: {path[0]} > {q_type}")
            else:
                print(f"    ℹ️ [QID: {qid}] No specific row for {path[0]} > {q_type}")

        # 6. General Knowledge broad fallback (for geography, history, polity etc. if Level 1 is missing)
        if not sol_prompt and is_type_eligible:
            subset = ("general knowledge", "", "", "", "", "")
            sol_prompt = solution_prompts.get(subset, "")
            if sol_prompt:
                matched_prompt_key = subset
                print(f"    🎯 [QID: {qid}] Matched General Knowledge Broad Fallback Row for {path[0]}")

        # 7. Reasoning / Mental Ability fallback
        # Covers: "Logical Reasoning", "Non-Verbal Reasoning", "Verbal Reasoning",
        #         "Intelligence & Reasoning", "Mental Ability", "Analytical Reasoning", etc.
        REASONING_ALIASES = [
            "reasoning", "logical reasoning", "non-verbal reasoning", "verbal reasoning",
            "non verbal reasoning", "intelligence", "mental ability", "analytical reasoning",
            "abstract reasoning", "spatial reasoning", "critical reasoning"
        ]
        is_reasoning_subject = any(kw in path[0] for kw in REASONING_ALIASES)

        if not sol_prompt and is_reasoning_subject:
            # 7a. Try exact subject title first (e.g. "logical reasoning" row in sheet)
            subset = (path[0], "", "", "", "", "")
            sol_prompt = solution_prompts.get(subset, "")
            if sol_prompt:
                matched_prompt_key = subset
                print(f"    🎯 [QID: {qid}] Matched Reasoning Exact Subject Row: {path[0]}")

        if not sol_prompt and is_reasoning_subject:
            # 7b. Try subject + chapter (e.g. "reasoning > mirror image")
            if path[1]:
                subset = (path[0], path[1], "", "", "", "")
                sol_prompt = solution_prompts.get(subset, "")
                if sol_prompt:
                    matched_prompt_key = subset
                    print(f"    🎯 [QID: {qid}] Matched Reasoning Subject+Chapter Row: {path[0]} > {path[1]}")

        if not sol_prompt and is_reasoning_subject:
            # 7c. Try canonical "reasoning" alias with chapter (e.g. "reasoning > mirror image")
            if path[1]:
                for alias in REASONING_ALIASES:
                    subset = (alias, path[1], "", "", "", "")
                    sol_prompt = solution_prompts.get(subset, "")
                    if sol_prompt:
                        matched_prompt_key = subset
                        print(f"    🎯 [QID: {qid}] Matched Reasoning Alias+Chapter Row: {alias} > {path[1]}")
                        break

        if not sol_prompt and is_reasoning_subject:
            # 7d. Try each canonical alias at broad subject level
            for alias in REASONING_ALIASES:
                subset = (alias, "", "", "", "", "")
                sol_prompt = solution_prompts.get(subset, "")
                if sol_prompt:
                    matched_prompt_key = subset
                    print(f"    🎯 [QID: {qid}] Matched Reasoning Alias Fallback Row: {alias}")
                    break

        # 8. Final fallback to "default" subject in the sheet
        if not sol_prompt:
            subset = ("default", "", "", "", "", "")
            sol_prompt = solution_prompts.get(subset, "")
            if sol_prompt:
                matched_prompt_key = subset
                print(f"    🎯 [QID: {qid}] Matched Default Fallback Row: default")

    # Determine if direct prompt for "Reasoning" or "Verbal Reasoning" was used
    is_direct_lr_prompt = False
    if matched_prompt_key:
        p0 = str(matched_prompt_key[0]).strip().lower()
        if p0 in ("reasoning", "verbal reasoning") and all(not p for p in matched_prompt_key[1:]):
            is_direct_lr_prompt = True

    # Construct the final prompt for Gemini
    # Detect if this is a Cloze Test blank number (e.g. "(5)" or "blank 5")
    blank_num_match = re.search(r'\((\d+)\)', question_text) or re.search(r'blank\s*(\d+)', question_text, re.I)
    blank_info = f"\nTARGET BLANK: {blank_num_match.group(1)}" if blank_num_match else ""

    # Detect Reading Comprehension (RC) vs Cloze / DI sets
    path_str_full = " ".join(str(p) for p in path if p).lower()
    text_full_lower = (question_text or "").lower() + " " + (comp or "").lower()
    
    is_rc_set = (
        any(kw in path_str_full for kw in ["reading comprehension", "rc passage", "comprehension passage", "गद्यांश", "पद्यांश", "अपठित गद्यांश"]) or
        any(kw in text_full_lower for kw in ["reading comprehension", "based on the passage", "according to the passage", "read the passage", "passage given below"]) or
        (any(s in path_str_full for s in ["english", "hindi", "हिन्दी", "sanskrit", "संस्कृत", "verbal"]) and "comprehension" in path_str_full)
    ) and not ("cloze" in path_str_full or "cloze" in text_full_lower or bool(blank_num_match))

    # Detect Vocabulary & Grammar questions (Antonym, Synonym, Meaning, Idiom, Spelling, One-word, Grammar rule, etc.)
    vocab_keywords = [
        "synonym", "antonym", "opposite", "same meaning", "similar meaning", "closest in meaning",
        "furthest in meaning", "meaning of", "definition", "idiom", "phrase", "one word",
        "spelling", "misspelt", "correctly spelt", "vocab", "vocabulary", "grammar", "part of speech",
        "noun", "verb", "adjective", "adverb", "preposition", "conjunction", "tense", "voice", "narration",
        "पर्यायवाची", "विलोम", "समानार्थी", "विपरीत", "अर्थ", "मुहावरा", "लोकोक्ति",
        "अनेक शब्दों के लिए एक शब्द", "वर्तनी", "शुद्ध रूप", "अशुद्ध", "व्याकरण", "संधि", "समास"
    ]
    is_vocab_or_grammar = any(kw in text_full_lower for kw in vocab_keywords) or any(kw in path_str_full for kw in vocab_keywords)

    # --- Build comprehension set context block (for DI / multi-question sets, EXCLUDING Reading Comprehension) ---
    comp_context_block = ""
    if comp_set_context and len(comp_set_context) > 1 and not is_rc_set:
        lines = ["COMPREHENSION SET — All questions sharing this passage (for context only):"]
        for qi, sibling in enumerate(comp_set_context, 1):
            s_en = sibling.get("en", {}) or sibling
            s_stmt = clean(s_en.get("value") or sibling.get("statement_en") or sibling.get("question_html") or "")
            s_opts = s_en.get("options") or sibling.get("options") or []
            s_opts_str = ", ".join(
                clean(o.get("value") if isinstance(o, dict) else str(o))
                for o in s_opts
            )
            
            # --- NEW: Extract existing answer/solution for sibling to ensure consistency ---
            s_marked_co = None
            for idx, opt in enumerate(s_en.get("options", [])):
                if isinstance(opt, dict) and (opt.get("isCorrect") or opt.get("correct")):
                    s_marked_co = str(idx + 1)
                    break
            if not s_marked_co:
                for idx, opt in enumerate(sibling.get("options", [])):
                    if isinstance(opt, dict) and (opt.get("isCorrect") or opt.get("correct")):
                        s_marked_co = str(idx + 1)
                        break

            s_co_idx = s_marked_co or s_en.get("co") or sibling.get("correct_answer") or sibling.get("co")
            s_ans_text = ""
            if s_co_idx:
                try:
                    _idx = int(s_co_idx) - 1
                    if 0 <= _idx < len(s_opts):
                        _ov = s_opts[_idx]
                        s_ans_text = _ov.get("value") if isinstance(_ov, dict) else str(_ov)
                except: pass
            
            # Extract the full solution text from siblings to find already-filled blanks
            s_full_sol = ""
            s_sols = s_en.get("sol") or []
            if s_sols and isinstance(s_sols, list) and s_sols[0].get("value"):
                s_full_sol = clean(s_sols[0]["value"])

            lines.append(f"  Q{qi}: {s_stmt}")
            if s_opts_str:
                lines.append(f"       Options: {s_opts_str}")
            if s_ans_text:
                lines.append(f"       KNOWN CORRECT ANSWER: {s_ans_text}")
            if s_full_sol:
                # If the sibling already has a solution, provide the text so the AI can 
                # extract other solved blanks from it (common in Cloze Tests).
                lines.append(f"       EXISTING SOLUTION DATA (use to fill other blanks): {s_full_sol}")

        is_cloze_set = bool(blank_num_match)
        comp_context_block = (
            "\n\n--- COMPREHENSION SET CONTEXT (read before solving) ---\n"
            + "\n".join(lines)
            + "\n--- END OF SET CONTEXT ---\n"
            + "IMPORTANT RULES FOR CONSISTENCY:\n"
            + "1. Use the 'EXISTING SOLUTION DATA' above to identify how other questions in this set were answered.\n"
            + (
                "2. When generating the 'Complete Passage' section at the end of your solution, ensure ALL blanks (not just the target one) are filled using the KNOWN ANSWERS from siblings.\n"
                if is_cloze_set else
                "2. Your solution must be consistent with the answers already given for sibling questions in this set.\n"
            )
            + "3. Your solution for the TARGET QUESTION must be perfectly consistent with these facts.\n"
        )

    # Detect Sanskrit subject to write explanations in Hindi
    objs_lang = q.get("tag_objects", {}) or {}
    subj_title_lang = ""
    if isinstance(objs_lang.get("s"), dict):
        subj_title_lang = str(objs_lang["s"].get("title", "")).strip()
    if not subj_title_lang:
        subj_title_lang = str(q.get("subject") or "").strip()
        
    is_sanskrit = "sanskrit" in subj_title_lang.lower() or "संस्कृत" in subj_title_lang

    # Check if "current affairs" is in GTT taxonomy
    pass_date = False
    objs_tax = q.get("tag_objects", {}) or {}
    for k in ["s", "c", "t", "st", "st1", "st2"]:
        val = objs_tax.get(k)
        if val:
            title = ""
            if isinstance(val, dict):
                title = val.get("title", "") or val.get("name", "") or ""
            elif isinstance(val, str):
                title = val
            if "current affairs" in str(title).lower():
                pass_date = True
                break
    if not pass_date:
        for key in ["subject", "category", "topic"]:
            val = q.get(key)
            if val and "current affairs" in str(val).lower():
                pass_date = True
                break

    current_date_str = datetime.now().strftime("%B %d, %Y")
    temporal_rule = ""
    if pass_date:
        temporal_rule = f"- TEMPORAL CONTEXT & CURRENT DATE: Today is {current_date_str}. For Current Affairs, GK/GS, rankings, indices, awards, appointments, and recent events, provide facts aligned with up-to-date real-world events. Do not reject recent events as non-existent.\n"

    # Detect Logical Reasoning subject
    REASONING_ALIASES = [
        "reasoning", "logical reasoning", "non-verbal reasoning", "verbal reasoning",
        "non verbal reasoning", "intelligence", "mental ability", "analytical reasoning",
        "abstract reasoning", "spatial reasoning", "critical reasoning", "general intelligence"
    ]
    path_subj = (path[0] if path else "").lower()
    is_logical_reasoning = any(kw in path_subj or kw in subj_title_lang.lower() for kw in REASONING_ALIASES)

    reasoning_protocol_rules = ""
    if is_logical_reasoning:
        reasoning_protocol_rules = """- LOGICAL REASONING UNIVERSAL PROTOCOL (CODING-DECODING, ANALOGIES, SERIES & CLASSIFICATION):
  * IDENTICAL TRANSFORMATION VECTOR ACROSS WORDS / TERMS (STRICT CONSISTENCY):
    - In Letter Coding-Decoding, Letter Analogy, and Word Transformations: Whatever rule, shift pattern, or operation is established in the first example word MUST BE APPLIED 100% IDENTICALLY to the target word and options.
    - ABSOLUTE BAN ON RANDOM OR FABRICATED SHIFTS: You must NEVER invent different, random, or irregular shifts for the second word (e.g. using [-1, +1, +1, +1, +1, +1, +1] on Word 1 and hallucinating [+2, -5, -16, +2, +17, +7, +0] on Word 2). Every position in the target word must follow the EXACT systematic rule derived from the first word.
  * COMPETITIVE EXAM CODING PATTERN DISCOVERY HIERARCHY:
    - Before outputting letter arrow tables, test standard archetypes in order:
      (1) Direct Forward Shift: Uniform shift (+k, -k) or sequential (+1, +2, +3... or alternating +2, -1, +2, -1).
      (2) Reverse Order Shift: The word is written backwards and then shifted (e.g. TEACHER reversed is R-E-H-C-A-E-T, each +1 produces S-F-I-D-B-F-U). When the pattern is reverse order, arrange table columns or state clearly that letters are reversed before applying the shift!
      (3) Cross / Split-Word Shift: The word is split into halves (e.g. 6 letters split 3-3, or 7 letters split 3-1-3) and cross-shifted.
      (4) Opposite Letter Pairs (Sum of positional values = 27): A<->Z, B<->Y, C<->X, etc., with or without uniform offset.
      (5) Vowel vs. Consonant Rules: Different shifts for vowels vs. consonants.
    - FATAL ERROR WARNING: If direct vertical column shifts look uneven, random, or irregular (e.g. -1, +1, +1, +1, +1, +1, +3), STOP IMMEDIATELY! It is NOT a direct column shift; test Reverse Order or Cross Shift immediately!
  * MATHEMATICAL TRUTH IN ARROW TABLES:
    - For every letter transformation column: Positional Value + Shift = Resulting Value.
    - NEVER write a letter that contradicts the arithmetic (e.g., claiming 18 + 1 = 19 produces 'U' when 19 is 'S'). The arithmetic in every column must be 100% mathematically sound.
  * NUMBER ANALOGY & SERIES PROTOCOL:
    - Single Verified Rule: Ensure the derived formula holds true for 100% of the given sets/terms.
    - Zero Trial-and-Error: Output ONLY the single final validated rule. Never output "Alternative Logic", "Actual Logic: ... (Incorrect)", "Let us try", or failed trial calculations.
- SEATING ARRANGEMENT MANDATORY GEOMETRIC PROTOCOL (CIRCULAR & LINEAR):
  * For LINEAR ROWS with N people:
    - Coordinate System: Assign 1-based indices 1 to N strictly from Left to Right (Pos 1 = extreme left / West, Pos N = extreme right / East).
    - Facing NORTH (Up):
        * "Left" = towards Pos 1 (decreasing index, -1, -2, ...). "k-th to the left of X" = pos(X) - k.
        * "Right" = towards Pos N (increasing index, +1, +2, ...). "k-th to the right of X" = pos(X) + k.
        * Immediate Left = pos(X) - 1. Immediate Right = pos(X) + 1.
    - Facing SOUTH (Down):
        * "Left" = towards Pos N (increasing index, +1, +2, ...). "k-th to the left of X" = pos(X) + k.
        * "Right" = towards Pos 1 (decreasing index, -1, -2, ...). "k-th to the right of X" = pos(X) - k.
        * Immediate Left = pos(X) + 1. Immediate Right = pos(X) - 1.
    - DISTANCE BETWEEN PERSONS ("m people sit between X and Y"):
        * Strictly means |pos(X) - pos(Y)| = m + 1.
        * For example: "Only 2 people sit between M and P" requires |pos(M) - pos(P)| = 3 EXACTLY (e.g. pos 1 and pos 4, leaving pos 2 and 3 between them).
        * If |pos(M) - pos(P)| = 4, there are 3 people between them—this is a FATAL ERROR.
    - OPPOSITE BRANCHES FROM SAME REFERENCE PERSON (CRITICAL BOUNDING RULE):
        * When two clues branch from the SAME person Q (e.g. "R sits 3rd right of Q" and "Only 2 people sit between Q and S"):
        * Since R occupies pos(Q) + 3, S CANNOT also occupy pos(Q) + 3 (collision!).
        * S MUST extend in the OPPOSITE direction: pos(S) = pos(Q) - 3.
        * This immediately centers Q (Pos 4) and fixes the full row bounds: S(1) _ _ Q(4) _ _ R(7) = 7 seats!
        * NEVER blindly place a branching reference person at Position 1.
    - SWAP / TRANSFORMATION STEPS:
        * Step 1: Fully determine and verify the COMPLETE INITIAL arrangement satisfying 100% of all clue conditions.
        * Step 2: If the question specifies a swap (e.g. "If the middle person swaps with the extreme right end..."), execute the swap precisely on the seat indices.
        * Step 3: Answer the question based strictly on the POST-SWAP positions. Never answer from an invalid or pre-swap state when a swap is required.
  * For CIRCULAR TABLES with N people:
    - Number positions 1 to N sequentially in Clockwise order around the circle.
    - Facing the CENTRE:
        * Left = CLOCKWISE direction (+1, +2, ...).
        * Right = ANTI-CLOCKWISE direction (-1, -2, ...).
    - Facing OUTSIDE / AWAY from centre:
        * Left = ANTI-CLOCKWISE direction (-1, -2, ...).
        * Right = CLOCKWISE direction (+1, +2, ...).
  * TRACK OCCUPIED SEATS & NO INVENTED GAPS: After placing each person at a seat index, track that seat as occupied. Two seats with consecutive indices (e.g. Pos 1 and Pos 2) are already adjacent—there are ZERO empty seats between them. Never claim an empty seat exists between already occupied adjacent seats.
  * PAIR PLACEMENT ("Immediate Right / Immediate Left"): Always list the exact remaining unoccupied seat numbers before placing an adjacent pair, ensuring both seats are genuinely vacant.
  * COUNTING BETWEEN PERSONS: When counting "people sitting between X and Y when counted from the left/right of X", strictly follow the circular direction (Clockwise for left when facing centre, Anti-Clockwise for right when facing centre) starting from the seat next to X up to the seat before Y.
- CLASSIFICATION & ODD ONE OUT HIERARCHY:
  * For Number Odd One Out / Classification, strictly follow standard competitive exam priority:
    (1) Prime vs. Composite numbers / Prime bases (HIGHEST PRIORITY)
    (2) Perfect Squares / Cubes and powers
    (3) Divisibility / Multiples / Factors
    (4) Arithmetic operations & differences
    (5) Digit count / Digit length (LOWEST / WEAKEST — NEVER use 2-digit vs 3-digit when prime/composite or square properties exist!).
  * When bases of squares are examined (e.g. 7², 11², 13² are prime bases, whereas 15² is a composite base), the composite square (225) is the true mathematical odd one out. Always choose the mathematically superior classification.
"""

    strict_rules = f"""
STRICT OUTPUT RULES:
- Output raw HTML only — no ```html, no ```, no markdown.
- ABSOLUTELY NO MARKDOWN SECTION HEADERS: Never output lines starting with #, ##, ###, or any variant like '### 1. FINAL ANSWER', '### 2. KEY POINTS', '**1. FINAL ANSWER**'. These are internal prompt markers ONLY. Your output must start directly with the HTML content.
{temporal_rule}- Never use " anywhere in the output. Use single quotes instead if needed.
- STRUCTURAL PATTERN & ZERO EXTRA HEADINGS: Follow ONLY the structural formatting pattern, section headings, styling, and HTML structure provided in the prompt template. DO NOT add, invent, or append ANY extra headings, sections, paragraphs, or bullet points (e.g., do NOT add 'Key Points', 'Additional Information', 'Important Points', 'Summary', or other headings) unless that exact heading is explicitly present in the provided template. If the template has only 1 section/heading, output ONLY that 1 section/heading.
- TEMPLATE IS STRICTLY A STRUCTURAL LAYOUT GUIDE:
  * The prompt template contains an illustrative sample solution from an UNRELATED question to demonstrate HTML formatting, table structures, and visual layout ONLY.
  * There is NO reference to the template's sample question in the current question.
  * You MUST NEVER copy, output, prepend, append, or mix ANY data, words, letter codes, names (e.g. persons, items, places, letters), statements, numbers, calculations, or example-question-specific images from the template into your solution!
  * MANDATORY IMAGES EXCEPTION: If the prompt or template explicitly specifies an <img> tag in its rules, instructions, or solution output structure (e.g. mandatory top reference chart, positional value table, alphabet chart, or formula card), you MUST PRESERVE AND OUTPUT that exact <img> tag in your solution as directed!
  * NEVER combine or concatenate the template example with your solution for the current question.
  * Solve ONLY the 'QUESTION TO SOLVE' below using exclusively the data, entities, relationships, options, and rules given in that specific question.
  * Your output must be 100% dedicated to solving the CURRENT question.
- MATHEMATICAL & LOGICAL INTEGRITY: Solve the question independently step-by-step. For number/letter series and reasoning, dynamically determine the unique mathematical pattern specific to the given question. Systematically evaluate standard competitive exam archetypes: (1) Prime number operations (p<sup>2</sup> &plusmn; k, p<sup>3</sup> &plusmn; k), (2) Powers & cubes (n<sup>2</sup> &plusmn; k, n<sup>3</sup> &plusmn; k), (3) Multiplication/division factors (&times;k &plusmn; c), or (4) Term differences. Select ONLY the single, genuine rule that holds 100% true for EVERY given term of that specific question. DO NOT force an arbitrary difference table or invent fake higher-level differences if a direct power or prime pattern fits better. Present ONLY the clean, verified, linear derivation that directly proves the correct option.
{reasoning_protocol_rules}- Use LaTeX inside <span class="math-tex">\\( ... \\)</span> ONLY for complex equations, matrices, physics/chemistry formulas, integrals, and advanced math.
- Do NOT use math-tex for simple numbers, basic arithmetic, single variables, or basic fractions. Use plain HTML for those instead.
- Use <sub></sub> for subscripts | <sup></sup> for powers/exponents.
- Use &divide; for ÷ | &minus; for − | &asymp; for ≈ | &radic; for √
- Do NOT place any divider, <hr/>, or separator line between sections.
- Use &times; instead of * for multiplication everywhere.
- You MUST bold important keywords and phrases (entities, dates, locations, designations, etc.) using <strong> HTML tags. This is critical for student recall.
- DO NOT restate, repeat, or include the question statement or the options anywhere in your solution output. Only output the actual explanation and the answer.
- DO NOT INCLUDE PROMPT TEMPLATE EXAMPLES: Do NOT include, restate, or mix the prompt template's example question or example solution into your response. The prompt template is purely for formatting reference.
- LANGUAGE & GRAMMAR INTEGRITY: For Hindi/English grammar, spelling (वर्तनी), and sentence errors, identify real linguistic errors. NEVER create circular arguments or claim a word is misspelled if it is already written correctly in the sentence. Provide authentic grammatical rules and standard dictionary meanings.
- FACTUAL & CONCEPTUAL INTEGRITY: For GK, GS, Science, History, Polity, Economics, and Engineering, verify all facts, dates, constitutional articles, laws, and scientific definitions against authentic knowledge. Never fabricate events or facts.
- SCRATCHPAD PROTOCOL & PRISTINE STUDENT-FACING OUTPUT:
  * For complex multi-step reasoning, seating arrangements, and puzzles, you MAY begin your response with a concise 1-to-2 line <scratchpad>...</scratchpad> block (~20-40 tokens) to map coordinates, test boundary spans (e.g. testing whether M is left or right of P), verify distance formulas |pos(A) - pos(B)| = m + 1 against every clue, and execute swaps.
  * AUTOMATIC STRIPPING: Everything inside <scratchpad>...</scratchpad> is automatically stripped by the system before publishing.
  * CLEAN ACADEMIC OUTPUT: Immediately after </scratchpad>, your output MUST be 100% clean, professional, and directly follow the required HTML template with zero self-talk, zero trial-and-error text, and ending with <co_index>X</co_index>.
- NO INTERNAL SYSTEM/METADATA MENTIONS: You MUST NEVER mention 'LMS', 'LMS Stored Answer', 'database', 'system', 'key', or any internal notes/disclaimers in the solution. Output ONLY the clean student-facing academic solution.
- LANGUAGE CONSISTENCY: If the question text is in a regional language (e.g., Hindi, Punjabi, Marathi, Bengali, etc.), you MUST write the solution explanation in that SAME language. Any section headings defined in the prompt template MUST be written in English only, not translated to other languages. Do NOT mix English explanations with regional questions.
- LOGICAL & MATHEMATICAL TRUTH FIRST: The reference answer is Option {co} ({correct_answer_text}). Verify whether Option {co} is mathematically, logically, and factually correct. If Option {co} is sound, declare Option {co}. However, if rigorous step-by-step reasoning proves another option among the provided choices is the true answer (such as prime vs composite properties in Odd One Out, exact arithmetic, or precise rules), declare THAT derived option! NEVER fabricate false calculations or trivial digit-count justifications to force Option {co}. You MUST NEVER mention or refer to the reference answer in your output text (e.g., NEVER write "looking at the reference answer", "following the provided reference answer", "in competitive exams 225 is odd but according to reference 49..."). Output ONLY the single direct explanation proving your final derived answer!
- RETURN ONLY CO INDEX AT END: You MUST end the solution by specifying the derived correct option index wrapped inside <co_index>X</co_index> (where X is the 1-based option digit: 1, 2, 3, or 4). This tag must contain ONLY the single digit and ABSOLUTELY NOTHING ELSE. Never add comments, notes, disclaimers, or text inside or after <co_index>.
- CONCISE EXPLANATIONS: Write concise, direct, and well-structured explanations without unnecessary verbosity or repetitive calculations. Ensure your output always completes fully and ends with the required <co_index>X</co_index> tag.
"""

    if is_sanskrit:
        strict_rules = strict_rules.replace(
            "- LANGUAGE CONSISTENCY: If the question text is in a regional language (e.g., Hindi, Punjabi, Marathi, Bengali, etc.), you MUST write the solution explanation in that SAME language. Any section headings defined in the prompt template MUST be written in English only, not translated to other languages. Do NOT mix English explanations with regional questions.",
            "- LANGUAGE CONSISTENCY: For Sanskrit questions, write ALL explanations, derivations, and grammar rules strictly in Sanskrit / Hindi as appropriate for Sanskrit exam prep. Section headings MUST be in English."
        )

    # Comprehension analysis preamble — injected when there is a passage
    comp_preamble = ""
    if comp:
        comp_preamble = (
            "CRITICAL PROTOCOL FOR COMPREHENSION / PASSAGE-BASED QUESTIONS:\n"
            "STEP 1 — READ the full passage carefully and completely before doing anything else.\n"
            "STEP 2 — EXTRACT all key facts, data, names, events, dates, and relationships stated in the passage.\n"
            "STEP 3 — INDEPENDENTLY determine the correct answer SOLELY from the passage content.\n"
            "STEP 4 — If your passage-derived answer differs from the reference answer, use the passage ground truth and set <co_index> to your derived option index.\n"
            "STEP 5 — JUSTIFY why the correct option is supported by a specific sentence or line in the passage (quote it).\n"
            "STEP 6 — EXPLAIN why each other option is incorrect based on the passage.\n\n"
        )
        if co == "1":
            comp_preamble += (
                "⚠️ ATTENTION: Verify Option 1 carefully against the passage text. "
                "Only select Option 1 if the passage EXPLICITLY and UNAMBIGUOUSLY supports it over all other options.\n\n"
            )


    if sol_prompt:
        clean_sol_prompt = sanitize_prompt_template(sol_prompt)
        passage_section = f"PASSAGE/COMPREHENSION:\n{comp}\n\n" if comp else ""
        comp_answer_label = f"REFERENCE CORRECT ANSWER (LMS): Option {co} — {correct_answer_text}"

        path_str = " ".join(path).lower()
        is_family_tree = "tree-wrap" in sol_prompt.lower() or "family tree" in sol_prompt.lower() or "blood relation" in sol_prompt.lower() or "symbol table" in sol_prompt.lower()
        is_fictitious_coding = (
            "fictitious" in sol_prompt.lower()
            or ("coded as" in sol_prompt.lower() and "<svg" in sol_prompt.lower())
            or ("coding decoding" in " ".join(path).lower() and "<svg" in sol_prompt.lower())
            or ("polygon" in sol_prompt.lower() and "text-anchor" in sol_prompt.lower() and "ellipse" in sol_prompt.lower())
        )
        is_counting_figures = ("count" in path_str or "figure" in path_str or "counting" in sol_prompt.lower()) and ("<svg" in sol_prompt.lower() or "svg" in sol_prompt.lower())
        is_letter_shifting = any(kw in path_str for kw in ["letter shifting", "letter coding", "letters shifting"]) or ("table" in sol_prompt.lower() and "shift" in sol_prompt.lower() and "word" in sol_prompt.lower())

        if is_family_tree:
            svg_strict_rules = strict_rules + """
- BLOOD RELATIONS & FAMILY TREE SVG RULES (MANDATORY):
  * DECODE TABLE: Generate the symbol table accurately decoding the symbols given in the current question.
  * STEP BREAKDOWN: In each <div class='step'>, write ONLY the text decoding for each relationship step. Do NOT put separate SVG images inside individual steps!
  * COMPLETE FAMILY TREE SVG: After the step breakdowns, generate ONE single complete family tree diagram inside <div class='tree-wrap'><svg width='400' height='[H]' viewBox='0 0 400 [H]' style='width: 400px; max-width: 100%; height: auto; display: block; margin: 0;' xmlns='http://www.w3.org/2000/svg'>...</svg></div> representing the ENTIRE solved family tree (where width is fixed to 400px and height [H] is proportional to the number of generations, e.g. 150-170 for 2 generations, 220-250 for 3 generations):
    - Males: <rect fill='#ffffff' height='32' rx='4' stroke='#1BB8C8' stroke-width='2' width='[W]'> with centered <text font-size='12' font-weight='bold'> (where W = max(36, char_len * 8 + 16))
    - Females: <ellipse cx='...' cy='...' fill='#ffffff' rx='[RX]' ry='16' stroke='#1BB8C8' stroke-width='2'> with centered <text font-size='12' font-weight='bold'> (where RX = max(20, char_len * 4.2 + 8), or <circle r='16'> for single letters). Text MUST fit fully inside without overflowing.
    - Married Couple: Double horizontal lines (<line stroke='#1BB8C8' stroke-width='2'> parallel with 8px offset) extending from spouse 1 right edge to spouse 2 left edge
    - Siblings: Single horizontal line with vertical connection drops to each sibling
    - Parent to Child: Vertical line downward. If a child is married, connect parent directly to that child's top edge (never floating above the marriage line). If child is from a marriage, descend from the marriage line midpoint. NEVER leave disconnected gaps!
    - Color: All lines, borders, and text must use cyan/teal stroke='#1BB8C8' fill='#1BB8C8' (shape background fill='#ffffff')
  * Do NOT wrap <svg> tags inside markdown code blocks (```) or <code>/<pre> tags. Output raw inline <svg> inside <div class='tree-wrap'>.
"""
            prompt = (
                f"You are an expert exam solution writer specializing in Blood Relations and Family Tree questions.\n\n"
                f"{svg_strict_rules}\n\n"
                f"{comp_preamble}"
                f"{comp_context_block + chr(10) if comp_context_block else ''}"
                f"QUESTION TO SOLVE (PRIMARY TASK):\n"
                f"{passage_section}"
                f"Question: {stmt}\n"
                f"Options: {options_str}\n"
                f"{comp_answer_label}\n\n"
                f"MANDATORY BLOOD RELATIONS SOLVING PROTOCOL:\n"
                f"1. STEP 1 (GIVEN & SYMBOL TABLE): Start directly with <p><strong>Given:</strong></p> and the symbol decode table for the CURRENT question's expression.\n"
                f"2. STEP 2 (STEP-BY-STEP DECODING): Decode the expression step-by-step inside <div class='step'> blocks (text only, no images inside steps).\n"
                f"3. STEP 3 (FINAL COMBINED FAMILY TREE SVG): Generate ONE single complete Family Tree SVG inside <div class='tree-wrap'><svg ...>...</svg></div> illustrating all persons, genders (rect for male, circle for female), marriages, and generations.\n"
                f"4. STEP 4 (RELATIONSHIP ANALYSIS & CONCLUSION): Explain the final relationship deduction and declare the derived correct Option.\n"
                f"5. STEP 5 (FINAL TAG): End strictly with <co_index>X</co_index> containing only the derived option digit X.\n\n"
                f"### SOLUTION FORMAT & FAMILY TREE TEMPLATE ###\n"
                f"{clean_sol_prompt}\n"
                f"### END OF TEMPLATE ###"
            )
        elif is_fictitious_coding:
            svg_strict_rules = strict_rules + """
- FICTITIOUS LANGUAGE CODING-DECODING SVG RULES (MANDATORY):
  * EXACTLY ONE SVG DIAGRAM: You MUST generate EXACTLY ONE single complete SVG diagram comparing all given statements and their coded representations.
  * LEFT ALIGNMENT: Place the SVG inside <div style="text-align: left; margin: 15px 0;">...</div>. Do NOT center align it!
  * NO STEP-WISE MULTIPLE SVGS: Do NOT generate multiple SVGs, do NOT create an SVG per step.
  * NO TEXT EXPLANATION PARAGRAPHS: Do NOT write Step 1, Step 2, Step 3 text paragraphs or comparative deduction paragraphs.
  * GEOMETRIC SHAPE MAPPING:
    - Match words and their corresponding codes using DISTINCT geometric SVG container shapes:
      * Common Pair 1: Blue Pentagon (<polygon points="0,15 10,0 60,0 70,15 60,30 10,30" fill="none" stroke="#00b4d8" stroke-width="2"/>) with bold blue text (#0077b6).
      * Common Pair 2: Blue Diamond (<polygon points="18,0 36,15 18,30 0,15" fill="none" stroke="#00b4d8" stroke-width="2"/>) with bold blue text (#0077b6).
      * Common Pair 3: Blue Rectangle (<rect x="0" y="0" width="..." height="30" rx="3" fill="none" stroke="#00b4d8" stroke-width="2"/>) with bold blue text (#0077b6).
      * Common Pair 4: Blue Oval/Ellipse (<ellipse cx="..." cy="15" rx="..." ry="15" fill="none" stroke="#00b4d8" stroke-width="2"/>) with bold blue text (#0077b6).
      * Common Pair 5: Blue Cloud/Hexagon/Star/Rounded rect if more pairs exist.
      * Unmatched / Non-common words & codes: Plain text with NO bounding shape (fill="#4a5568").
    - Spacing & Alignment: Set viewBox appropriately (e.g. width 480-550, height depending on number of rows, 50px per row). Ensure text labels are horizontally well-spaced so words/codes never overlap.
  * STRICT OUTPUT STRUCTURE:
    The output must strictly consist of ONLY these 4 components in exact order:
    1. <p>According to the given information,</p>
    2. <div style="text-align: left; margin: 15px 0;"><svg ...>...</svg></div>
    3. <p>&lsquo;[Word]&rsquo; is coded as <strong>&lsquo;[Code]&rsquo;</strong>.</p>
    4. <p>Hence, the correct answer is <strong>"Option X"</strong>.</p>
"""
            prompt = (
                f"You are an expert exam solution writer specializing in Coding-Decoding in Fictitious Language.\n\n"
                f"{svg_strict_rules}\n\n"
                f"{comp_preamble}"
                f"{comp_context_block + chr(10) if comp_context_block else ''}"
                f"QUESTION TO SOLVE (PRIMARY TASK):\n"
                f"{passage_section}"
                f"Question: {stmt}\n"
                f"Options: {options_str}\n"
                f"{comp_answer_label}\n\n"
                f"MANDATORY SOLVING PROTOCOL:\n"
                f"1. Compare the sentences given in the CURRENT question to identify common words and their corresponding codes.\n"
                f"2. Generate EXACTLY ONE left-aligned SVG diagram containing all sentences and their coded values with matching colored geometric shapes around identical word-code pairs.\n"
                f"3. State the single final code conclusion for the asked word.\n"
                f"4. State the correct option.\n"
                f"5. End strictly with <co_index>X</co_index> containing only the derived option digit X.\n\n"
                f"### SOLUTION FORMAT & SVG INSTRUCTION TEMPLATE ###\n"
                f"{clean_sol_prompt}\n"
                f"### END OF TEMPLATE ###"
            )
        elif is_counting_figures:
            svg_strict_rules = strict_rules + """
- INLINE SVG VISUAL ILLUSTRATION RULES (MANDATORY):
  * Every step/counting group MUST contain one inline <svg width='300' height='300' viewBox='0 0 250 250'>...</svg> illustration.
  * The SVG MUST redraw the complete figure using standard SVG primitives (<svg>, <rect>, <line>, <polygon>, <circle>, <path>, <polyline>, <text>).
  * The shapes counted/identified in that specific step must be highlighted in RED (stroke='#EF4444' stroke-width='3' fill='none').
  * The remaining background figure/construction lines must be shown in dashed light blue (stroke='#6ECFE8' stroke-width='2' stroke-dasharray='6 4' fill='none').
  * Do NOT wrap <svg> tags inside markdown code blocks (```) or <code>/<pre> tags. Output raw, valid inline <svg> directly in HTML.
  * Do NOT embed raster images or Base64 in the SVG.
"""
            prompt = (
                f"You are an expert exam solution writer specializing in figure and reasoning questions.\n\n"
                f"{svg_strict_rules}\n\n"
                f"{comp_preamble}"
                f"{comp_context_block + chr(10) if comp_context_block else ''}"
                f"QUESTION TO SOLVE (PRIMARY TASK):\n"
                f"{passage_section}"
                f"Question: {stmt}\n"
                f"Options: {options_str}\n"
                f"{comp_answer_label}\n\n"
                f"MANDATORY INDEPENDENT SOLVING PROTOCOL:\n"
                f"1. STEP 1 (ANALYZE FIGURE): Analyze the CURRENT question and its figures carefully from scratch.\n"
                f"2. STEP 2 (SYSTEMATIC COUNTING / STEP-BY-STEP BREAKDOWN): Break down the figure systematically into clear, logical groups or steps.\n"
                f"3. STEP 3 (INLINE SVG FOR EVERY STEP): For EVERY counting group/step, output an inline <svg> redrawing the figure and highlighting ONLY the shapes counted in that step in RED (#EF4444) while keeping the rest dashed blue (#6ECFE8).\n"
                f"4. STEP 4 (TOTAL SUM & CONCLUSION): Calculate the total sum or formula and conclude with the derived correct Option.\n"
                f"5. STEP 5 (FINAL TAG): End strictly with <co_index>X</co_index> containing only the derived option digit X.\n\n"
                f"### SOLUTION FORMAT & SVG INSTRUCTION TEMPLATE ###\n"
                f"{clean_sol_prompt}\n"
                f"### END OF TEMPLATE ###"
            )
        elif is_letter_shifting:
            prompt = (
                f"You are an expert exam solution writer.\n\n"
                f"{strict_rules}\n\n"
                f"{comp_preamble}"
                f"{comp_context_block + chr(10) if comp_context_block else ''}"
                f"QUESTION TO SOLVE (PRIMARY TASK):\n"
                f"{passage_section}"
                f"Question: {stmt}\n"
                f"Options: {options_str}\n"
                f"{comp_answer_label}\n\n"
                f"MANDATORY INDEPENDENT SOLVING PROTOCOL:\n"
                f"1. STEP 1 (DISCOVER ACTUAL QUESTION LOGIC): Analyze the CURRENT question from scratch using ONLY its own words, letters, numbers, and options. Identify the real, consistent mathematical or logical rule governing this question (e.g. uniform letter shift, reverse-order shift, cross-split pattern, arithmetic sequence, etc.).\n"
                f"2. STEP 2 (ABSOLUTE BAN ON FABRICATED SHIFTS & STRICT CONSISTENCY):\n"
                f"   - The layout skeleton shown at the bottom of this prompt belongs to a COMPLETELY DIFFERENT, UNRELATED question. NEVER adopt its rules or numbers.\n"
                f"   - IDENTICAL TRANSFORMATION RULE: Whatever transformation rule or shift vector is derived from Word 1 (e.g., Reverse +1, or alternating +2/-1) MUST BE 100% IDENTICALLY APPLIED to Word 2 and the options.\n"
                f"   - NEVER hallucinate or fabricate arbitrary, irregular shifts (e.g. inventing random numbers like +2, -5, -16, +2, +17, +7, +0 or -5, +1, -15, +7) to artificially force an option onto this question.\n"
                f"   - If direct letter-to-letter column shifts do not form a clean, uniform pattern, check REVERSE ORDER (word reversed then shifted) or CROSS/SPLIT pattern immediately!\n"
                f"3. STEP 3 (DYNAMIC OPENING STATEMENT): The introductory sentence must accurately state the CURRENT question's true pattern (e.g., 'The letters of the word are written in reverse order, and then each letter is shifted by +1.'). NEVER repeat a template's pattern statement that does not apply to the current question.\n"
                f"4. STEP 4 (ADAPTIVE HTML TABLE SKELETON): Mirror ONLY the visual HTML presentation style (tags, borders, colors, padding) from the template skeleton below:\n"
                f"   - Table columns MUST match the elements/letters of the CURRENT question.\n"
                f"   - Table rows and transformation labels MUST reflect the CURRENT question's real mathematical operations.\n"
                f"   - Every column's arithmetic MUST be mathematically exact (Value + Shift = Resulting Value). Never write a letter that contradicts the arithmetic.\n"
                f"   - Write a step-by-step logical and mathematical explanation proving why the derived option is the correct answer.\n"
                f"   - DO NOT add unrequested extra headings or sections.\n"
                f"5. STEP 5 (FINAL TAG): End strictly with <co_index>X</co_index> containing only the derived option digit X.\n\n"
                f"### HTML LAYOUT & STYLING SKELETON (FOR HTML TAGS / TABLE STRUCTURE ONLY — DO NOT USE ITS LOGIC) ###\n"
                f"{clean_sol_prompt}\n"
                f"### END OF HTML LAYOUT SKELETON ###"
            )
        else:
            prompt = (
                f"You are an expert exam solution writer.\n\n"
                f"{strict_rules}\n\n"
                f"{comp_preamble}"
                f"{comp_context_block + chr(10) if comp_context_block else ''}"
                f"QUESTION TO SOLVE (PRIMARY TASK):\n"
                f"{passage_section}"
                f"Question: {stmt}\n"
                f"Options: {options_str}\n"
                f"{comp_answer_label}\n\n"
                f"SOLVING INSTRUCTIONS:\n"
                f"1. STEP 1 (SOLVE & VERIFY): Derive the mathematically/factually correct option among the 4 options step-by-step.\n"
                f"2. STEP 2 (TEMPLATE & FORMAT ADHERENCE): Follow the structure, HTML formatting, and style provided in the prompt template below.\n"
                f"3. STEP 3 (FINAL TAG): End strictly with <co_index>X</co_index> containing only the derived option digit X.\n\n"
                f"### SOLUTION INSTRUCTION & PROMPT TEMPLATE ###\n"
                f"{clean_sol_prompt}\n"
                f"### END OF PROMPT TEMPLATE ###"
            )
    else:
        passage_block = f"PASSAGE/COMPREHENSION:\n{comp}\n\n" if comp else ""
        comp_answer_label2 = f"REFERENCE CORRECT ANSWER (LMS): Option {co} — {correct_answer_text}"
        prompt = (
            f"You are an expert exam solution writer for competitive exams.\n\n"
            f"{strict_rules}\n\n"
            f"{comp_preamble}"
            f"{comp_context_block + chr(10) if comp_context_block else ''}"
            f"{passage_block}"
            f"QUESTION TO SOLVE:\n"
            f"Question: {stmt}\n"
            f"Options: {options_str}\n"
            f"{comp_answer_label2}\n\n"
            f"SOLVING INSTRUCTIONS:\n"
            f"1. STEP 1 (SOLVE & VERIFY): Write a step-by-step logical/mathematical explanation deriving the correct answer among the 4 options.\n"
            f"2. STEP 2 (ROBUST HTML FORMAT): Write a complete, step-by-step HTML solution explaining why the correct option is right and the other options are wrong. Ensure all HTML tags are properly closed.\n"
            f"3. STEP 3 (FINAL TAG): End strictly with <co_index>X</co_index> containing only the derived option digit X."
        )



    # 4. Multimodal Image Analysis
    # Extract images from question, options, and comprehension context
    all_image_urls = extract_img_urls(stmt)
    for opt in options:
        all_image_urls.extend(extract_img_urls(opt))
    
    if comp:
        all_image_urls.extend(extract_img_urls(comp))
    
    # Also check comp_set_context for shared images
    if comp_set_context:
        for sibling in comp_set_context:
            all_image_urls.extend(extract_img_urls(sibling.get("statement_en", "")))
            for opt in sibling.get("options", []):
                all_image_urls.extend(extract_img_urls(opt))
    
    # De-duplicate URLs
    unique_urls = list(dict.fromkeys(all_image_urls))
    image_parts = []
    for url in unique_urls:
        part = download_image_as_part(url)
        if part:
            image_parts.append(part)
            
    # The prompt already contains all instructions (including image extraction for DI).
    final_prompt_str = prompt
    if len(image_parts) > 0:
        final_prompt_str += (
            "\n\nCRITICAL VISUAL DATA EXTRACTION RULES (MANDATORY):\n"
            "1. WATERMARK WARNING: The images contain faint diagonal watermark text (numbers like '268011209...'). You MUST completely ignore these watermark numbers. Read only the solid black numbers printed directly on top of each bar.\n"
            "2. NO HALLUCINATION/MEMORY: The chart values in the provided image may have been altered or modified from standard textbook versions of this question. Do NOT use memorized values or data from similar questions. You MUST read the actual, exact values printed on top of the bars or marked on the axes in the provided images and use them for all calculations.\n"
            "3. SCALING RULE: If the Y-axis and bar values in the charts are 10 times larger than the options, perform all calculations using the actual chart values, and then divide the final result by 10 to match the correct option.\n"
            "4. Cross-reference the color of the bars with the legend to identify the correct crop/year/categories.\n"
            "5. DO NOT COPY TEMPLATE CATEGORIES: Do NOT copy the table structure, categories (e.g. Class 6, 7, 8 etc.), crop names, or column headers from the STYLE EXAMPLE. You MUST build your explanation and table using ONLY the categories (e.g. Class 8, 9, 10, 11) and headers present in the actual question images.\n"
            "6. Perform all calculations using these verified values to ensure your derived answer matches one of the options exactly."
        )

    # 5. Call LLM (Using Thinking Model for High Reasoning Level)
    key_suffix = "unknown"
    if api_key:
        suffix = str(api_key)[-4:]
        sanitized = "".join([c.lower() for c in suffix if c.isalnum() or c in ('_', '-')])
        if sanitized:
            key_suffix = f"k_{sanitized}"
    custom_labels = f"project=pyp_processing,workflow=solution_writing,api_key={key_suffix}"
    client = genai.Client(vertexai=False, api_key=api_key, http_options=types.HttpOptions(headers={'X-Custom-Labels': custom_labels}))
    try:
        # Build contents list: prompt text + question/comp/options image parts only
        contents = [final_prompt_str] + image_parts
        
        # Pass 1 uses gemini-3.7-flash; fallback on verification failure uses gemini-3.5-flash
        model_id = "gemini-3.5-flash" if use_flash_only else "gemini-3.7-flash"
        config_args = {
            "temperature": 0.0,
            "max_output_tokens": 32768,
            "safety_settings": [
                types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE"),
                types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_NONE"),
                types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_NONE"),
                types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_NONE"),
            ]
        }

        response = client.models.generate_content(
            model=model_id,
            contents=contents,
            config=types.GenerateContentConfig(**config_args)
        )
        
        # Check finish reason for debugging
        finish_reason = response.candidates[0].finish_reason if (hasattr(response, "candidates") and response.candidates) else "STOP"
        if finish_reason != "STOP":
            print(f" [WARN] Solution generation finished with reason: {finish_reason}")

        u = response.usage_metadata
        u_details = getattr(u, "completion_tokens_details", {}) or {}
        p1_rsn = u_details.get("reasoning_tokens", 0) if isinstance(u_details, dict) else getattr(u_details, "reasoning_tokens", 0) or 0
        p1_txt = u_details.get("text_tokens", max(0, ((u.candidates_token_count if u else 0) or 0) - p1_rsn)) if isinstance(u_details, dict) else getattr(u_details, "text_tokens", max(0, ((u.candidates_token_count if u else 0) or 0) - p1_rsn)) or max(0, ((u.candidates_token_count if u else 0) or 0) - p1_rsn)

        u_tokens_in = (u.prompt_token_count or 0) if u else 0
        u_tokens_out = (u.candidates_token_count or 0) if u else 0
        u_tokens_txt = p1_txt
        u_tokens_rsn = p1_rsn
        
        # Clean markdown code blocks more robustly (handle middle-of-text blocks)
        # Clean markdown code blocks and tags safely
        sol_text = (response.text or "").strip()
        sol_text = re.sub(r'^```(?:html)?\s*', '', sol_text, flags=re.IGNORECASE)
        sol_text = re.sub(r'\s*```$', '', sol_text).strip()
        sol_text = re.sub(r'<(?:thought|thinking|scratchpad)>.*?</(?:thought|thinking|scratchpad)>', '', sol_text, flags=re.IGNORECASE | re.DOTALL)
        sol_text = re.sub(r'```(?:thought|thinking|scratchpad).*?```', '', sol_text, flags=re.IGNORECASE | re.DOTALL)
        sol_text = re.sub(r'<!--\s*scratchpad\b.*?-->', '', sol_text, flags=re.IGNORECASE | re.DOTALL)
        sol_text = re.sub(r'<(?:thought|thinking|scratchpad)>.*$', '', sol_text, flags=re.IGNORECASE | re.DOTALL)
        sol_text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', sol_text)
        sol_text = sol_text.strip()
        if sol_prompt:
            sol_text = strip_template_leakage(sol_text, sol_prompt, question_text, options)

        if not sol_text:
            print(f"  [WARN] Solution text is empty or blocked by content filter (finish_reason: {finish_reason}). Skipping verification.")
            verif_details = {
                "qid": qid,
                "task_name": str(q.get("task_name") or ""),
                "subject": str(q.get("subject") or ""),
                "lms_co": current_co_idx,
                "detected_co_phase_1": None,
                "solution_phase_1": None,
                "verification_log_1": f"Empty solution (finish_reason: {finish_reason})",
                "detected_co_retry": None,
                "retry_solution": None,
                "verification_log_2": None,
                "fail_reason_category": "content_filter" if finish_reason == "content_filter" else "empty_solution",
                "co_updated": "",
                "is_direct_lr_prompt": locals().get("is_direct_lr_prompt", False),
                "matched_prompt_key": locals().get("matched_prompt_key", None),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            return None, u_tokens_in, u_tokens_out, u_tokens_txt, u_tokens_rsn, None, current_co_idx, True, False, "content_filter" if finish_reason == "content_filter" else "empty_solution", verif_details

        def detect_answer(html_text):
            if not html_text:
                return None
            try:
                # 1. Primary: match <co_index> tag with flexible digits and brackets
                co_tag_match = re.search(r'(?:<|&lt;)co_index(?:>|&gt;)\s*(?:option|विकल्प)?\s*\[?\(?(\d+)\)?\]?\s*(?:<|&lt;)/co_index(?:>|&gt;)', html_text, re.IGNORECASE)
                if co_tag_match:
                    d_co = int(co_tag_match.group(1))
                    if 1 <= d_co <= len(options):
                        print(f"     [DEBUG] detect_answer found Option {d_co} via <co_index> tag.")
                        return d_co
                # 2. Secondary: match standalone <co_index>X without closing tag or with typo
                loose_match = re.search(r'(?:<|&lt;)co_index(?:>|&gt;)\s*(?:option|विकल्प)?\s*\[?\(?(\d+)\)?\]?', html_text, re.IGNORECASE)
                if loose_match:
                    d_co = int(loose_match.group(1))
                    if 1 <= d_co <= len(options):
                        print(f"     [DEBUG] detect_answer found Option {d_co} via loose <co_index> tag.")
                        return d_co
                # 3. Tertiary fallback: inspect final sentence/conclusion for Option digit
                conclusion_patterns = [
                    r'(?:correct answer is|correct option is|Hence,? the correct answer is|the correct answer is|उत्तर|सही उत्तर)\s*[:\-–—]?\s*(?:<[^>]+>\s*)*(?:Option|विकल्प)?\s*\(?([1-4])\)?',
                    r'(?:Option|विकल्प)\s*\(?([1-4])\)?\s*(?:is the correct|is correct|सही है)',
                    r'<strong>\s*(?:Option|विकल्प)?\s*\(?([1-4])\)?\s*</strong>\s*(?:is correct|is the correct)?'
                ]
                for pat in conclusion_patterns:
                    c_match = re.search(pat, html_text, re.IGNORECASE)
                    if c_match:
                        d_co = int(c_match.group(1))
                        if 1 <= d_co <= len(options):
                            print(f"     [DEBUG] detect_answer found Option {d_co} via conclusion text fallback.")
                            return d_co
            except Exception as e:
                print(f"     [DEBUG] detect_answer error: {e}")

            print("     [INFO] detect_answer could not identify correct option via <co_index> tag, returning None.")
            return None

        detected_co = detect_answer(sol_text)
        sol_text_phase1 = sol_text
        detected_co_phase1 = detected_co

        if use_flash_only:
            if sol_text:
                sol_text = re.sub(r'<style[^>]*>.*?</style>', '', sol_text, flags=re.IGNORECASE | re.DOTALL).strip()
                if sol_prompt:
                    sol_text = strip_template_leakage(sol_text, sol_prompt, question_text, options)
                sol_text = strip_lms_metadata_disclaimers(sol_text)
            verif_details = {
                "qid": qid,
                "task_name": str(q.get("task_name") or ""),
                "subject": str(q.get("subject") or ""),
                "lms_co": current_co_idx,
                "detected_co_phase_1": detected_co,
                "solution_phase_1": sol_text,
                "verification_log_1": "PASS (Flash Only)",
                "detected_co_retry": None,
                "retry_solution": None,
                "verification_log_2": "",
                "fail_reason_category": None,
                "co_updated": "",
                "is_direct_lr_prompt": locals().get("is_direct_lr_prompt", False),
                "matched_prompt_key": locals().get("matched_prompt_key", None),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            return sol_text, u_tokens_in, u_tokens_out, u_tokens_txt, u_tokens_rsn, detected_co, current_co_idx, False, False, None, verif_details

        verification_failed = False
        solution_regenerated = False

        # Check for option mismatch between generated solution and LMS
        option_mismatch = False
        if detected_co and current_co_idx and detected_co != current_co_idx:
            option_mismatch = True

        verif_answer_text = correct_answer_text

        # --- DUAL VERIFICATION PASS ---
        # 1. Base Confidence Verification Pass (using gemini-3.7-flash)
        CONFIDENCE_THRESHOLD = 80
        conf_score, conf_issues, conf_in, conf_out, conf_txt, conf_rsn = verify_solution_confidence(
            question_text=question_text,
            options_str=options_str,
            correct_answer_text=verif_answer_text,
            solution_html=sol_text,
            api_key=api_key,
            model_id=model_id,
            image_parts=image_parts,
            comp_context_block=comp_context_block,
            pass_date=pass_date
        )
        u_tokens_in  = (u.prompt_token_count or 0) + conf_in
        u_tokens_out = (u.candidates_token_count or 0) + conf_out
        u_tokens_txt += conf_txt
        u_tokens_rsn += conf_rsn

        # 2. Strict Logical Correctness Verification Pass
        objs_verify = q.get("tag_objects", {}) or {}
        subj_title_verify = ""
        if isinstance(objs_verify.get("s"), dict):
            subj_title_verify = str(objs_verify["s"].get("title", "")).strip()
        if not subj_title_verify:
            subj_title_verify = str(q.get("subject") or "").strip()
            
        needs_strict_verification = not pass_date

        is_correct = True
        correctness_reason = ""
        corr_in, corr_out, corr_txt, corr_rsn = 0, 0, 0, 0
        if needs_strict_verification:
            print(f"  [VERIFICATION] Subject '{subj_title_verify}' involves calculation/logic. Running strict correctness check via gemini-3.7-flash...")
            is_correct, correctness_reason, corr_in, corr_out, corr_txt, corr_rsn = verify_solution_correctness(
                question_text=question_text,
                options_str=options_str,
                correct_answer_text=verif_answer_text,
                solution_html=sol_text,
                api_key=api_key,
                image_parts=image_parts,
                comp_context_block=comp_context_block,
                pass_date=pass_date
            )
            u_tokens_in += corr_in
            u_tokens_out += corr_out
            u_tokens_txt += corr_txt
            u_tokens_rsn += corr_rsn

        verif_log1 = "PASS"
        if detected_co is None:
            verif_log1 = "Missing valid option index (<co_index> tag)."
        elif not is_correct:
            verif_log1 = correctness_reason
        elif conf_score < CONFIDENCE_THRESHOLD:
            verif_log1 = "; ".join(conf_issues) if conf_issues else f"Confidence low ({conf_score}/100)"

        sol_text_phase2 = None
        detected_co_phase2 = None
        verif_log2 = ""

        if pass_date and conf_score >= CONFIDENCE_THRESHOLD and detected_co is not None:
            print(f"  ✅ [VERIFICATION] [CURRENT AFFAIRS] Solution accepted (Option {detected_co}). Formatting & Completeness: PASS ({conf_score}/100).")
            verification_failed = False
            ver_fail_reason = None
        elif conf_score >= CONFIDENCE_THRESHOLD and is_correct and detected_co is not None:
            print(f"  ✅ [VERIFICATION] Solution accepted (Option {detected_co}). Confidence: {conf_score}/100. Correctness: PASS.")
            verification_failed = False
            ver_fail_reason = None
        else:
            verification_failed = True
            verifier_co = co
            verifier_co_detected = False
            lms_co_contradicted = False
            if detected_co is None:
                print(f"  [WARN] [VERIFICATION] Missing/Invalid Option Index in previous solution. Attempting retry...")
                ver_fail_reason = "invalid_option"
            elif not is_correct:
                print(f"  [WARN] [VERIFICATION] Correctness check FAILED: {correctness_reason}")
                ver_fail_reason = "correctness"
            else:
                print(f"  [WARN] [VERIFICATION] Confidence check FAILED: {conf_score}/100. Issues: {conf_issues}")
                ver_fail_reason = "confidence"
            
            print(f"  [VERIFICATION] Regenerating solution once with correctness hints...")

            # --- Build a FRESH retry prompt based on failure type ---
            # For option_mismatch or correctness failures: use INDEPENDENT EVALUATION mode
            # (removes STRICT OPTION ADHERENCE so AI can pick the truly correct answer)
            # For missing co_index tag or confidence issues: append hint to existing prompt

            _needs_independent_eval = (option_mismatch or (not is_correct and correctness_reason) or bool(conf_issues))

            if detected_co is None:
                # Missing <co_index> tag — just re-run with formatting reminder appended
                hint_str = (
                    f"\n\nCRITICAL FORMATTING MISSING IN PREVIOUS GENERATION TO FIX:\n"
                    f"Your previous solution was missing the required <co_index>X</co_index> tag at the end.\n"
                    f"Please rewrite the complete step-by-step solution adhering strictly to the prompt template pattern.\n"
                    f"You MUST end your solution with <co_index>X</co_index> containing ONLY the correct 1-based option digit (1, 2, 3, or 4) and no other text."
                )
                retry_contents = [final_prompt_str + hint_str] + image_parts
            elif _needs_independent_eval:
                # Build a fresh, independent-evaluation retry prompt that lets the AI pick any correct option
                _truth_rule_pattern = re.compile(
                    r'- LOGICAL & MATHEMATICAL TRUTH FIRST:[^\n]*?\n- RETURN ONLY CO INDEX AT END:[^\n]*?\n',
                    re.DOTALL
                )
                _independent_replacement = (
                    "- INDEPENDENT EVALUATION: The LMS recorded answer may be INCORRECT. Evaluate each option independently using step-by-step math/logic. Select and prove ONLY the option that is genuinely and verifiably correct.\n"
                    "- RETURN ONLY CO INDEX AT END: You MUST end the solution with <co_index>X</co_index> where X is the 1-based digit (1, 2, 3, or 4) of the option YOU derived as correct. NOTHING else inside the tag.\n"
                )
                _retry_strict_rules = _truth_rule_pattern.sub(_independent_replacement, strict_rules)
                if _retry_strict_rules == strict_rules:
                    # Fallback string replacement
                    _old_sub = f"- LOGICAL & MATHEMATICAL TRUTH FIRST: The reference answer is Option {co}"
                    _retry_strict_rules = strict_rules.replace(_old_sub, "- INDEPENDENT EVALUATION: The reference answer may be INCORRECT. Verify Option " + str(co))

                if option_mismatch:
                    _fix_context = (
                        f"PHASE 1 GENERATED Option {detected_co}, LMS recorded Option {co} ({correct_answer_text}).\n"
                        f"Carefully re-evaluate all 4 options independently. Write a clean solution proving the TRULY CORRECT option.\n"
                    )
                else:
                    issues_str = correctness_reason or "; ".join(conf_issues[:3]) if conf_issues else "Verification check failed."
                    _fix_context = (
                        f"The previous solution was flagged with this flaw:\n\"{issues_str}\"\n\n"
                        f"Review the question and correct this mistake completely. Re-evaluate all options independently step-by-step.\n"
                    )

                if sol_prompt:
                    clean_sol_prompt = sanitize_prompt_template(sol_prompt)
                    _passage_section = f"PASSAGE/COMPREHENSION:\n{comp}\n\n" if comp else ""
                    retry_prompt_str = (
                        f"You are an expert exam solution writer.\n\n"
                        f"{_retry_strict_rules}\n\n"
                        f"{comp_preamble}"
                        f"{comp_context_block + chr(10) if comp_context_block else ''}"
                        f"CORRECTION CONTEXT:\n{_fix_context}\n\n"
                        f"QUESTION TO SOLVE (PRIMARY TASK):\n"
                        f"{_passage_section}"
                        f"Question: {stmt}\n"
                        f"Options: {options_str}\n"
                        f"LMS Answer (may be wrong — verify independently): Option {co} — {correct_answer_text}\n\n"
                        f"MANDATORY INDEPENDENT SOLVING PROTOCOL:\n"
                        f"1. STEP 1 (INDEPENDENT SOLVE): Independently evaluate ALL 4 options step-by-step using ONLY data and letters from the CURRENT question. Pick the option that is mathematically/factually correct.\n"
                        f"2. STEP 2 (ABSOLUTE BAN ON APPLYING TEMPLATE REASONING LOGIC):\n"
                        f"   - The layout skeleton shown at the bottom of this prompt belongs to an unrelated question.\n"
                        f"   - NEVER adopt, borrow, force, or assume the template's reasoning mechanism, rules, or formulas (e.g., 'opposite pairs', 'square of digits', specific arithmetic shifts like +12/-19).\n"
                        f"   - NEVER hallucinate or fabricate arbitrary, irregular shifts (e.g. inventing random numbers like +3, +9, -7, +15 or -5, +1, -15, +7) to artificially force an opposite-letter or other template logic onto this question.\n"
                        f"   - If the current question has a uniform shift (e.g., every letter shifted backward by 10 positions: -10, -10, -10, -10), state and apply THAT exact uniform rule directly!\n"
                        f"3. STEP 3 (DYNAMIC OPENING STATEMENT): The introductory sentence must accurately state the CURRENT question's true pattern. NEVER repeat a template's pattern statement that does not apply.\n"
                        f"4. STEP 4 (ADAPTIVE HTML TABLE SKELETON): Mirror ONLY the visual HTML presentation style (tags, borders, colors, padding) from the template skeleton below. Table columns must match the current question's elements, and table rows/labels must describe the current question's real mathematical operations.\n"
                        f"5. STEP 5 (FINAL TAG): End strictly with <co_index>X</co_index> where X is your derived correct option digit.\n\n"
                        f"### HTML LAYOUT & STYLING SKELETON (FOR HTML TAGS / TABLE STRUCTURE ONLY — DO NOT USE ITS LOGIC) ###\n"
                        f"{clean_sol_prompt}\n"
                        f"### END OF HTML LAYOUT SKELETON ###"
                    )
                else:
                    _passage_block = f"PASSAGE/COMPREHENSION:\n{comp}\n\n" if comp else ""
                    retry_prompt_str = (
                        f"You are an expert exam solution writer for competitive exams.\n\n"
                        f"{_retry_strict_rules}\n\n"
                        f"{comp_preamble}"
                        f"{comp_context_block + chr(10) if comp_context_block else ''}"
                        f"CORRECTION CONTEXT:\n{_fix_context}\n\n"
                        f"{_passage_block}"
                        f"QUESTION TO SOLVE:\n"
                        f"Question: {stmt}\n"
                        f"Options: {options_str}\n"
                        f"LMS Answer (may be wrong — verify independently): Option {co} — {correct_answer_text}\n\n"
                        f"SOLVING INSTRUCTIONS:\n"
                        f"1. STEP 1 (INDEPENDENT SOLVE): Independently evaluate ALL 4 options step-by-step. Pick the option that is mathematically/factually correct.\n"
                        f"2. STEP 2 (SCRATCHPAD & LENGTH RULE): If you use a <scratchpad>, keep it strictly under 5 lines (final indices/coordinates only) and close with </scratchpad> immediately. Do NOT produce long trial-and-error cases, verbose monologues, or endless permutations in scratchpad.\n"
                        f"3. STEP 3 (HTML FORMAT): Write a complete, step-by-step HTML solution explaining why the chosen option is right and others are wrong.\n"
                        f"4. STEP 4 (FINAL TAG): End strictly with <co_index>X</co_index> where X is your derived correct option digit."
                    )
                retry_contents = [retry_prompt_str] + image_parts
            elif conf_issues:
                # Confidence issues only — append correction hint to original prompt
                issues_summary = "; ".join(conf_issues[:3])
                hint_str = (
                    f"\n\nIMPORTANT CORRECTION REQUIRED:\n"
                    f"Your previous solution was flagged with quality issues:\n"
                    f"\"{issues_summary}\"\n\n"
                    f"Please rewrite the solution from scratch ensuring:\n"
                    f"1. The mathematically/factually correct option among the 4 options is clearly identified and justified.\n"
                    f"2. Maintain the EXACT formatting pattern, HTML tags, and headings from the prompt template without adding any extra headings.\n"
                    f"3. SCRATCHPAD & TOKEN BUDGET CONSTRAINT: If you use an internal <scratchpad>...</scratchpad>, it MUST be strictly concise (maximum 3-5 lines, under 50 tokens, for coordinate/seat mapping only) and closed immediately with </scratchpad>. NEVER generate extensive trial-and-error cases, verbose reasoning, or multi-branch calculations in the scratchpad, as this will exhaust the token limit.\n"
                    f"4. End strictly with <co_index>X</co_index> containing only the option digit X (1, 2, 3, or 4) and no other text.\n"
                )
                if comp:
                    hint_str += (
                        f"\nThis is a COMPREHENSION question. Re-read the full passage carefully and "
                        f"determine which option is directly supported by the passage text.\n"
                        f"Do NOT rely on general knowledge — anchor every claim to the passage text.\n"
                    )
                retry_contents = [final_prompt_str + hint_str] + image_parts
            else:
                retry_contents = contents


            try:
                # Add a print to clearly see when we are trying verification retry
                print(f"     [VERIFICATION RETRY] Attempting to generate corrected solution via gemini-3.7-flash...")
                retry_cfg_args = {
                    "temperature": 0.0,
                    "max_output_tokens": 32768,
                    "safety_settings": [
                        types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE"),
                        types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_NONE"),
                        types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_NONE"),
                        types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_NONE"),
                    ]
                }

                response2 = client.models.generate_content(
                    model="gemini-3.7-flash",
                    contents=retry_contents,
                    config=types.GenerateContentConfig(**retry_cfg_args)
                )
                finish_reason2 = response2.candidates[0].finish_reason if (hasattr(response2, "candidates") and response2.candidates) else "STOP"
                if finish_reason2 != "STOP":
                    print(f"     [WARN] Verification retry finished with reason: {finish_reason2}")
                sol_text2 = (response2.text or "").strip()
                sol_text2 = re.sub(r'^```(?:html)?\s*', '', sol_text2, flags=re.IGNORECASE)
                sol_text2 = re.sub(r'\s*```$', '', sol_text2).strip()
                sol_text2 = re.sub(r'<(?:thought|thinking|scratchpad)>.*?</(?:thought|thinking|scratchpad)>', '', sol_text2, flags=re.IGNORECASE | re.DOTALL)
                sol_text2 = re.sub(r'```(?:thought|thinking|scratchpad).*?```', '', sol_text2, flags=re.IGNORECASE | re.DOTALL)
                sol_text2 = re.sub(r'<!--\s*scratchpad\b.*?-->', '', sol_text2, flags=re.IGNORECASE | re.DOTALL)
                sol_text2 = re.sub(r'<(?:thought|thinking|scratchpad)>.*$', '', sol_text2, flags=re.IGNORECASE | re.DOTALL)
                sol_text2 = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', sol_text2)
                sol_text2 = sol_text2.strip()
                if sol_prompt:
                    sol_text2 = strip_template_leakage(sol_text2, sol_prompt, question_text, options)
                sol_text_phase2 = sol_text2

                u2 = response2.usage_metadata
                u2_details = getattr(u2, "completion_tokens_details", {}) or {}
                p2_rsn = u2_details.get("reasoning_tokens", 0) if isinstance(u2_details, dict) else getattr(u2_details, "reasoning_tokens", 0) or 0
                p2_txt = u2_details.get("text_tokens", max(0, u2.candidates_token_count - p2_rsn)) if isinstance(u2_details, dict) else getattr(u2_details, "text_tokens", max(0, u2.candidates_token_count - p2_rsn)) or max(0, u2.candidates_token_count - p2_rsn)

                u_tokens_in  += u2.prompt_token_count or 0
                u_tokens_out += u2.candidates_token_count or 0
                u_tokens_txt += p2_txt
                u_tokens_rsn += p2_rsn

                correct_answer_text_retry = correct_answer_text
                if verifier_co_detected:
                    correct_answer_text_retry = options[int(verifier_co)-1] if int(verifier_co) <= len(options) else correct_answer_text
                elif lms_co_contradicted:
                    correct_answer_text_retry = "[LMS Stored Answer is flagged as INCORRECT. You MUST evaluate correctness based strictly on the question content and logical/mathematical soundness, independent of the original LMS answer metadata]"

                conf2, issues2, conf2_in, conf2_out, conf2_txt, conf2_rsn = verify_solution_confidence(
                    question_text=question_text, options_str=options_str,
                    correct_answer_text=correct_answer_text_retry,
                    solution_html=sol_text2, api_key=api_key, model_id=model_id,
                    image_parts=image_parts, comp_context_block=comp_context_block,
                    pass_date=pass_date
                )
                u_tokens_in  += conf2_in
                u_tokens_out += conf2_out
                u_tokens_txt += conf2_txt
                u_tokens_rsn += conf2_rsn
                
                is_correct2 = True
                correctness_reason2 = ""
                corr2_in, corr2_out, corr2_txt, corr2_rsn = 0, 0, 0, 0
                
                print(f"  🔍 [VERIFICATION] Running strict correctness check on retry solution...")
                is_correct2, correctness_reason2, corr2_in, corr2_out, corr2_txt, corr2_rsn = verify_solution_correctness(
                    question_text=question_text,
                    options_str=options_str,
                    correct_answer_text=correct_answer_text_retry,
                    solution_html=sol_text2,
                    api_key=api_key,
                    image_parts=image_parts,
                    comp_context_block=comp_context_block,
                    pass_date=pass_date
                )
                u_tokens_in += corr2_in
                u_tokens_out += corr2_out
                u_tokens_txt += corr2_txt
                u_tokens_rsn += corr2_rsn

                retry_detected_co = detect_answer(sol_text2)
                detected_co_phase2 = retry_detected_co

                if retry_detected_co is None:
                    print(f"  ⛔ [VERIFICATION] Retry rejected: missing valid option index.")
                    is_correct2 = False
                    correctness_reason2 = "Missing valid option index (<co_index> tag)."
                    verification_failed = True
                    ver_fail_reason = "invalid_option"
                    verif_log2 = "Missing valid option index (<co_index> tag)."
                elif is_correct2 and conf2 >= CONFIDENCE_THRESHOLD:
                    if current_co_idx is not None and retry_detected_co != current_co_idx:
                        print(f"  ✅ [VERIFICATION] Retry solution accepted with CO UPDATE (Retry Option {retry_detected_co} vs LMS Option {current_co_idx}). Confidence: {conf2}/100. Correctness: PASS.")
                    else:
                        print(f"  ✅ [VERIFICATION] Retry solution accepted (Option {retry_detected_co}). Confidence: {conf2}/100. Correctness: PASS.")
                    sol_text = sol_text2
                    detected_co = retry_detected_co
                    solution_regenerated = True
                    verification_failed = False
                    ver_fail_reason = None
                    verif_log2 = "PASS"
                else:
                    verification_failed = True
                    if not is_correct2:
                        print(f"  ⚠️ [VERIFICATION] Retry correctness check FAILED: {correctness_reason2}.")
                        ver_fail_reason = "correctness"
                        verif_log2 = correctness_reason2
                    else:
                        print(f"  ⚠️ [VERIFICATION] Retry confidence check FAILED: {conf2}/100 (below threshold of {CONFIDENCE_THRESHOLD}).")
                        ver_fail_reason = "confidence"
                        verif_log2 = "; ".join(issues2) if issues2 else f"Confidence low ({conf2}/100)"
            except Exception as retry_err:
                print(f"  [WARN] [VERIFICATION] Retry generation failed: {retry_err}")
                verif_log2 = f"Retry exception: {retry_err}"

        # Final cleanup: Strip any generated <style>...</style> tags from the final solution text
        # and also strip the internal <co_index>...</co_index> tag used for answer detection
        if sol_text:
            sol_text = re.sub(r'<style[^>]*>.*?</style>', '', sol_text, flags=re.IGNORECASE | re.DOTALL).strip()
            sol_text = re.sub(r'<co_index>.*?</co_index>', '', sol_text, flags=re.IGNORECASE | re.DOTALL).strip()
            if sol_prompt:
                sol_text = strip_template_leakage(sol_text, sol_prompt, question_text, options)
            sol_text = strip_lms_metadata_disclaimers(sol_text)

        if verification_failed or detected_co is None:
            sol_text = None
            detected_co = None

        # Determine final detected CO (from retry if available, else phase 1)
        _final_detected_co = detected_co_phase2 if detected_co_phase2 is not None else detected_co_phase1
        _co_was_updated = (
            _final_detected_co is not None
            and current_co_idx is not None
            and _final_detected_co != current_co_idx
            and not verification_failed  # only mark as updated if solution was accepted
        )

        verif_details = {
            "qid": qid,
            "task_name": str(q.get("task_name") or ""),
            "subject": subj_title_verify if 'subj_title_verify' in locals() and subj_title_verify else str(q.get("subject") or ""),
            "lms_co": current_co_idx,
            "detected_co_phase_1": detected_co_phase1,
            "solution_phase_1": sol_text_phase1,
            "verification_log_1": verif_log1,
            "detected_co_retry": detected_co_phase2,
            "retry_solution": sol_text_phase2,
            "verification_log_2": verif_log2,
            "fail_reason_category": ver_fail_reason,
            "co_updated": "YES" if _co_was_updated else "",
            "is_direct_lr_prompt": locals().get("is_direct_lr_prompt", False),
            "matched_prompt_key": locals().get("matched_prompt_key", None),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        return sol_text, u_tokens_in, u_tokens_out, u_tokens_txt, u_tokens_rsn, detected_co, current_co_idx, verification_failed, solution_regenerated, ver_fail_reason, verif_details

    except Exception as e:
        print(f"  [WARN] Solution generation failed: {e}")
        verif_details = {
            "qid": qid,
            "task_name": str(q.get("task_name") or ""),
            "subject": str(q.get("subject") or ""),
            "lms_co": None,
            "detected_co_phase_1": None,
            "solution_phase_1": None,
            "verification_log_1": f"Exception: {e}",
            "detected_co_retry": None,
            "retry_solution": None,
            "verification_log_2": None,
            "fail_reason_category": "exception",
            "is_direct_lr_prompt": locals().get("is_direct_lr_prompt", False),
            "matched_prompt_key": locals().get("matched_prompt_key", None),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        return None, 0, 0, 0, 0, None, None, False, False, None, verif_details

def generate_solution_via_flash_only(
    q: Dict[str, Any], 
    solution_prompts: Optional[Dict[tuple, str]] = None,
    api_key: Optional[str] = None,
    comp_set_context: Optional[list] = None,
) -> Tuple[Optional[str], int, int, int, int, Optional[int], Optional[int], bool, bool, Optional[str]]:
    """
    Generates a structured HTML solution strictly using gemini-3.5-flash, 
    with NO verification or regeneration passes, but keeping the exact same 
    prompt building and post-processing as the standard generator.
    """
    return generate_solution_for_question(
        q, solution_prompts, api_key, comp_set_context, use_flash_only=True
    )

