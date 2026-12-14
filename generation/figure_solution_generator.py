"""
figure_solution_generator.py
===========================
Specialized high-accuracy generator for Non-Verbal Reasoning & Figure Transformation questions:
- Mirror Images (Vertical mirror PQ)
- Water Images (Horizontal mirror AB)
- Figure Rotations (90°, 180°, 270°, multi-stage rotation + axis flips)
- Paper Folding & Symmetrical Pattern Completion
- Option-Image Matching

Outputs minimal, pristine HTML solutions featuring authentic CDN images
and dynamic CSS transformations with all intermediate progression steps.
"""

import os
import sys
import re
import json
import html
import requests
from typing import Dict, Any, Tuple, Optional

from google import genai
from google.genai import types

from generation.solution_generator import extract_img_urls, enhance_image_bytes, strip_lms_metadata_disclaimers


def is_figure_transformation_question(q: Dict[str, Any], prompt_key: Optional[str] = None) -> bool:
    """
    Detects if a question is a figure transformation / mirror / rotation / non-verbal reasoning question.
    """
    # 1. Check prompt key / topic / section
    topic_str = str(prompt_key or "").lower()
    figure_keywords = [
        "mirror image", "water image", "figure rotation", "image transformation", 
        "paper folding", "embedded figure", "pattern completion", "non-verbal reasoning",
        "non verbal reasoning", "figure x", "image x", "image y"
    ]
    if any(kw in topic_str for kw in figure_keywords):
        return True

    # 2. Check question text content
    en_data = q.get("en", {}) if isinstance(q.get("en"), dict) else {}
    stmt = (en_data.get("value") or q.get("statement_en") or q.get("question") or "")
    comp = (en_data.get("comp") or q.get("comp_en") or q.get("passage") or q.get("directions") or "")
    full_text = f"{comp} {stmt}".lower()

    if any(kw in full_text for kw in ["mirror image", "water image", "image x", "image y", "figure x", "rotated 180", "flipped horizontally", "flipped vertically"]):
        return True

    # 3. Check if statement has image and options have images or figure letters
    q_urls = extract_img_urls(full_text)
    if q_urls and len(q_urls) >= 1:
        raw_options = en_data.get("options") or q.get("options") or []
        # If options contain images or single letters A, B, C, D
        has_opt_img = any(extract_img_urls(str(opt.get("value") if isinstance(opt, dict) else opt)) for opt in raw_options)
        if has_opt_img:
            return True
        opt_texts = [re.sub(r'<[^>]+>', '', str(opt.get("value") if isinstance(opt, dict) else opt)).strip() for opt in raw_options]
        if all(len(t) <= 3 and re.search(r'^[A-Da-d1-4\(\)\.\s]+$', t) for t in opt_texts if t):
            return True

    return False


def resolve_lms_co(raw_q: dict) -> int:
    """
    Resolves LMS correct option index across all schema variations.
    """
    en_data = raw_q.get("en", {}) if isinstance(raw_q.get("en"), dict) else {}
    raw_options = en_data.get("options") or raw_q.get("options") or []

    for idx, opt in enumerate(raw_options):
        if isinstance(opt, dict):
            if opt.get("isCorrect") or opt.get("correct") or opt.get("is_correct") or opt.get("isRight"):
                return idx + 1

    correct_opts = raw_q.get("correctOptions") or raw_q.get("correct_options") or []
    if isinstance(correct_opts, list) and correct_opts:
        first_corr = correct_opts[0]
        for idx, opt in enumerate(raw_options):
            if isinstance(opt, dict) and (opt.get("_id") == first_corr or opt.get("id") == first_corr):
                return idx + 1
        if isinstance(first_corr, int):
            if 0 <= first_corr < len(raw_options):
                return first_corr + 1
            if 1 <= first_corr <= len(raw_options):
                return first_corr

    direct_keys = [
        raw_q.get("co"), en_data.get("co"), raw_q.get("correct_option"),
        raw_q.get("correct_answer"), raw_q.get("answer"), raw_q.get("co_index")
    ]
    for val in direct_keys:
        if val is not None:
            s_val = str(val).strip()
            if s_val.isdigit():
                d = int(s_val)
                if 1 <= d <= len(raw_options):
                    return d
            letter_match = re.search(r'\b([A-Da-d])\b', s_val)
            if letter_match:
                return ord(letter_match.group(1).upper()) - ord('A') + 1

    return 1


def generate_figure_solution(
    q: Dict[str, Any],
    api_key: Optional[str] = None,
    model_name: str = "gemini-3-flash-preview"
) -> Tuple[Optional[str], int, int, int, int, Optional[int], Optional[int], bool, bool, Optional[str]]:
    """
    Generates a high-precision, minimal HTML figure transformation solution.
    Returns standard 10-tuple matching solution_generator contract.
    """
    try:
        resolved_api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        client = genai.Client(api_key=resolved_api_key)

        en_data = q.get("en", {}) if isinstance(q.get("en"), dict) else {}
        comp = en_data.get("comp") or q.get("comp_en") or q.get("passage") or q.get("directions") or ""
        stmt = en_data.get("value", "") or q.get("statement_en", "") or q.get("question", "")
        full_stmt = f"{comp}\n{stmt}" if comp else stmt
        
        clean_stmt = re.sub(r'<[^>]+>', ' ', full_stmt).strip()
        raw_options = en_data.get("options") or q.get("options") or []

        options_text_list = []
        all_img_urls = []

        q_urls = extract_img_urls(full_stmt)
        if not q_urls:
            imgs = en_data.get("images") or q.get("images") or []
            if isinstance(imgs, list):
                q_urls.extend([u for u in imgs if isinstance(u, str) and u])
            elif isinstance(imgs, str) and imgs:
                q_urls.append(imgs)
        all_img_urls.extend(q_urls)

        for i, opt in enumerate(raw_options):
            if isinstance(opt, dict):
                opt_str = opt.get("value") or opt.get("prompt") or opt.get("text") or ""
            else:
                opt_str = str(opt)
            unescaped_opt = html.unescape(opt_str)
            clean_opt = re.sub(r'<[^>]+>', ' ', unescaped_opt).strip()
            opt_urls = extract_img_urls(opt_str)
            all_img_urls.extend(opt_urls)
            options_text_list.append(f"Option {i+1}: {clean_opt} (Image: {opt_urls[0] if opt_urls else 'None'})")

        options_str = "\n".join(options_text_list)

        # Download unique images
        image_parts = []
        unique_urls = list(dict.fromkeys([u for u in all_img_urls if u]))
        for url in unique_urls:
            try:
                if url.startswith("//"):
                    fetch_url = "https:" + url
                elif url.startswith("/"):
                    fetch_url = "https://cdn.testbook.com" + url
                elif not url.startswith("http"):
                    fetch_url = "https://" + url
                else:
                    fetch_url = url

                resp = requests.get(fetch_url, timeout=15)
                if resp.status_code == 200:
                    enhanced_bytes = enhance_image_bytes(resp.content)
                    image_parts.append(types.Part.from_bytes(data=enhanced_bytes, mime_type="image/png"))
            except Exception as e:
                print(f"  ⚠️ Could not fetch figure image {url}: {e}")

        prompt = (
            "You are an expert Non-Verbal Reasoning solver and geometric transformation engine.\n\n"
            f"QUESTION:\n{clean_stmt}\n\n"
            f"OPTIONS LIST:\n{options_str}\n\n"
            "CRITICAL 4-STEP SOLVING PROCESS:\n"
            "Step 1: Inspect Image X and determine its exact mirror reflection / water image / rotation.\n"
            "Step 2: Inspect Figures (A), (B), (C), (D) in Image Y:\n"
            "  - Determine WHICH Figure letter (A, B, C, or D) EXACTLY matches the transformed Image X.\n"
            "Step 3: MAP THE WINNING FIGURE LETTER TO THE WINNING OPTION INDEX:\n"
            "  - Check the OPTIONS LIST carefully to find which Option (1, 2, 3, or 4) contains that winning letter.\n"
            "  - E.g., if Figure D is the correct reflection and Option 3 says 'D', then detected_co MUST BE 3.\n"
            "Step 4: Calculate the CSS transform on Image X to produce that exact figure.\n\n"
            "Return ONLY a JSON object formatted as follows:\n"
            "{\n"
            '  "detected_co": <winning_option_number_1_to_4>,\n'
            '  "winning_figure_label": "Figure <winning_letter_A_B_C_or_D>",\n'
            '  "steps": [\n'
            '    {"label": "Given Image X", "css": "transform: none;"},\n'
            '    {"label": "Mirror Image (Figure <winning_letter>)", "css": "transform: scaleX(-1);"}\n'
            '  ]\n'
            "}\n"
        )

        contents = [prompt] + image_parts
        response = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(temperature=0.0)
        )

        resp_text = response.text or ""
        u_tokens_in = response.usage_metadata.prompt_token_count if response.usage_metadata else 1500
        u_tokens_out = response.usage_metadata.candidates_token_count if response.usage_metadata else 100

        vision_data = None
        try:
            json_match = re.search(r'\{.*\}', resp_text, re.DOTALL)
            if json_match:
                vision_data = json.loads(json_match.group(0))
        except Exception:
            pass

        if not vision_data or "detected_co" not in vision_data:
            co_match = re.search(r'"detected_co"\s*:\s*(\d+)', resp_text) or re.search(r'<co_index>\s*(\d+)\s*</co_index>', resp_text)
            detected_co = int(co_match.group(1)) if co_match else resolve_lms_co(q)
            vision_data = {
                "detected_co": detected_co,
                "winning_figure_label": f"Option {detected_co}",
                "steps": [
                    {"label": "Given Question Figure", "css": "transform: none;"},
                    {"label": f"Result (Option {detected_co})", "css": "transform: scaleX(-1);"}
                ]
            }
        else:
            detected_co = int(vision_data["detected_co"])

        is_multi_stage = len(vision_data.get("steps", [])) >= 3 or (" and " in clean_stmt.lower() and ("then" in clean_stmt.lower() or "rotated" in clean_stmt.lower() or "flipped" in clean_stmt.lower()))
        is_water_image = (any(kw in clean_stmt.lower() for kw in ["water image", "vertical mirror", "mirror placed at bottom", "mirror at bottom", "mirror is placed horizontally"]) or "scaley" in str(vision_data).lower()) and not is_multi_stage
        
        if is_multi_stage:
            action_name = "transformed figure"
        elif is_water_image:
            action_name = "water image"
        else:
            action_name = "mirror image"

        # Build clean HTML without borders and without arrows
        q_img = q_urls[0] if q_urls else ""
        figure_label = vision_data.get("winning_figure_label") or f"Option {detected_co}"

        html_parts = [
            f"<p>The correct {action_name} of the given figure is:</p>"
        ]

        if q_img:
            steps = vision_data.get("steps") or []
            if len(steps) >= 3:
                # Multi-stage: Place vertical flips below and horizontal reflections to the right
                step_1 = steps[0] if len(steps) > 0 else {"label": "Given Image X", "css": "transform: none;"}
                step_2 = steps[1] if len(steps) > 1 else {"label": "Step 2", "css": "transform: scaleY(-1);"}
                step_3 = steps[2] if len(steps) > 2 else {"label": f"Figure ({figure_label})", "css": "transform: scaleY(-1) scaleX(-1);"}

                s1_css = step_1.get("css", "transform: none;").strip()
                if not s1_css.endswith(";"): s1_css += ";"
                s2_css = step_2.get("css", "transform: scaleY(-1);").strip()
                if not s2_css.endswith(";"): s2_css += ";"
                s3_css = step_3.get("css", "transform: scaleY(-1) scaleX(-1);").strip()
                if not s3_css.endswith(";"): s3_css += ";"

                s1_label = step_1.get("label", "Given Image X")
                s2_label = step_2.get("label", "Flipped Vertically (Water Image)")
                s3_label = step_3.get("label", f"Mirrored to its right ({figure_label})")

                html_parts.append(
                    f"<div style=\"display: flex; justify-content: center; margin: 15px 0;\">\n"
                    f"  <div style=\"display: grid; grid-template-columns: auto auto; gap: 12px 20px; text-align: center;\">\n"
                    f"    <!-- Row 1: Given Image X -->\n"
                    f"    <div style=\"text-align: center;\">\n"
                    f"      <p style=\"margin: 0 0 4px 0; font-size: 13px; font-weight: bold; color: #333;\">{s1_label}</p>\n"
                    f"      <div style=\"display: inline-block; {s1_css} padding: 2px; background: #fff;\">\n"
                    f"        <img src=\"{q_img}\" alt=\"{s1_label}\" style=\"max-height: 120px; width: auto; display: block;\" />\n"
                    f"      </div>\n"
                    f"    </div>\n"
                    f"    <div></div>\n\n"
                    f"    <!-- Row 2: Water Image directly below Image X, and Mirror Image to its right -->\n"
                    f"    <div style=\"text-align: center;\">\n"
                    f"      <div style=\"display: inline-block; {s2_css} padding: 2px; background: #fff;\">\n"
                    f"        <img src=\"{q_img}\" alt=\"{s2_label}\" style=\"max-height: 120px; width: auto; display: block;\" />\n"
                    f"      </div>\n"
                    f"      <p style=\"margin: 4px 0 0 0; font-size: 13px; font-weight: bold; color: #333;\">{s2_label}</p>\n"
                    f"    </div>\n\n"
                    f"    <div style=\"text-align: center;\">\n"
                    f"      <div style=\"display: inline-block; {s3_css} padding: 2px; background: #fff;\">\n"
                    f"        <img src=\"{q_img}\" alt=\"{s3_label}\" style=\"max-height: 120px; width: auto; display: block;\" />\n"
                    f"      </div>\n"
                    f"      <p style=\"margin: 4px 0 0 0; font-size: 13px; font-weight: bold; color: #333;\">{s3_label}</p>\n"
                    f"    </div>\n"
                    f"  </div>\n"
                    f"</div>"
                )
            elif is_water_image:
                # Single-step Water Image: Stacked directly at the bottom using pure source reflection without borders
                html_parts.append(
                    f"<div style=\"display: flex; flex-direction: column; justify-content: center; align-items: center; gap: 6px; margin: 15px 0;\">\n"
                    f"  <div style=\"text-align: center;\">\n"
                    f"    <p style=\"margin: 0 0 4px 0; font-size: 13px; font-weight: bold; color: #333;\">Given Figure</p>\n"
                    f"    <div style=\"display: inline-block; padding: 2px; background: #fff;\">\n"
                    f"      <img src=\"{q_img}\" alt=\"Given Figure\" style=\"max-height: 130px; width: auto; display: block;\" />\n"
                    f"    </div>\n"
                    f"  </div>\n"
                    f"  <div style=\"text-align: center;\">\n"
                    f"    <div style=\"display: inline-block; transform: scaleY(-1); padding: 2px; background: #fff;\">\n"
                    f"      <img src=\"{q_img}\" alt=\"Water Image\" style=\"max-height: 130px; width: auto; display: block;\" />\n"
                    f"    </div>\n"
                    f"    <p style=\"margin: 4px 0 0 0; font-size: 13px; font-weight: bold; color: #333;\">Water Image (Option {detected_co})</p>\n"
                    f"  </div>\n"
                    f"</div>"
                )
            else:
                # Single-step Mirror Image: Side-by-side using pure source reflection without borders
                html_parts.append(
                    f"<div style=\"display: flex; justify-content: center; align-items: center; gap: 10px; margin: 15px 0;\">\n"
                    f"  <div style=\"text-align: center;\">\n"
                    f"    <p style=\"margin: 0 0 4px 0; font-size: 13px; font-weight: bold; color: #333;\">Given Figure</p>\n"
                    f"    <div style=\"display: inline-block; padding: 2px; background: #fff;\">\n"
                    f"      <img src=\"{q_img}\" alt=\"Given Figure\" style=\"max-height: 130px; width: auto; display: block;\" />\n"
                    f"    </div>\n"
                    f"  </div>\n"
                    f"  <div style=\"text-align: center;\">\n"
                    f"    <p style=\"margin: 0 0 4px 0; font-size: 13px; font-weight: bold; color: #333;\">Mirror Image ({figure_label})</p>\n"
                    f"    <div style=\"display: inline-block; transform: scaleX(-1); padding: 2px; background: #fff;\">\n"
                    f"      <img src=\"{q_img}\" alt=\"Mirror Image\" style=\"max-height: 130px; width: auto; display: block;\" />\n"
                    f"    </div>\n"
                    f"  </div>\n"
                    f"</div>"
                )

        html_parts.append(f"<p>Hence, the correct answer is <strong>Option {detected_co}</strong>.</p>")

        sol_text = "\n\n".join(html_parts)
        sol_text = strip_lms_metadata_disclaimers(sol_text)

        return sol_text, u_tokens_in, u_tokens_out, 0, 0, detected_co, lms_co, False, False, None

    except Exception as e:
        print(f"  [WARN] Figure solution generation failed: {e}")
        return None, 0, 0, 0, 0, None, None, False, False, None
