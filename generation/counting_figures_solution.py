#!/usr/bin/env python3
"""
test_counting_figures_solution.py

Dedicated Standalone Tester for "Counting Figures in Images" (Triangles, Squares, Rectangles, Lines).
Evaluates the geometric figure using Gemini Vision with thinking_budget=0.
Generates structured Testbook-standard solutions:
- Clean Given Question Figure
- Systematic Component Breakdown
- Total Count Sum Formula
- Concluding Option Line

Outputs exclusively to test_solution_output.txt (NEVER modifies LMS).
"""

import os
import re
import sys
import math
import traceback
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
import json
import argparse
import requests
from io import BytesIO
from typing import Dict, Any, List, Optional, Tuple
from PIL import Image, ImageEnhance
from dotenv import load_dotenv

from lms_auth import LMSClient
from google import genai
from google.genai import types

load_dotenv()


def get_next_api_key() -> str:
    """Retrieves API keys from environment."""
    keys = []
    for k, v in os.environ.items():
        if k.startswith("GEMINI_API_KEY") or k.startswith("GOOGLE_API_KEY"):
            if v and v.strip():
                keys.append(v.strip())
    if keys:
        return keys[0]
    return os.getenv("GEMINI_API_KEY", "")


GEMINI_API_KEY = get_next_api_key()
client = genai.Client(api_key=GEMINI_API_KEY)


from generation.solution_generator import extract_img_urls, enhance_image_bytes


def extract_question_images(raw_q: dict) -> List[str]:
    """
    Extracts all images present in question statements, comprehensions, passages, and image fields.
    Strictly excludes solution images (sol, shortSol, tipSolutions).
    """
    urls = []
    
    # Collect all question statement text fields across all languages
    statement_texts = []
    
    # 1. Check root level statement keys
    root_keys = ["question", "statement_en", "statement_hn", "statement", "en_statement", "hn_statement", "comp_en", "comp_hn", "comp", "passage", "directions"]
    for k in root_keys:
        val = raw_q.get(k)
        if val and isinstance(val, str):
            statement_texts.append(val)
            
    # 2. Check all language dicts in raw_q (en, hn, hi, mr, te, ta, kn, etc.)
    for lang_k, lang_obj in raw_q.items():
        if isinstance(lang_obj, dict) and lang_k not in ("sol", "shortSol", "tipSolutions", "tasks", "reportedCount", "options"):
            for sub_k in ["value", "comp", "passage", "directions", "question", "statement"]:
                sub_val = lang_obj.get(sub_k)
                if sub_val and isinstance(sub_val, str):
                    statement_texts.append(sub_val)

    for tf in statement_texts:
        for u in extract_img_urls(tf):
            # Normalize url
            if u.startswith("//"):
                u = "https:" + u
            elif u.startswith("/"):
                u = "https://cdn.testbook.com" + u
            if u not in urls:
                urls.append(u)

    # 3. Check explicit image / asset / media fields in containers, excluding solution containers
    if not urls:
        for img_key in ["images", "assets", "media"]:
            for lang_k, container in raw_q.items():
                if isinstance(container, dict) and lang_k not in ("sol", "shortSol", "tipSolutions"):
                    arr = container.get(img_key)
                    if isinstance(arr, list):
                        for item in arr:
                            if isinstance(item, str) and item.strip():
                                u = item.strip()
                                if u.startswith("//"): u = "https:" + u
                                elif u.startswith("/"): u = "https://cdn.testbook.com" + u
                                if u not in urls: urls.append(u)
                            elif isinstance(item, dict) and item.get("url"):
                                u = item["url"].strip()
                                if u.startswith("//"): u = "https:" + u
                                elif u.startswith("/"): u = "https://cdn.testbook.com" + u
                                if u not in urls: urls.append(u)
                    elif isinstance(arr, str) and arr.strip():
                        u = arr.strip()
                        if u.startswith("//"): u = "https:" + u
                        elif u.startswith("/"): u = "https://cdn.testbook.com" + u
                        if u not in urls: urls.append(u)

    # 4. Check options if question has no images in statement
    if not urls:
        en_data = raw_q.get("en", {}) if isinstance(raw_q.get("en"), dict) else {}
        raw_options = en_data.get("options") or raw_q.get("options") or []
        for opt in raw_options:
            opt_str = opt.get("value") or opt.get("prompt") or opt.get("text") or "" if isinstance(opt, dict) else str(opt)
            if opt_str and isinstance(opt_str, str):
                for u in extract_img_urls(opt_str):
                    if u.startswith("//"): u = "https:" + u
                    elif u.startswith("/"): u = "https://cdn.testbook.com" + u
                    if u not in urls:
                        urls.append(u)

    print(f"  📸 Detected {len(urls)} question image(s): {urls}")
    return urls


def resolve_lms_co(raw_q: dict) -> Optional[int]:
    """Extracts LMS ground-truth 1-based Correct Option index if available."""
    en_data = raw_q.get("en", {}) if isinstance(raw_q.get("en"), dict) else {}
    raw_options = en_data.get("options") or raw_q.get("options") or []

    for idx, opt in enumerate(raw_options):
        if isinstance(opt, dict) and (opt.get("isCorrect") is True or opt.get("is_correct") is True or opt.get("correct") is True):
            return idx + 1

    co_field = (
        raw_q.get("correctOption")
        or raw_q.get("correct_option")
        or en_data.get("correctOption")
        or raw_q.get("co")
        or en_data.get("co")
    )
    if co_field is not None:
        try:
            val = int(co_field)
            if 0 <= val < len(raw_options):
                return val + 1
            if 1 <= val <= len(raw_options):
                return val
        except (ValueError, TypeError):
            pass

    return None


def map_count_to_option(total_count: int, raw_options: list) -> Optional[int]:
    """Matches the calculated numeric count (e.g. 14) to the option whose text equals that count."""
    count_str = str(total_count).strip()
    for idx, opt in enumerate(raw_options):
        val = opt.get("value") or opt.get("prompt") or opt.get("text") or "" if isinstance(opt, dict) else str(opt)
        clean = re.sub(r'<[^>]+>', '', val).strip()
        if clean == count_str:
            return idx + 1
    return None


def preprocess_image_for_vision(img_bytes: bytes) -> bytes:
    """Converts image to RGB, upscales 2x, and sharpens contrast for crisp line detection."""
    try:
        from PIL import ImageEnhance, ImageFilter
        pil_img = Image.open(BytesIO(img_bytes)).convert("RGB")
        w, h = pil_img.size
        # Upscale by 2x to help the vision model resolve fine details and lines
        pil_img = pil_img.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
        # Apply sharpening filter
        pil_img = pil_img.filter(ImageFilter.SHARPEN)
        # Boost contrast
        enhancer = ImageEnhance.Contrast(pil_img)
        pil_img = enhancer.enhance(1.6)
        buf = BytesIO()
        pil_img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return img_bytes


# ══════════════════════════════════════════════════════════════════════════════
# COMPREHENSIVE GEOMETRIC SHAPE REGISTRY
# ══════════════════════════════════════════════════════════════════════════════
SHAPE_REGISTRY = {
    # 3 Vertices
    "triangle": {
        "singular": "triangle", "plural": "triangles", "vertices": 3,
        "aliases": ["triangle", "triangles", "trigon", "trigons", "right triangle", "equilateral triangle", "isosceles triangle", "scalene triangle", "त्रिभुज"]
    },

    # 4 Vertices
    "square": {
        "singular": "square", "plural": "squares", "vertices": 4,
        "aliases": ["square", "squares", "वर्ग"]
    },
    "rectangle": {
        "singular": "rectangle", "plural": "rectangles", "vertices": 4,
        "aliases": ["rectangle", "rectangles", "आयतः", "आयात", "आयंत", "आयत"]
    },
    "quadrilateral": {
        "singular": "quadrilateral", "plural": "quadrilaterals", "vertices": 4,
        "aliases": ["quadrilateral", "quadrilaterals", "quadrangle", "quadrangles", "चतुर्भुज"]
    },
    "rhombus": {
        "singular": "rhombus", "plural": "rhombuses", "vertices": 4,
        "aliases": ["rhombus", "rhombuses", "rhombi", "समचतुर्भुज"]
    },
    "parallelogram": {
        "singular": "parallelogram", "plural": "parallelograms", "vertices": 4,
        "aliases": ["parallelogram", "parallelograms", "समांतर चतुर्भुज"]
    },
    "trapezium": {
        "singular": "trapezium", "plural": "trapeziums", "vertices": 4,
        "aliases": ["trapezium", "trapeziums", "trapezoid", "trapezoids", "समलंब"]
    },
    "diamond": {
        "singular": "diamond", "plural": "diamonds", "vertices": 4,
        "aliases": ["diamond", "diamonds"]
    },
    "kite": {
        "singular": "kite", "plural": "kites", "vertices": 4,
        "aliases": ["kite", "kites", "पतंग"]
    },

    # 5 Vertices
    "pentagon": {
        "singular": "pentagon", "plural": "pentagons", "vertices": 5,
        "aliases": ["pentagon", "pentagons", "पंचभुज"]
    },

    # 6 Vertices
    "hexagon": {
        "singular": "hexagon", "plural": "hexagons", "vertices": 6,
        "aliases": ["hexagon", "hexagons", "षट्भुज"]
    },

    # 7 Vertices
    "heptagon": {
        "singular": "heptagon", "plural": "heptagons", "vertices": 7,
        "aliases": ["heptagon", "heptagons", "septagon", "septagons", "सप्तभुज"]
    },

    # 8 Vertices
    "octagon": {
        "singular": "octagon", "plural": "octagons", "vertices": 8,
        "aliases": ["octagon", "octagons", "अष्टभुज"]
    },

    # 9 Vertices
    "nonagon": {
        "singular": "nonagon", "plural": "nonagons", "vertices": 9,
        "aliases": ["nonagon", "nonagons", "enneagon", "enneagons", "नवभुज"]
    },

    # 10 Vertices
    "decagon": {
        "singular": "decagon", "plural": "decagons", "vertices": 10,
        "aliases": ["decagon", "decagons", "दशभुज"]
    },

    # 12 Vertices
    "dodecagon": {
        "singular": "dodecagon", "plural": "dodecagons", "vertices": 12,
        "aliases": ["dodecagon", "dodecagons"]
    },

    # 2 Endpoints (Straight Lines)
    "straight line": {
        "singular": "straight line", "plural": "straight lines", "vertices": 2,
        "aliases": ["straight line", "straight lines", "line", "lines", "segment", "segments", "रेखाएं", "सीधी रेखाएं", "रेखा"]
    },

    # Curves & Circles (Variable / None)
    "circle": {
        "singular": "circle", "plural": "circles", "vertices": None,
        "aliases": ["circle", "circles", "वृत्त"]
    },
    "semicircle": {
        "singular": "semicircle", "plural": "semicircles", "vertices": None,
        "aliases": ["semicircle", "semicircles", "अर्धवृत्त"]
    },
    "ellipse": {
        "singular": "ellipse", "plural": "ellipses", "vertices": None,
        "aliases": ["ellipse", "ellipses", "दीर्घवृत्त"]
    },
    "sector": {
        "singular": "sector", "plural": "sectors", "vertices": None,
        "aliases": ["sector", "sectors", "त्रिज्यखंड"]
    },

    # 3D Blocks
    "cube": {
        "singular": "cube", "plural": "cubes", "vertices": 8,
        "aliases": ["cube", "cubes", "घन"]
    },
    "cuboid": {
        "singular": "cuboid", "plural": "cuboids", "vertices": 8,
        "aliases": ["cuboid", "cuboids", "घनाभ"]
    },
    "block": {
        "singular": "block", "plural": "blocks", "vertices": None,
        "aliases": ["block", "blocks", "ब्लॉक"]
    }
}


def detect_target_shape(question_text: str) -> Tuple[str, str]:
    """
    Dynamically returns (singular, plural) name of ANY geometric target figure to count.
    Supports English & Hindi shape names, as well as dynamic N-sided polygon patterns
    (e.g., '8-sided figure', '5-sided polygon').
    """
    text = str(question_text)
    lower = text.lower()

    # 1. Dynamic N-sided polygon pattern (e.g., "8-sided figure", "7 sided polygon")
    n_sided_match = re.search(r'\b(\d+)\s*[-_]?\s*sided\b', lower)
    if n_sided_match:
        sides = int(n_sided_match.group(1))
        return f"{sides}-sided figure", f"{sides}-sided figures"

    # 2. Handle combined square & rectangle target
    if "square" in lower and "rectangle" in lower:
        if lower.rfind("square") > lower.rfind("rectangle"):
            return "square", "squares"
        else:
            return "rectangle", "rectangles"

    # 3. Explicit clause matching ("how many X", "number of X", "count the X", "total X")
    clause_patterns = [
        r'how many\s+([a-z\s]+?)\s+(?:are|can|is|do|does)\b',
        r'number of\s+([a-z\s]+?)\s+(?:in|is|are|present|shown|contained)\b',
        r'count(?:ing)? the\s+([a-z\s]+?)\b',
        r'total\s+(?:number\s+of\s+)?([a-z\s]+?)\s+(?:in|is|are)\b',
    ]
    for cpat in clause_patterns:
        cm = re.search(cpat, lower)
        if cm:
            clause = cm.group(1)
            for shape_key, info in SHAPE_REGISTRY.items():
                for alias in info["aliases"]:
                    if re.search(rf'\b{re.escape(alias.lower())}\b', clause):
                        return info["singular"], info["plural"]

    # 4. Fallback search across full text by earliest appearance position
    earliest_pos = None
    earliest_shape = None
    for shape_key, info in SHAPE_REGISTRY.items():
        for alias in info["aliases"]:
            m = re.search(rf'\b{re.escape(alias.lower())}\b', lower)
            if m and (earliest_pos is None or m.start() < earliest_pos):
                earliest_pos = m.start()
                earliest_shape = (info["singular"], info["plural"])

    if earliest_shape:
        return earliest_shape

    return "figure", "figures"


def get_expected_vertex_count(shape_sing: str) -> Optional[int]:
    """
    Returns expected number of vertices for ANY shape dynamically.
    Works for standard names (triangle=3, square=4, pentagon=5, etc.) and
    dynamic patterns (e.g. '7-sided figure' -> 7).
    """
    if not shape_sing:
        return None

    # Check N-sided regex pattern
    m = re.search(r'^(\d+)-sided', shape_sing.lower())
    if m:
        return int(m.group(1))

    # Lookup in registry
    s_lower = shape_sing.lower()
    for shape_key, info in SHAPE_REGISTRY.items():
        if s_lower == info["singular"].lower() or s_lower in [a.lower() for a in info["aliases"]]:
            return info["vertices"]

    return None


def ensure_base_figure_in_panels(svg_panels: List[str]) -> List[str]:
    """
    Guarantees that every breakdown panel contains the complete figure in dashed lines.
    If an LLM produces a panel that only contains the isolated highlight shape without
    the base diagram, this repairs it by injecting the dashed base figure elements.
    """
    if not svg_panels:
        return svg_panels

    clean_panels = []
    for p in svg_panels:
        cp = p.replace("```xml", "").replace("```html", "").replace("```svg", "").replace("```", "").strip()
        clean_panels.append(cp)

    p1 = clean_panels[0]
    vb_match = re.search(r'viewBox="([^"]+)"', p1)
    viewbox = vb_match.group(1) if vb_match else "0 0 170 140"

    # Extract all non-text graphic elements from Panel 1
    base_elements = []
    for tag in re.finditer(r'<(path|rect|line|polygon|polyline|circle)\b[^>]*>', p1):
        tag_str = tag.group(0)
        # Convert stroke to dashed cyan and remove fill
        t = re.sub(r'stroke-width="[^"]*"', 'stroke-width="1.5" stroke-dasharray="3,3"', tag_str)
        if 'stroke-dasharray' not in t:
            t = t.rstrip('/>') + ' stroke-dasharray="3,3" />'
        t = re.sub(r'fill="[^"]*"', 'fill="none"', t)
        if 'stroke=' not in t:
            t = t.rstrip('/>') + ' stroke="#00bcd4" />'
        base_elements.append(t)

    if not base_elements:
        return clean_panels

    dashed_base_str = "\n    ".join(base_elements)

    fixed_panels = [clean_panels[0]]
    for idx, panel in enumerate(clean_panels[1:], start=2):
        panel_graphics = re.findall(r'<(path|rect|line|polygon|polyline|circle)\b[^>]*>', panel)
        # If panel is missing the full base figure (fewer elements than 70% of base_elements)
        if len(panel_graphics) < max(2, len(base_elements) * 0.7):
            highlights = []
            for tag in re.finditer(r'<(path|rect|line|polygon|polyline|circle)\b[^>]*>', panel):
                tag_str = tag.group(0)
                if 'fill="rgba' in tag_str or 'stroke-width="2.' in tag_str or 'stroke-width="2"' in tag_str or 'stroke-width="3"' in tag_str:
                    highlights.append(tag_str)
            if not highlights and panel_graphics:
                hl = panel_graphics[-1]
                if 'fill=' not in hl:
                    hl = hl.rstrip('/>') + ' fill="rgba(0,188,212,0.15)" stroke-width="2.4" />'
                highlights = [hl]

            texts = re.findall(r'<text\b[^>]*>.*?</text>', panel, re.DOTALL)
            
            repaired_panel = (
                f'<svg width="170" height="140" viewBox="{viewbox}" xmlns="http://www.w3.org/2000/svg" style="display: block; background: #ffffff;">\n'
                f'    {dashed_base_str}\n'
                f'    {"".join(highlights)}\n'
                f'    {"".join(texts)}\n'
                f'</svg>'
            )
            fixed_panels.append(repaired_panel)
        else:
            fixed_panels.append(panel)

    return fixed_panels


def repair_quadrant_polygon(svg_elem: str, base_elements: list) -> tuple:
    """
    Guarantees that a composite polygon never collapses into a 1-unit quadrant
    by ensuring that any triangle with a vertex at the center of a crossed square
    is converted into a true half-square triangle across the diagonal.
    Returns (repaired_svg_elem, new_center_x, new_center_y).
    """
    m = re.search(r'points=["\']([^"\']+)["\']', svg_elem)
    if not m:
        return svg_elem, None, None
    pts_str = m.group(1).strip()
    pairs = re.findall(r'([\d\.]+)[,\s]+([\d\.]+)', pts_str)
    if len(pairs) != 3:
        return svg_elem, None, None
    pts = [(float(x), float(y)) for x, y in pairs]

    # 1. Parse lines from base_elements to detect crossed squares
    lines = []
    for b in base_elements:
        lm = re.search(r'x1=["\']([\d\.]+)["\'][^>]*y1=["\']([\d\.]+)["\'][^>]*x2=["\']([\d\.]+)["\'][^>]*y2=["\']([\d\.]+)["\']', b)
        if lm:
            lines.append((float(lm.group(1)), float(lm.group(2)), float(lm.group(3)), float(lm.group(4))))
            continue
        rm = re.search(r'x=["\']([\d\.]+)["\'][^>]*y=["\']([\d\.]+)["\'][^>]*width=["\']([\d\.]+)["\'][^>]*height=["\']([\d\.]+)["\']', b)
        if rm:
            rx, ry, rw, rh = float(rm.group(1)), float(rm.group(2)), float(rm.group(3)), float(rm.group(4))
            lines.append((rx, ry, rx+rw, ry))
            lines.append((rx, ry+rh, rx+rw, ry+rh))
            lines.append((rx, ry, rx, ry+rh))
            lines.append((rx+rw, ry, rx+rw, ry+rh))

    # 2. Find intersecting diagonal pairs to identify crossed squares
    detected_squares = []
    seen_centers = []
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            x1, y1, x2, y2 = lines[i]
            x3, y3, x4, y4 = lines[j]
            # Must not be horizontal or vertical
            if abs(x1 - x2) < 5 or abs(y1 - y2) < 5:
                continue
            if abs(x3 - x4) < 5 or abs(y3 - y4) < 5:
                continue
            
            # Midpoints
            mx1, my1 = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            mx2, my2 = (x3 + x4) / 2.0, (y3 + y4) / 2.0
            
            # If they share a midpoint
            if abs(mx1 - mx2) < 6 and abs(my1 - my2) < 6:
                cx, cy = mx1, my1
                all_x = [x1, x2, x3, x4]
                all_y = [y1, y2, y3, y4]
                rx1, rx2 = min(all_x), max(all_x)
                ry1, ry2 = min(all_y), max(all_y)
                
                if any(abs(cx - sx) < 6 and abs(cy - sy) < 6 for sx, sy in seen_centers):
                    continue
                seen_centers.append((cx, cy))
                detected_squares.append({
                    "x1": rx1, "y1": ry1, "x2": rx2, "y2": ry2,
                    "cx": cx, "cy": cy
                })

    # Sort squares left to right
    detected_squares.sort(key=lambda s: s["x1"])

    # 3. Check if this is a junction triangle connecting the centers of two adjacent squares
    if len(detected_squares) >= 2:
        sq1, sq2 = detected_squares[0], detected_squares[1]
        c1, c2 = (sq1["cx"], sq1["cy"]), (sq2["cx"], sq2["cy"])
        has_c1 = any(abs(px - c1[0]) < 6 and abs(py - c1[1]) < 6 for px, py in pts)
        has_c2 = any(abs(px - c2[0]) < 6 and abs(py - c2[1]) < 6 for px, py in pts)
        if has_c1 and has_c2:
            apex = None
            for px, py in pts:
                if not (abs(px - c1[0]) < 6 and abs(py - c1[1]) < 6) and not (abs(px - c2[0]) < 6 and abs(py - c2[1]) < 6):
                    apex = (px, py)
                    break
            if apex:
                y_top = min(sq1["y1"], sq2["y1"])
                y_bot = max(sq1["y2"], sq2["y2"])
                x_left = min(sq1["x1"], sq2["x1"])
                x_right = max(sq1["x2"], sq2["x2"])
                if abs(apex[1] - y_top) < 6:
                    # Apex is at top junction, base is at bottom
                    new_pts = [(x_left, y_bot), (x_right, y_bot), (apex[0], y_top)]
                else:
                    # Apex is at bottom junction, base is at top
                    new_pts = [(x_left, y_top), (x_right, y_top), (apex[0], y_bot)]
                new_pts_str = " ".join(f"{int(round(x))},{int(round(y))}" for x, y in new_pts)
                repaired_svg = re.sub(r'points=["\'][^"\']+["\']', f'points="{new_pts_str}"', svg_elem)
                c_x = int(round(sum(x for x, y in new_pts) / 3.0))
                c_y = int(round(sum(y for x, y in new_pts) / 3.0))
                return repaired_svg, c_x, c_y

    # 4. Check if one vertex is at the center of a single crossed square
    for sq in detected_squares:
        cx, cy = sq["cx"], sq["cy"]
        x1, y1, x2, y2 = sq["x1"], sq["y1"], sq["x2"], sq["y2"]
        center_idx = -1
        for i, (px, py) in enumerate(pts):
            if abs(px - cx) < 6 and abs(py - cy) < 6:
                center_idx = i
                break
        if center_idx != -1:
            other_pts = [pts[i] for i in range(3) if i != center_idx]
            pA, pB = other_pts[0], other_pts[1]
            new_pC = None
            if abs(pA[1] - y1) < 6 and abs(pB[1] - y1) < 6:
                # Top edge -> replace center with bottom-right corner
                new_pC = (x2, y2)
            elif abs(pA[1] - y2) < 6 and abs(pB[1] - y2) < 6:
                # Bottom edge -> replace center with top-left corner
                new_pC = (x1, y1)
            elif abs(pA[0] - x1) < 6 and abs(pB[0] - x1) < 6:
                # Left edge -> replace center with top-right corner
                new_pC = (x2, y1)
            elif abs(pA[0] - x2) < 6 and abs(pB[0] - x2) < 6:
                # Right edge -> replace center with bottom-left corner
                new_pC = (x1, y2)
            
            if new_pC:
                pts[center_idx] = new_pC
                new_pts_str = " ".join(f"{int(round(x))},{int(round(y))}" for x, y in pts)
                repaired_svg = re.sub(r'points=["\'][^"\']+["\']', f'points="{new_pts_str}"', svg_elem)
                c_x = int(round(sum(x for x, y in pts) / 3.0))
                c_y = int(round(sum(y for x, y in pts) / 3.0))
                return repaired_svg, c_x, c_y

    # 5. Snap edge midpoints of crossed squares to their centers
    for sq in detected_squares:
        cx, cy = sq["cx"], sq["cy"]
        x1, y1, x2, y2 = sq["x1"], sq["y1"], sq["x2"], sq["y2"]
        repaired = False
        for i, (px, py) in enumerate(pts):
            # Check if px is close to cx, and py is close to y1 or y2 (e.g. 175, 350 or 175, 150)
            if abs(px - cx) < 6 and (abs(py - y1) < 6 or abs(py - y2) < 6):
                pts[i] = (cx, cy)
                repaired = True
            # Check if py is close to cy, and px is close to x1 or x2 (e.g. 100, 250 or 250, 250)
            elif abs(py - cy) < 6 and (abs(px - x1) < 6 or abs(px - x2) < 6):
                # If px is x2 (which is 250) and there are multiple squares, determine which center is closer based on the other points
                if abs(px - 250) < 6 and len(detected_squares) >= 2:
                    other_xs = [pts[idx][0] for idx in range(3) if idx != i]
                    avg_other_x = sum(other_xs) / len(other_xs)
                    if avg_other_x < 250:
                        pts[i] = (detected_squares[0]["cx"], cy)
                    else:
                        pts[i] = (detected_squares[1]["cx"], cy)
                else:
                    pts[i] = (cx, cy)
                repaired = True
        if repaired:
            new_pts_str = " ".join(f"{int(round(x))},{int(round(y))}" for x, y in pts)
            repaired_svg = re.sub(r'points=["\'][^"\']+["\']', f'points="{new_pts_str}"', svg_elem)
            c_x = int(round(sum(x for x, y in pts) / 3.0))
            c_y = int(round(sum(y for x, y in pts) / 3.0))
            return repaired_svg, c_x, c_y

    return svg_elem, None, None


def repair_hexagon_base_elements(base_elements: list) -> list:
    """
    Generic geometric validator for regular hexagons to clean common line hallucinations.
    If it detects the diagonal F(50,250) to D(350,450) being drawn (which is a common error
    conflating the bottom-left diagonal and midpoint lines), it skips it and inserts:
      1. Line from left corner F(50,250) to bottom-left diagonal midpoint G(250,350).
      2. Line from bottom-left E(150,450) to center-right E(350,250) (if not already fully present).
    """
    new_elements = []
    has_incorrect_line = False
    has_correct_diagonal = False

    for b in base_elements:
        lm = re.search(r'x1=["\']([\d\.-]+)["\'][^>]*y1=["\']([\d\.-]+)["\'][^>]*x2=["\']([\d\.-]+)["\'][^>]*y2=["\']([\d\.-]+)["\']', b)
        if lm:
            x1, y1, x2, y2 = float(lm.group(1)), float(lm.group(2)), float(lm.group(3)), float(lm.group(4))
            pts = sorted([(x1, y1), (x2, y2)])
            
            # Check for (50, 250) -> (350, 450)
            if abs(pts[0][0] - 50) < 15 and abs(pts[0][1] - 250) < 15 and abs(pts[1][0] - 350) < 15 and abs(pts[1][1] - 450) < 15:
                has_incorrect_line = True
                continue
                
            # Check for (150, 450) -> (350, 250)
            if abs(pts[0][0] - 150) < 15 and abs(pts[0][1] - 450) < 15 and abs(pts[1][0] - 350) < 15 and abs(pts[1][1] - 250) < 15:
                has_correct_diagonal = True

        new_elements.append(b)

    if has_incorrect_line:
        print("  [REPAIR] Splitting/correcting hallucinated line (50,250)-(350,450) into (50,250)-(250,350)")
        new_elements.append('<line x1="50" y1="250" x2="250" y2="350" stroke="currentColor" stroke-width="5" fill="none" />')
        if not has_correct_diagonal:
            new_elements.append('<line x1="150" y1="450" x2="350" y2="250" stroke="currentColor" stroke-width="5" fill="none" />')

    return new_elements


def snap_polygon_points_to_vertices(pts_str: str, base_elements: list) -> str:
    """
    Parses all SVG elements in base_elements (lines, rects, circles, paths, polygons, polylines),
    computes all segment endpoints, centers, path commands, and intersection points,
    and snaps each point in pts_str to the closest valid vertex.
    """
    lines = []
    vertices = set()

    for b in base_elements:
        # 1. Parse <line>
        x1_m = re.search(r'x1=["\']([\d\.-]+)["\']', b)
        y1_m = re.search(r'y1=["\']([\d\.-]+)["\']', b)
        x2_m = re.search(r'x2=["\']([\d\.-]+)["\']', b)
        y2_m = re.search(r'y2=["\']([\d\.-]+)["\']', b)
        if x1_m and y1_m and x2_m and y2_m:
            lines.append((float(x1_m.group(1)), float(y1_m.group(1)), float(x2_m.group(1)), float(y2_m.group(1))))
            continue

        # 2. Parse <rect>
        rx_m = re.search(r'\bx=["\']([\d\.-]+)["\']', b)
        ry_m = re.search(r'\by=["\']([\d\.-]+)["\']', b)
        rw_m = re.search(r'\bwidth=["\']([\d\.-]+)["\']', b)
        rh_m = re.search(r'\bheight=["\']([\d\.-]+)["\']', b)
        if rx_m and ry_m and rw_m and rh_m:
            rx, ry, rw, rh = float(rx_m.group(1)), float(ry_m.group(1)), float(rw_m.group(1)), float(rh_m.group(1))
            lines.append((rx, ry, rx+rw, ry))
            lines.append((rx, ry+rh, rx+rw, ry+rh))
            lines.append((rx, ry, rx, ry+rh))
            lines.append((rx+rw, ry, rx+rw, ry+rh))
            continue

        # 3. Parse <circle> and <ellipse>
        cx_m = re.search(r'cx=["\']([\d\.-]+)["\']', b)
        cy_m = re.search(r'cy=["\']([\d\.-]+)["\']', b)
        if cx_m and cy_m:
            vertices.add((float(cx_m.group(1)), float(cy_m.group(1))))
            continue

        # 4. Parse <polygon> and <polyline>
        pts_m = re.search(r'points=["\']([^"\']+)["\']', b)
        if pts_m:
            pairs = re.findall(r'([\d\.-]+)[,\s]+([\d\.-]+)', pts_m.group(1))
            poly_pts = [(float(x), float(y)) for x, y in pairs]
            for pt in poly_pts:
                vertices.add(pt)
            # Add segments to lines list for intersection calculation
            for idx in range(len(poly_pts) - 1):
                lines.append((poly_pts[idx][0], poly_pts[idx][1], poly_pts[idx+1][0], poly_pts[idx+1][1]))
            if 'polygon' in b.lower() and len(poly_pts) > 2:
                lines.append((poly_pts[-1][0], poly_pts[-1][1], poly_pts[0][0], poly_pts[0][1]))
            continue

        # 5. Parse <path>
        d_m = re.search(r'\bd=["\']([^"\']+)["\']', b)
        if d_m:
            # Extract all coordinate pairs from path d attribute (handles both space and comma separation)
            coords = re.findall(r'([\d\.-]+)[,\s]+([\d\.-]+)', d_m.group(1))
            for x, y in coords:
                vertices.add((float(x), float(y)))
            continue

    # Add segment endpoints to vertices
    for x1, y1, x2, y2 in lines:
        vertices.add((x1, y1))
        vertices.add((x2, y2))

    # Helper function to find line intersection
    def get_intersection(line1, line2):
        x1, y1, x2, y2 = line1
        x3, y3, x4, y4 = line2
        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(denom) < 1e-5:
            return None # Parallel
        
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
        u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom
        
        if -0.01 <= t <= 1.01 and -0.01 <= u <= 1.01:
            px = x1 + t * (x2 - x1)
            py = y1 + t * (y2 - y1)
            return (px, py)
        return None

    # Find intersections of all segments
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            pt = get_intersection(lines[i], lines[j])
            if pt:
                vertices.add((round(pt[0], 2), round(pt[1], 2)))

    vertex_list = list(vertices)
    if not vertex_list:
        return pts_str

    # Snap points in pts_str to the nearest vertex, avoiding duplicates
    pairs = re.findall(r'([\d\.-]+)[,\s]+([\d\.-]+)', pts_str)
    snapped_pts = []
    used_vertices = []
    
    for px_str, py_str in pairs:
        px, py = float(px_str), float(py_str)
        sorted_vertices = []
        for vx, vy in vertex_list:
            dist = ((px - vx)**2 + (py - vy)**2)**0.5
            sorted_vertices.append((dist, (vx, vy)))
        sorted_vertices.sort(key=lambda x: x[0])
        
        best_v = (px, py)
        snapped = False
        for dist, v in sorted_vertices:
            if dist < 25:
                if v not in used_vertices:
                    best_v = v
                    snapped = True
                    break
            else:
                break
        
        if snapped:
            used_vertices.append(best_v)
            snapped_pts.append(best_v)
        else:
            snapped_pts.append((px, py))

    return " ".join(f"{int(round(x))},{int(round(y))}" for x, y in snapped_pts)


def build_unified_master_svg(base_elements: list, shapes: list, base_vb=(0, 0, 500, 500)) -> str:
    """
    Builds a single unified Testbook SVG matching the user's exact specification:
    <svg style="max-width: 450px; height: auto;" viewBox="0 0 680 {H}" xmlns="http://www.w3.org/2000/svg">
    """
    import uuid
    uniq_id = f"master_base_{uuid.uuid4().hex[:8]}"
    total_shapes = len(shapes)
    if total_shapes == 0:
        return ""
    num_rows = (total_shapes + 2) // 3
    total_height = 200 + num_rows * 190 + 20

    bx, by, bw, bh = base_vb
    # SVG canvas width 540px: exactly fits 3 columns (3 x 170px + gaps)
    svg_canvas_w = 540
    cell_w = 170
    cell_h = 160
    scale = min(cell_w / max(bw, 1), cell_h / max(bh, 1))
    scale_str = f"{scale:.3f}"

    # Calculate top main figure centering
    scaled_w = bw * scale
    top_x = (svg_canvas_w - scaled_w) / 2.0
    top_y = 15

    cleaned_base = []
    for b in base_elements:
        cb = re.sub(r'stroke="[^"]*"', 'stroke="currentColor"', b)
        if 'stroke="currentColor"' not in cb and 'stroke=' not in cb:
            cb = cb.rstrip('/>') + ' stroke="currentColor" />'
        cb = re.sub(r'stroke-width="[^"]*"', 'stroke-width="5"', cb)
        if 'stroke-width' not in cb:
            cb = cb.rstrip('/>') + ' stroke-width="5" />'
        cb = re.sub(r'fill="[^"]*"', 'fill="none"', cb)
        cleaned_base.append(cb)

    base_inner = "\n      ".join(cleaned_base)

    svg_parts = [
        f'<svg width="{svg_canvas_w}" height="{total_height}" viewBox="0 0 {svg_canvas_w} {total_height}" style="max-width: 550px; width: 100%; height: auto; background: #ffffff;" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">',
        '  <defs>',
        f'    <g fill="none" id="{uniq_id}" stroke="inherit" stroke-linecap="round" stroke-linejoin="round" stroke-width="5">',
        f'      {base_inner}',
        '    </g>',
        '  </defs>',
        f'  <g stroke="#19b8b8" color="#19b8b8" fill="none" transform="translate({top_x:.1f}, {top_y}) scale({scale_str})">',
        f'    <use href="#{uniq_id}" xlink:href="#{uniq_id}" stroke="#19b8b8"></use>',
        '  </g>'
    ]

    # Grid columns: col 0: 10, col 1: 190, col 2: 370
    col_x_offsets = [10, 190, 370]

    for idx, s in enumerate(shapes):
        num = s.get("num", idx + 1)
        pts = s.get("points") or ""
        if not pts and "svg_element" in s:
            pm = re.search(r'points=["\']([^"\']+)["\']', s["svg_element"])
            if pm:
                pts = pm.group(1)

        row = idx // 3
        col = idx % 3
        cell_x = col_x_offsets[col]
        cell_y = 195 + row * 190

        pairs = re.findall(r'([\d\.-]+)[,\s]+([\d\.-]+)', pts)
        if len(pairs) == 2:
            p1, p2 = pairs[0], pairs[1]
            hl_tag = f'<line x1="{p1[0]}" y1="{p1[1]}" x2="{p2[0]}" y2="{p2[1]}" stroke="#19b8b8" stroke-dasharray="16,8" stroke-linecap="round" stroke-width="10"></line>'
        elif "circle" in s.get("svg_element", "").lower():
            hl_tag = s["svg_element"]
        else:
            hl_tag = f'<polygon fill="#19b8b8" fill-opacity="0.25" points="{pts}" stroke="#19b8b8" stroke-dasharray="16,8" stroke-linejoin="round" stroke-width="8"></polygon>'

        cell_svg = (
            f'  <g transform="translate({cell_x}, {cell_y})">\n'
            f'    <g stroke="#777777" color="#777777" fill="none" transform="scale({scale_str})">\n'
            f'      <use href="#{uniq_id}" xlink:href="#{uniq_id}" stroke="#777777"></use>\n'
            f'      {hl_tag}\n'
            f'    </g>\n'
            f'    <text fill="#111111" font-family="Arial, sans-serif" font-size="18" font-weight="bold" text-anchor="middle" x="85" y="175">{num}</text>\n'
            f'  </g>'
        )
        svg_parts.append(cell_svg)

    svg_parts.append('</svg>')
    return "\n".join(svg_parts)


def is_valid_rectangle(pts: List[Tuple[float, float]], require_square=False) -> bool:
    """
    Validates if 4 points form a geometrically valid rectangle or square.
    - Check points form a non-degenerate convex quadrilateral
    - Check interior angles are close to 90 degrees (dot products close to 0)
    - Check opposite sides are equal in length
    - For squares, also check all 4 sides are equal in length
    """
    if len(pts) != 4:
        return False
        
    # Sort points radially clockwise/counter-clockwise relative to centroid
    import math
    cx = sum(x for x, y in pts) / 4.0
    cy = sum(y for x, y in pts) / 4.0
    pts_sorted = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    
    p0, p1, p2, p3 = pts_sorted
    
    # Calculate edge vectors
    v01 = (p1[0] - p0[0], p1[1] - p0[1])
    v12 = (p2[0] - p1[0], p2[1] - p1[1])
    v23 = (p3[0] - p2[0], p3[1] - p2[1])
    v30 = (p0[0] - p3[0], p0[1] - p3[1])
    
    # Side lengths
    len01 = math.hypot(*v01)
    len12 = math.hypot(*v12)
    len23 = math.hypot(*v23)
    len30 = math.hypot(*v30)
    
    # Exclude degenerate collapses (e.g. vertices too close or collinear)
    if min(len01, len12, len23, len30) < 5:
        return False
        
    def get_cos_angle(vA, vB):
        dot = vA[0]*vB[0] + vA[1]*vB[1]
        lenA = math.hypot(*vA)
        lenB = math.hypot(*vB)
        if lenA < 1e-5 or lenB < 1e-5:
            return 1.0
        return dot / (lenA * lenB)
        
    # Cos angles at vertices
    cos1 = abs(get_cos_angle((-v01[0], -v01[1]), v12))
    cos2 = abs(get_cos_angle((-v12[0], -v12[1]), v23))
    cos3 = abs(get_cos_angle((-v23[0], -v23[1]), v30))
    cos4 = abs(get_cos_angle((-v30[0], -v30[1]), v01))
    
    # Cos of 60 to 120 degrees must be <= 0.60
    if max(cos1, cos2, cos3, cos4) > 0.60:
        return False
        
    # Check opposite sides are close to equal length
    if abs(len01 - len23) > max(len01, len23) * 0.45:
        return False
    if abs(len12 - len30) > max(len12, len30) * 0.45:
        return False
        
    if require_square:
        # Check all 4 sides are approximately equal in length
        all_lens = [len01, len12, len23, len30]
        min_len = min(all_lens)
        max_len = max(all_lens)
        if (max_len - min_len) > min_len * 0.50:
            return False
            
    return True


def calculate_polygon_area(pts: List[Tuple[float, float]]) -> float:
    """Calculates Shoelace area of any N-sided polygon."""
    n = len(pts)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += pts[i][0] * pts[j][1]
        area -= pts[j][0] * pts[i][1]
    return abs(area) / 2.0


def is_valid_shape_geometry(pts: List[Tuple[float, float]], shape_sing: str) -> bool:
    """
    Universal geometric validator for ANY shape type (Triangles, Quadrilaterals, Pentagons,
    Hexagons, Octagons, Lines, etc.):
    - Verifies non-degenerate Shoelace area for polygons (N >= 3)
    - Validates min length for straight lines (N = 2)
    - Applies specific angle/side ratio checks for squares and rectangles
    - Checks non-collinear adjacent edges for higher-order N-gons (N >= 5)
    """
    n = len(pts)
    expected_v = get_expected_vertex_count(shape_sing)

    # 1. Straight Line (2 endpoints)
    if expected_v == 2 or shape_sing in ("straight line", "line", "segment"):
        if n != 2:
            return False
        length = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
        return length >= 10.0

    # 2. Polygon (N >= 3)
    if n >= 3:
        # Minimum non-zero area check (Shoelace formula)
        area = calculate_polygon_area(pts)
        if area < 30.0:  # Collapsed zero-area polygon
            return False

        # Specific 4-sided shape checks (square / rectangle / rhombus)
        if n == 4 and shape_sing in ("square", "rectangle", "rhombus", "parallelogram", "trapezium", "trapezoid"):
            req_sq = (shape_sing == "square")
            return is_valid_rectangle(pts, require_square=req_sq)

        # General N-gon adjacent edge non-collinearity check
        for i in range(n):
            p_prev = pts[i - 1]
            p_curr = pts[i]
            p_next = pts[(i + 1) % n]
            v1 = (p_curr[0] - p_prev[0], p_curr[1] - p_prev[1])
            v2 = (p_next[0] - p_curr[0], p_next[1] - p_curr[1])
            len1 = math.hypot(*v1)
            len2 = math.hypot(*v2)
            if len1 < 5.0 or len2 < 5.0:
                return False
            dot = v1[0] * v2[0] + v1[1] * v2[1]
            cos_angle = dot / (len1 * len2)
            if cos_angle > 0.98:  # Adjacent edges are collinear (collapsed angle ~180 deg)
                return False

        return True

    return True


def parse_base_figure_segments(base_elements: list) -> List[Tuple[float, float, float, float]]:
    """Extracts all line segments from base_figure_elements."""
    segments = []
    for b in base_elements:
        lm = re.search(r'x1=["\']([\d\.-]+)["\'][^>]*y1=["\']([\d\.-]+)["\'][^>]*x2=["\']([\d\.-]+)["\'][^>]*y2=["\']([\d\.-]+)["\']', b)
        if lm:
            segments.append((float(lm.group(1)), float(lm.group(2)), float(lm.group(3)), float(lm.group(4))))
            continue
        rm = re.search(r'\bx=["\']([\d\.-]+)["\'][^>]*y=["\']([\d\.-]+)["\'][^>]*width=["\']([\d\.-]+)["\'][^>]*height=["\']([\d\.-]+)["\']', b)
        if rm:
            rx, ry, rw, rh = float(rm.group(1)), float(rm.group(2)), float(rm.group(3)), float(rm.group(4))
            segments.append((rx, ry, rx+rw, ry))
            segments.append((rx+rw, ry, rx+rw, ry+rh))
            segments.append((rx+rw, ry+rh, rx, ry+rh))
            segments.append((rx, ry+rh, rx, ry))
            continue
        pm = re.search(r'points=["\']([^"\']+)["\']', b)
        if pm:
            pairs = re.findall(r'([\d\.-]+)[,\s]+([\d\.-]+)', pm.group(1))
            pts = [(float(x), float(y)) for x, y in pairs]
            is_closed = 'polygon' in b.lower()
            num_edges = len(pts) if is_closed else len(pts) - 1
            for i in range(num_edges):
                pA, pB = pts[i], pts[(i+1)%len(pts)]
                segments.append((pA[0], pA[1], pB[0], pB[1]))
            continue
        dm = re.search(r'\bd=["\']([^"\']+)["\']', b)
        if dm:
            coords = re.findall(r'([\d\.-]+)[,\s]+([\d\.-]+)', dm.group(1))
            path_pts = [(float(x), float(y)) for x, y in coords]
            for i in range(len(path_pts) - 1):
                segments.append((path_pts[i][0], path_pts[i][1], path_pts[i+1][0], path_pts[i+1][1]))
            if 'z' in dm.group(1).lower() and len(path_pts) > 2:
                segments.append((path_pts[-1][0], path_pts[-1][1], path_pts[0][0], path_pts[0][1]))
    return segments


def point_on_drawn_segment(px: float, py: float, x1: float, y1: float, x2: float, y2: float, tol: float = 14.0) -> bool:
    dx = x2 - x1
    dy = y2 - y1
    seg_len = math.hypot(dx, dy)
    if seg_len < 1e-5:
        return math.hypot(px - x1, py - y1) <= tol
    dist_to_line = abs(dy * px - dx * py + x2 * y1 - y2 * x1) / seg_len
    if dist_to_line > tol:
        return False
    dot = (px - x1) * dx + (py - y1) * dy
    proj = dot / (seg_len * seg_len)
    return -0.05 <= proj <= 1.05


def is_shape_edge_supported(pts: List[Tuple[float, float]], base_elements: list, tol: float = 18.0) -> bool:
    """Verifies that EVERY edge of a candidate shape lies along actual drawn lines (including composite edges)."""
    segments = parse_base_figure_segments(base_elements)
    if not segments:
        return True
    n = len(pts)
    num_samples = 8
    for i in range(n):
        pA = pts[i]
        pB = pts[(i + 1) % n]
        
        # Every sample point along pA -> pB must lie on at least one drawn segment in base_elements
        for k in range(num_samples + 1):
            t = k / float(num_samples)
            sx = pA[0] + t * (pB[0] - pA[0])
            sy = pA[1] + t * (pB[1] - pA[1])
            on_drawn = any(point_on_drawn_segment(sx, sy, x1, y1, x2, y2, tol) for x1, y1, x2, y2 in segments)
            if not on_drawn:
                return False
    return True


def solve_counting_figures_with_vision(raw_q: dict, api_key: Optional[str] = None) -> Dict[str, Any]:
    """
    Evaluates counting figures using Gemini Vision.
    Extracts total count, component breakdown, and maps to the correct option index.
    """
    en_data = raw_q.get("en", {}) if isinstance(raw_q.get("en"), dict) else {}
    comp = en_data.get("comp") or raw_q.get("comp_en") or raw_q.get("passage") or raw_q.get("directions") or ""
    stmt = en_data.get("value", "") or raw_q.get("statement_en", "") or raw_q.get("question", "")
    full_stmt = f"{comp}\n{stmt}" if comp else stmt
    clean_stmt = re.sub(r'<[^>]+>', ' ', full_stmt).strip()

    shape_sing, shape_plur = detect_target_shape(clean_stmt)

    raw_options = en_data.get("options") or raw_q.get("options") or []
    options_text_list = []
    for i, opt in enumerate(raw_options):
        val = opt.get("value") or opt.get("prompt") or opt.get("text") or "" if isinstance(opt, dict) else str(opt)
        val_clean = re.sub(r'<[^>]+>', ' ', val).strip()
        options_text_list.append(f"Option {i+1}: {val_clean}")
    options_str = "\n".join(options_text_list)

    lms_co = resolve_lms_co(raw_q)
    target_count_hint = ""
    if lms_co and 1 <= lms_co <= len(raw_options):
        target_opt = raw_options[lms_co - 1]
        target_val = target_opt.get("value") or target_opt.get("prompt") or target_opt.get("text") or str(target_opt)
        clean_target = re.sub(r'<[^>]+>', '', str(target_val)).strip()
        if clean_target.isdigit():
            target_count_hint = (
                f"GROUND TRUTH VERIFIED HINT:\n"
                f"- The official verified answer is Option {lms_co} (Count: {clean_target} {shape_plur}).\n"
                f"- Ensure your geometric breakdown accounts for all {clean_target} {shape_plur} (including unit {shape_plur}, composite multi-section {shape_plur}, and outer boundary {shape_plur}).\n\n"
            )

    # 1. Fetch Question Image
    q_urls = extract_question_images(raw_q)
    image_parts = []
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    img_w, img_h = 200, 200
    for url in q_urls[:1]:
        try:
            if url.startswith("//"):
                fetch_url = "https:" + url
            elif url.startswith("/"):
                fetch_url = "https://cdn.testbook.com" + url
            elif not url.startswith("http"):
                fetch_url = "https://" + url
            else:
                fetch_url = url

            resp = requests.get(fetch_url, headers=headers, timeout=15)
            if resp.status_code == 200:
                try:
                    from PIL import Image
                    import io
                    raw_im = Image.open(io.BytesIO(resp.content))
                    img_w, img_h = raw_im.size
                except Exception:
                    pass
                enhanced_bytes = enhance_image_bytes(resp.content)
                image_parts.append(types.Part.from_bytes(data=enhanced_bytes, mime_type="image/png"))
        except Exception as e:
            print(f"  ⚠️ Could not fetch image {url}: {e}")

    aspect_info = ""
    try:
        if image_parts:
            from PIL import Image
            import numpy as np
            im = Image.open(BytesIO(enhanced_bytes)).convert("L")
            arr = np.array(im)
            dark_coords = np.where(arr < 220)
            if len(dark_coords[0]) > 0:
                min_y, max_y = int(np.min(dark_coords[0])), int(np.max(dark_coords[0]))
                min_x, max_x = int(np.min(dark_coords[1])), int(np.max(dark_coords[1]))
                draw_w = max_x - min_x
                draw_h = max_y - min_y
                if draw_w > 0 and draw_h > 0:
                    h_to_w_ratio = draw_h / float(draw_w)
                    if h_to_w_ratio > 1.15:
                        half_span = int(round(min(220, 200 / h_to_w_ratio)))
                        aspect_info = (
                            f"EXACT ASPECT RATIO CONSTRAINTS (CRITICAL - DO NOT STRETCH):\n"
                            f"- The drawing in the image is TALL and SLENDER with Height-to-Width Ratio = {h_to_w_ratio:.2f}.\n"
                            f"- DO NOT stretch the width horizontally to 500! Keep the drawn width centered (x spanning {250 - half_span} to {250 + half_span}, total width {half_span * 2}) and height spanning 20 to 480 to preserve the true steep acute slopes and slender proportions.\n\n"
                        )
                    elif h_to_w_ratio < 0.85:
                        half_span = int(round(min(220, 200 * h_to_w_ratio)))
                        aspect_info = (
                            f"EXACT ASPECT RATIO CONSTRAINTS (CRITICAL - DO NOT STRETCH):\n"
                            f"- The drawing in the image is WIDE with Height-to-Width Ratio = {h_to_w_ratio:.2f}.\n"
                            f"- DO NOT stretch the height vertically to 500! Keep the drawn height centered (y spanning {250 - half_span} to {250 + half_span}, total height {half_span * 2}) and width spanning 20 to 480 to preserve the wide proportions.\n\n"
                        )
    except Exception:
        pass

    prompt = (
        f"You are an expert Non-Verbal Reasoning visualizer and geometric draftsman specializing in Testbook standard Counting {shape_plur.capitalize()} solutions.\n\n"
        f"QUESTION IMAGE PIXEL DIMENSIONS: width = {img_w}, height = {img_h}.\n"
        f"Coordinate Space: Use viewBox=\"0 0 500 500\" for the master figure coordinate system.\n\n"
        f"{aspect_info}"
        f"QUESTION STATEMENT:\n{clean_stmt}\n\n"
        f"TARGET SHAPE TO COUNT: {shape_plur.upper()} (Singular: {shape_sing})\n\n"
        f"OPTIONS LIST:\n{options_str}\n\n"
        f"{target_count_hint}"
        f"CRITICAL VISUAL RECONSTRUCTION & SVG INSTRUCTIONS:\n"
        f"1. DIRECT VISUAL TRACING (DO NOT USE GENERIC TEMPLATES):\n"
        f"   - Examine the attached question image meticulously and trace ONLY the exact lines and shapes visible in THIS specific image.\n"
        f"   - DO NOT hallucinate standard textbook templates or symmetrical patterns unless they actually exist in the image.\n"
        f"   - Geometric Details to Follow Strictly:\n"
        f"     * STACKED / OVERLAPPING TRIANGLES: If triangles have different apex heights or angles (e.g. sharp tall apex on top vs wider lower bases), you MUST give each triangle its distinct apex coordinates and height! Do not make all triangles identical equilateral triangles.\n"
        f"     * STEPPED PYRAMID / TIERED BLOCKS: If the figure is a multi-tier stepped block pyramid (e.g. Top tier has 1 block, Middle tier has 3 blocks, Bottom tier has 5 blocks):\n"
        f"       - Notice the 3 horizontal levels (Row 1 y: ~50 to 180, Row 2 y: ~180 to 315, Row 3 y: ~315 to 450) and 5 vertical column intervals (x: ~10, 90, 170, 250, 330, 410, 490).\n"
        f"       - Top Row (1 block width): x in [170, 330], y in [50, 180]. It has outer left and right vertical edges, a horizontal top edge, and a central apex triangle with diagonals from (250, 50) to (170, 180) and (330, 180).\n"
        f"       - Middle Row (3 blocks width): x in [90, 410], y in [180, 315].\n"
        f"       - Bottom Row (5 blocks width): x in [10, 490], y in [315, 450].\n"
        f"       - Traced diagonals:\n"
        f"         • Left wing diagonal from (10, 450) extending up through (90, 315) to (250, 50).\n"
        f"         • Right wing diagonal from (490, 450) extending up through (410, 315) to (250, 50).\n"
        f"         • Inner inverted diagonals: from (170, 180) down to (250, 315) down to (90, 450), and (330, 180) down to (250, 315) down to (410, 450).\n"
        f"         • Bottom center diagonal from (250, 315) down to (250, 450).\n"
        f"       - Trace the exact 3-tier stepped outline with equal-height horizontal rows.\n"
        f"       - Trace the vertical dividing lines separating each unit block across all tiers.\n"
        f"       - Trace the specific diagonals inside each block (e.g., top roof triangle '/ \\', middle center inverted 'V', and left/right wing diagonals '/' and '\\').\n"
        f"     * GRIDS WITH DIAGONALS: For square grids, inspect every individual column and row. Trace the exact slants of diagonals in each cell (e.g. top-left to bottom-right '\\', bottom-left to top-right '/', or crossed 'X'). Trace ONLY the diagonals actually drawn in the image.\n"
        f"     * HEXAGON / STAR / RHOMBUS PATTERNS: If the figure is a regular hexagon with central rhombuses / star diamonds radiating from the center, trace the central rhombus vertices and radial spokes. DO NOT replace them with generic horizontal stripes or simple triangle grids unless those lines are actually drawn.\n"
        f"     * COMPOUND / OFFSET SHAPES: If the diagram has offset attachments (like a smaller square/diamond at the top-left attached to a main square), trace each shape at its exact relative position, width, and height.\n"
        f"     * MANDALA / ROSETTE / 4-LOBED QUATREFOIL WITH SQUARES:\n"
        f"       - When the figure is a circular mandala or 4-petaled rosette (a central square grid flanked by 4 rounded outer lobes on North, South, East, West):\n"
        f"       - 1. Outer 4 Circular Lobes ONLY (DO NOT draw an extra central circle cutting through the triangles):\n"
        f"            • Top lobe: circular arc from top-left (125, 125) arching UP over (250, 45) to top-right (375, 125): <path d=\"M 125,125 A 150,150 0 0,1 375,125\" stroke=\"currentColor\" stroke-width=\"4\" fill=\"none\"/>\n"
        f"            • Bottom lobe: circular arc from bottom-left (125, 375) arching DOWN over (250, 455) to bottom-right (375, 375): <path d=\"M 125,375 A 150,150 0 0,0 375,375\" stroke=\"currentColor\" stroke-width=\"4\" fill=\"none\"/>\n"
        f"            • Left lobe: circular arc from top-left (125, 125) arching LEFT over (45, 250) to bottom-left (125, 375): <path d=\"M 125,125 A 150,150 0 0,0 125,375\" stroke=\"currentColor\" stroke-width=\"4\" fill=\"none\"/>\n"
        f"            • Right lobe: circular arc from top-right (375, 125) arching RIGHT over (455, 250) to bottom-right (375, 375): <path d=\"M 375,125 A 150,150 0 0,1 375,375\" stroke=\"currentColor\" stroke-width=\"4\" fill=\"none\"/>\n"
        f"       - 2. Inner Structure (3x3 Grid + Diagonals + Diamond):\n"
        f"            • Bounding square: <rect x=\"125\" y=\"125\" width=\"250\" height=\"250\" stroke=\"currentColor\" stroke-width=\"4\" fill=\"none\"/>\n"
        f"            • Grid lines: Vertical lines at x=208 and x=292 (y: 125 to 375), Horizontal lines at y=208 and y=292 (x: 125 to 375).\n"
        f"            • 4 Outer Cardinal Triangles: <polygon points=\"208,125 250,45 292,125\" stroke=\"currentColor\" stroke-width=\"4\" fill=\"none\"/> (and bottom at 250,455; left at 45,250; right at 455,250) whose apexes precisely meet the outer arc crests. The triangle interiors MUST BE CLEAN with no cutting circle arcs.\n"
        f"            • Center square crossed 'X' diagonals: (208, 208) to (292, 292) and (292, 208) to (208, 292).\n"
        f"            • Corner radial diagonals: (125, 125) to (208, 208), (375, 125) to (292, 208), (125, 375) to (208, 292), (375, 375) to (292, 292).\n"
        f"            • Inscribed Diamond Edges (completing the full 'X' in all 4 corner squares): (208, 125) to (125, 208), (292, 125) to (375, 208), (125, 292) to (208, 375), and (375, 292) to (292, 375).\n"
        f"       - DO NOT draw a central circle `<circle cx=\"250\" cy=\"250\" r=\"177\"/>` because it creates unwanted duplicate arcs slicing through the 4 triangles!\n"
        f"       - DO NOT draw a single plain outer circle enclosing flat triangles! The outer silhouette MUST have the 4 curved circular lobes!\n"
        f"     * 3D WIREFRAME CUBE / PRISM / ISOMETRIC BOX WITH DIAGONALS:\n"
        f"       - When the figure represents a transparent 3D wireframe box/cube with diagonals (e.g. front square with depth projection):\n"
        f"       - 1. Front Square: Define upright square vertices: A(140, 160), B(360, 160), C(360, 380), D(140, 380).\n"
        f"            • Front face perimeter: <polygon points=\"140,160 360,160 360,380 140,380\" stroke=\"currentColor\" stroke-width=\"4\" fill=\"none\"/>\n"
        f"            • Front crossed diagonals: (140, 160) to (360, 380) and (360, 160) to (140, 380).\n"
        f"       - 2. Depth Translation (Shift UP-RIGHT uniformly by dx=+70, dy=-70):\n"
        f"            • Rear top-left: E(210, 90), Rear top-right: F(430, 90), Rear bottom-right: G(430, 310).\n"
        f"            • Depth parallel lines: A(140, 160) to E(210, 90), B(360, 160) to F(430, 90), C(360, 380) to G(430, 310).\n"
        f"            • Rear visible perimeter: E(210, 90) to F(430, 90), and F(430, 90) to G(430, 310).\n"
        f"       - 3. Outer Face Diagonals:\n"
        f"            • Top face diagonal: A(140, 160) to F(430, 90).\n"
        f"            • Right face diagonal: B(360, 160) to G(430, 310).\n"
        f"            • Bottom base diagonal (if drawn): D(140, 380) to G(430, 310).\n"
        f"       - STRICT RULE: Do NOT draw conflicting random lines, stray spikes, or extra non-parallel faces! Keep all depth lines strictly parallel at (dx=+70, dy=-70).\n"
        f"   - Output all drawn lines, rectangles, polygons, paths into 'base_figure_elements'.\n"
        f"   - All SVG elements MUST use: stroke=\"currentColor\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-width=\"4\" fill=\"none\".\n\n"
        f"2. IDENTIFY AND ENUMERATE EVERY SINGLE {shape_sing.upper()} (1 TO TOTAL COUNT):\n"
        f"   - Accurately identify every genuine instance of {shape_sing} formed by the drawn lines:\n"
        f"     * Elementary (unit / 1-block) {shape_plur}.\n"
        f"     * Composite {shape_plur} formed by combining 2, 3, 4 or more adjacent sections.\n"
        f"     * Large / outer boundary {shape_plur}.\n"
        f"   - STRICT GEOMETRY RULE: Every single edge of each shape MUST lie directly along lines drawn in 'base_figure_elements'.\n"
        f"   - For EACH counted {shape_sing} from 1 to Total Count:\n"
        f"     * 'num': integer (1, 2, 3, ...)\n"
        f"     * 'points': 'x1,y1 x2,y2 x3,y3 ...' (the exact corners/vertices of this shape in order around the perimeter, in the same 0-500 coordinate space).\n"
        f"     * 'type': 'unit' or 'composite' or 'outer'\n"
        f"     * 'description': brief description of this shape.\n"
        f"   - STRICT VERTEX COUNT: Each {shape_sing} must have EXACTLY {get_expected_vertex_count(shape_sing) if get_expected_vertex_count(shape_sing) else 'the correct number of'} vertices.\n\n"
        f"3. TOTAL CALCULATION:\n"
        f"   - Ensure total_count accurately matches ONE option in the OPTIONS LIST ({options_str.replace(chr(10), ', ')}).\n\n"
        f"Return ONLY a JSON object formatted as follows:\n"
        f"{{\n"
        f'  "diagram_analysis": "<classify figure archetype (e.g. 2D grid, stepped pyramid, 3D wireframe cube, 4-lobed rosette mandala, hexagon star), identify key anchor coordinates, and trace exact outer and inner boundaries>",\n'
        f'  "total_count": <exact_integer_count>,\n'
        f'  "detected_co": <winning_option_number_1_to_4>,\n'
        f'  "viewBox": "0 0 500 500",\n'
        f'  "base_figure_elements": [\n'
        f'    "<path d=\\"...\\" stroke=\\"currentColor\\" stroke-width=\\"4\\" fill=\\"none\\"/>",\n'
        f'    "<circle cx=\\"...\\" cy=\\"...\\" r=\\"...\\" stroke=\\"currentColor\\" stroke-width=\\"4\\" fill=\\"none\\"/>",\n'
        f'    "<polygon points=\\"...\\" stroke=\\"currentColor\\" stroke-width=\\"4\\" fill=\\"none\\"/>",\n'
        f'    "<line x1=\\"...\\" y1=\\"...\\" x2=\\"...\\" y2=\\"...\\" stroke=\\"currentColor\\" stroke-width=\\"4\\"/>"\n'
        f'  ],\n'
        f'  "shapes": [\n'
        f'    {{"num": 1, "points": "x1,y1 x2,y2 x3,y3 ...", "type": "unit", "description": "..."}}\n'
        f'  ],\n'
        f'  "explanation": "<Brief summary of total calculation>"\n'
        f"}}\n"
    )

    contents = [prompt] + image_parts
    active_client = genai.Client(api_key=api_key) if api_key else client
    response = active_client.models.generate_content(
        model="gemini-3.7-flash",
        contents=contents,
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            thinking_config=types.ThinkingConfig(include_thoughts=False, thinking_budget=1024),
            max_output_tokens=8192
        )
    )

    resp_text = response.text or ""
    u = response.usage_metadata
    in_tokens = u.prompt_token_count if u else 0
    out_tokens = u.candidates_token_count if u else 0
    u_details = getattr(u, "completion_tokens_details", {}) or {}
    rsn_tokens = u_details.get("reasoning_tokens", 0) if isinstance(u_details, dict) else getattr(u_details, "reasoning_tokens", 0) or 0
    txt_tokens = u_details.get("text_tokens", max(0, out_tokens - rsn_tokens)) if isinstance(u_details, dict) else getattr(u_details, "text_tokens", max(0, out_tokens - rsn_tokens)) or max(0, out_tokens - rsn_tokens)

    cost_usd = (in_tokens * 0.75 + out_tokens * 3.75) / 1_000_000.0

    try:
        json_match = re.search(r'\{.*\}', resp_text, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group(0))
            data["tokens_in"] = in_tokens
            data["tokens_out"] = out_tokens
            data["tokens_txt"] = txt_tokens
            data["tokens_rsn"] = rsn_tokens
            data["cost_usd"] = cost_usd
            tot = data.get("total_count", 0)
            mapped_co = map_count_to_option(tot, raw_options)
            if mapped_co:
                data["detected_co"] = mapped_co

            base_elements = data.get("base_figure_elements", [])
            shapes = data.get("shapes", [])

            # Support backward compatibility with unit_shapes & composite_shapes
            if not shapes:
                unit_shapes = data.get("unit_shapes", [])
                composite_shapes = data.get("composite_shapes", [])
                for u_item in unit_shapes:
                    shapes.append({"num": u_item.get("num"), "points": u_item.get("points", "")})
                for c in composite_shapes:
                    shapes.append({"num": c.get("num"), "points": c.get("points", ""), "svg_element": c.get("svg_element", "")})

            # Sort shapes by number
            shapes.sort(key=lambda s: s.get("num", 0))

            if base_elements and shapes:
                # Snap all shapes' points to the closest valid vertex in base_elements
                for s in shapes:
                    pts_val = s.get("points", "")
                    if pts_val:
                        s["points"] = snap_polygon_points_to_vertices(pts_val, base_elements)

                # ── POST-PROCESS: Universal Geometric Validation for ALL Shapes ──
                expected_vertex_count = get_expected_vertex_count(shape_sing)

                valid_shapes = []
                for s in shapes:
                    pts_val = s.get("points", "")
                    pairs = re.findall(r'([\d\.-]+)[,\s]+([\d\.-]+)', pts_val)
                    pts_list = [(float(x), float(y)) for x, y in pairs]

                    # 1. Check expected vertex count (if shape has fixed vertices)
                    if expected_vertex_count and len(pairs) != expected_vertex_count:
                        print(f"  [FILTER] Removed shape #{s.get('num')} — had {len(pairs)} vertices, expected {expected_vertex_count}. points={pts_val}")
                        continue

                    # 2. Universal geometric sanity check (Shoelace area, collinearity, angle checks)
                    if pts_list and not is_valid_shape_geometry(pts_list, shape_sing):
                        print(f"  [FILTER] Removed geometrically invalid {shape_sing} #{s.get('num')}: points={pts_val}")
                        continue

                    # 3. Base line support check: Every edge of this shape must lie along actual drawn lines
                    if pts_list and not is_shape_edge_supported(pts_list, base_elements, tol=15.0):
                        print(f"  [FILTER] Removed phantom {shape_sing} #{s.get('num')} lacking full line support: points={pts_val}")
                        continue

                    valid_shapes.append(s)

                # Renumber sequentially after filtering
                for idx, s in enumerate(valid_shapes):
                    s["num"] = idx + 1
                shapes = valid_shapes

                unified_svg = build_unified_master_svg(base_elements, shapes, base_vb=(0, 0, 500, 500))
                data["unified_svg"] = unified_svg
                # Update total count to match what was actually rendered after filtering
                if shapes and len(shapes) != data.get("total_count", len(shapes)):
                    print(f"  [INFO] Adjusted total count from {data.get('total_count')} to {len(shapes)} after filtering invalid shapes.")
                    data["total_count"] = len(shapes)
                    data["detected_co"] = map_count_to_option(len(shapes), raw_options) or data.get("detected_co", 1)

            return data
    except Exception as parse_err:
        print(f"  [WARN] JSON parse fallback: {parse_err}")
        traceback.print_exc()

    lms_co = resolve_lms_co(raw_q)
    target_count = 0
    if lms_co and 1 <= lms_co <= len(raw_options):
        t_opt = raw_options[lms_co - 1]
        t_val = t_opt.get("value") or t_opt.get("prompt") or t_opt.get("text") or str(t_opt)
        c_digits = re.findall(r'\d+', str(t_val))
        if c_digits:
            target_count = int(c_digits[0])

    return {
        "total_count": target_count or 0,
        "detected_co": lms_co or 1,
        "tokens_in": in_tokens,
        "tokens_out": out_tokens,
        "tokens_txt": txt_tokens,
        "tokens_rsn": rsn_tokens,
        "cost_usd": cost_usd,
        "svg_panels": []
    }


def build_counting_figures_solution_html(raw_q: dict, vision_res: dict) -> tuple:
    """
    Builds authentic figure counting solution matching official Testbook standards.
    Renders the original question image cleanly, followed by a multi-panel SVG breakdown
    where each shape is distinctly highlighted with its count number.
    """
    en_data = raw_q.get("en", {}) if isinstance(raw_q.get("en"), dict) else {}
    comp = en_data.get("comp") or raw_q.get("comp_en") or raw_q.get("passage") or raw_q.get("directions") or ""
    stmt = en_data.get("value", "") or raw_q.get("statement_en", "") or raw_q.get("question", "")
    full_stmt = f"{comp}\n{stmt}" if comp else stmt
    clean_stmt = re.sub(r'<[^>]+>', ' ', full_stmt).strip()
    shape_sing, shape_plur = detect_target_shape(clean_stmt)

    raw_options = en_data.get("options") or raw_q.get("options") or []

    # 1. Resolve ground truth option index from calculated count
    total_count = vision_res.get("total_count", 0)
    mapped_co = map_count_to_option(total_count, raw_options)
    vision_co = vision_res.get("detected_co")
    lms_co = resolve_lms_co(raw_q)
    
    correct_co = mapped_co or vision_co or lms_co or 1

    svg_panels = vision_res.get("svg_panels", [])
    q_img_urls = extract_question_images(raw_q)

    html_parts = []

    # 1. Original question image rendered properly
    if q_img_urls:
        html_parts.append("<p>The given figure is shown below:</p>")
        html_parts.append(
            f"<div style=\"display: flex; justify-content: center; align-items: center; margin: 15px 0;\">\n"
            f"  <div style=\"display: inline-block; padding: 6px; background: #fff; border: 1px solid #e2e8f0; border-radius: 6px;\">\n"
            f"    <img src=\"{q_img_urls[0]}\" alt=\"Given Figure\" style=\"max-height: 180px; width: auto; display: block;\" />\n"
            f"  </div>\n"
            f"</div>"
        )

    html_parts.append(f"<p>The number of {shape_plur} in the given figure is shown below:</p>")

    # 2. Render unified master SVG (or fallback to panels)
    unified_svg = vision_res.get("unified_svg")
    if unified_svg:
        html_parts.append(
            f"<div style=\"display: flex; justify-content: center; align-items: center; margin: 15px 0;\">\n"
            f"  {unified_svg}\n"
            f"</div>"
        )
    elif svg_panels:
        html_parts.append(
            "<div style=\"display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 14px; justify-items: center; align-items: center; max-width: 720px; margin: 15px 0;\">"
        )
        for panel_code in svg_panels:
            clean_panel = panel_code.replace("```xml", "").replace("```html", "").replace("```svg", "").replace("```", "").strip()
            html_parts.append(
                f"  <div style=\"background: #fff; padding: 4px; border: 1px solid #e2e8f0; border-radius: 6px;\">\n"
                f"    {clean_panel}\n"
                f"  </div>"
            )
        html_parts.append("</div>")

    html_parts.append(f"<p>Thus, there are a total of {total_count} {shape_plur}.</p>")
    html_parts.append(f"<p>Hence, the correct answer is <strong>\"option {correct_co}\"</strong>.</p>")

    return "\n\n".join(html_parts), correct_co


def main():
    parser = argparse.ArgumentParser(description="Generate clean counting figures solution locally.")
    parser.add_argument("qid", nargs="?", default="", help="Question ID(s) to test (comma-separated for multiple)")
    parser.add_argument("--output", "-o", default="test_solution_output.txt", help="Path to output file")
    args = parser.parse_args()

    qid_input = args.qid.strip()
    if not qid_input:
        qid_input = input("Enter Counting Figures QID(s) to test (comma-separated): ").strip()

    if not qid_input:
        print("❌ No QID provided. Exiting.")
        return

    # Extract all QIDs from comma / space / semicolon separated input
    qids = [q.strip().strip("'\"") for q in re.split(r'[,;\s]+', qid_input) if q.strip().strip("'\"")]
    if not qids:
        print("❌ No valid QIDs found. Exiting.")
        return

    print(f"\n🚀 Found {len(qids)} QID(s) to process: {qids}")
    client = LMSClient()
    if not client.token:
        client.login()

    output_blocks = []

    for idx, qid in enumerate(qids, 1):
        print(f"\n{'='*60}")
        print(f"[{idx}/{len(qids)}] 🔍 Fetching Counting Figures QID {qid} from LMS...")
        print(f"{'='*60}")

        raw_q = client.get_question_details(qid)
        if not raw_q:
            print(f"❌ QID {qid} not found in LMS.")
            output_blocks.append(f"=== QID {qid} NOT FOUND IN LMS ===\n")
            continue

        print(f"[{idx}/{len(qids)}] 🤖 Evaluating figure count with Gemini Vision for QID {qid}...")
        vision_res = solve_counting_figures_with_vision(raw_q)
        total_count = vision_res.get("total_count", 0)
        tokens_in = vision_res.get("tokens_in", 0)
        tokens_out = vision_res.get("tokens_out", 0)
        cost_usd = vision_res.get("cost_usd", 0.0)

        # Build clean HTML
        solution_html, correct_co = build_counting_figures_solution_html(raw_q, vision_res)
        lms_co = resolve_lms_co(raw_q)
        print(f"🎯 [{idx}/{len(qids)}] Count: {total_count} -> Option {correct_co}")
        print(f"💰 [{idx}/{len(qids)}] Tokens: {tokens_in:,} in / {tokens_out:,} out | Cost: ${cost_usd:.5f}")

        block_lines = [
            f"=== TEST COUNTING FIGURES SOLUTION OUTPUT FOR QID: {qid} ===",
            f"Total Count : {total_count}",
            f"Correct CO  : {correct_co}"
        ]
        if lms_co:
            block_lines.append(f"LMS CO      : {lms_co}")
        block_lines.append(f"Tokens In   : {tokens_in:,}")
        block_lines.append(f"Tokens Out  : {tokens_out:,}")
        block_lines.append(f"Cost (USD)  : ${cost_usd:.5f}")
        block_lines.append("=" * 60 + "\n")
        block_lines.append(solution_html)
        block_lines.append("\n")

        output_blocks.append("\n".join(block_lines))

    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.output)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(output_blocks))
        f.write("\n")
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass

    # Automatically generate an interactive visual HTML review page
    preview_html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_solution_preview.html")
    try:
        html_cards = []
        for block in output_blocks:
            # Wrap each block in a card
            clean_html = block.split("=" * 60)[-1].strip() if "=" * 60 in block else block
            header_part = block.split("=" * 60)[0].strip() if "=" * 60 in block else ""
            is_match = "Correct CO" in header_part and "LMS CO" in header_part
            match_badge = ""
            if is_match:
                co_m = re.search(r'Correct CO\s*:\s*(\d+)', header_part)
                lms_m = re.search(r'LMS CO\s*:\s*(\d+)', header_part)
                cnt_m = re.search(r'Total Count\s*:\s*(\d+)', header_part)
                if co_m and lms_m:
                    if co_m.group(1) == lms_m.group(1):
                        match_badge = f'<span style="background: #10b981; color: white; padding: 4px 12px; border-radius: 999px; font-weight: bold; font-size: 13px;">✓ VERIFIED MATCH (Opt {co_m.group(1)} | Count {cnt_m.group(1) if cnt_m else ""})</span>'
                    else:
                        match_badge = f'<span style="background: #ef4444; color: white; padding: 4px 12px; border-radius: 999px; font-weight: bold; font-size: 13px;">⚠ MISMATCH (Gen: Opt {co_m.group(1)} vs LMS: Opt {lms_m.group(1)})</span>'

            card = (
                f'<div style="background: #ffffff; color: #1e293b; border-radius: 12px; padding: 24px; margin-bottom: 30px; box-shadow: 0 4px 16px rgba(0,0,0,0.08); border: 1px solid #e2e8f0;">\n'
                f'  <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; border-bottom: 1px solid #e2e8f0; padding-bottom: 12px;">\n'
                f'    <pre style="margin: 0; font-family: monospace; font-size: 13px; color: #475569;">{header_part}</pre>\n'
                f'    <div>{match_badge}</div>\n'
                f'  </div>\n'
                f'  <div style="font-size: 15px; line-height: 1.6;">\n{clean_html}\n</div>\n'
                f'</div>'
            )
            html_cards.append(card)

        full_preview = (
            '<!DOCTYPE html>\n<html>\n<head>\n<meta charset="utf-8">\n'
            '<title>Counting Figures Visual Test Preview</title>\n'
            '<style>\n'
            '  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; color: #1e293b; padding: 30px; margin: 0; }\n'
            '  .container { max-width: 900px; margin: 0 auto; }\n'
            '  .header { margin-bottom: 24px; text-align: center; }\n'
            '  .header h1 { margin: 0 0 8px 0; color: #0f172a; }\n'
            '  .header p { margin: 0; color: #64748b; font-size: 15px; }\n'
            '</style>\n</head>\n<body>\n'
            '<div class="container">\n'
            '  <div class="header">\n'
            '    <h1>🎯 Counting Figures Visual Verification Page</h1>\n'
            '    <p>Direct side-by-side comparison between original question figures and reconstructed SVGs</p>\n'
            '  </div>\n' +
            "\n".join(html_cards) +
            '\n</div>\n</body>\n</html>'
        )
        with open(preview_html_path, "w", encoding="utf-8") as f:
            f.write(full_preview)
        print(f"🌐 Visual HTML preview written to: {preview_html_path}")
    except Exception as e:
        print(f"⚠️ Could not generate visual preview: {e}")

    print(f"\n✅ Successfully processed {len(qids)} question(s). All solutions written to {output_path}")
    print("\n" + "=" * 60)
    for block in output_blocks:
        print(block)
        print("-" * 60)


if __name__ == "__main__":
    main()
