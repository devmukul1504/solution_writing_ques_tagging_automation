import os
import re
import uuid
import requests
import threading
from playwright.sync_api import sync_playwright

import queue

class PlaywrightManager:
    """Thread-safe Singleton that manages Playwright in a dedicated background thread."""
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(PlaywrightManager, cls).__new__(cls)
                cls._instance._task_queue = queue.Queue()
                cls._instance._worker_thread = threading.Thread(target=cls._instance._run_worker, daemon=True)
                cls._instance._worker_thread.start()
            return cls._instance

    def _run_worker(self):
        """Dedicated thread to handle all Playwright operations. 
        Ensures Playwright always runs in the same thread to avoid greenlet errors."""
        from playwright.sync_api import sync_playwright
        pw = None
        browser = None
        context = None
        
        try:
            # Initialize Playwright in this dedicated thread with high DPI (device_scale_factor=3.0)
            pw = sync_playwright().start()
            try:
                # Prefer installed Google Chrome
                browser = pw.chromium.launch(channel="chrome", headless=True)
            except Exception:
                try:
                    # Fallback to installed Microsoft Edge
                    browser = pw.chromium.launch(channel="msedge", headless=True)
                except Exception:
                    # Fallback to default Playwright Chromium
                    browser = pw.chromium.launch(headless=True)
            context = browser.new_context(device_scale_factor=3.0)
            
            while True:
                task = self._task_queue.get()
                if task is None: break # Shutdown signal
                
                html_content, output_path, result_container = task
                try:
                    page = context.new_page()
                    page.set_content(html_content)
                    # Wait for SVG to be attached
                    try:
                        page.wait_for_load_state("networkidle", timeout=6000)
                    except Exception:
                        pass
                    svg_elem = page.wait_for_selector("svg", state="attached", timeout=5000)
                    if svg_elem:
                        svg_elem.screenshot(path=output_path, omit_background=True, timeout=5000)
                    else:
                        page.locator("body").first.screenshot(path=output_path, omit_background=True, timeout=5000)
                    page.close()
                    result_container['success'] = True
                except Exception as e:
                    # If it's a 'page closed' error, we don't print to avoid noise, just fail the task
                    if "Target page, context or browser has been closed" not in str(e):
                        print(f"  ❌ Playwright worker error: {e}")
                    result_container['success'] = False
                finally:
                    result_container['event'].set()
        except Exception as e:
            print(f"  ❌ Playwright background thread CRITICAL error: {e}")
        finally:
            try:
                if browser: browser.close()
                if pw: pw.stop()
            except: pass

    def convert_sync(self, html_content, output_path):
        """Submit a task to the background thread and wait for result."""
        result = {'success': False, 'event': threading.Event()}
        self._task_queue.put((html_content, output_path, result))
        
        # Wait up to 15 seconds for the conversion
        if result['event'].wait(timeout=15):
            return result['success']
        return False

    def close(self):
        """Shutdown the worker thread."""
        self._task_queue.put(None)

# Global manager instance
browser_manager = PlaywrightManager()

def upload_to_cdn(image_path, token):
    """
    CDN upload logic for Testbook.
    """
    if not token:
        return None

    try:
        headers = {
            'Authorization': f'Bearer {token}',
            'x-tb-client': 'lms,1.0',
            'Referer': 'https://lms.testbook.com/',
            'Origin': 'https://lms.testbook.com',
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/146.0.0.0 Safari/537.36'
        }
        
        filename = os.path.basename(image_path)
        payload = {
            "prefix": (None, filename),
            "fileExt": (None, os.path.splitext(filename)[1])
        }
        
        presigned_resp = requests.post(
            'https://lms-api.testbook.com/api/v2/pre-signed-upload?language=All',
            headers=headers,
            files=payload,
            timeout=15
        )
        
        if presigned_resp.status_code != 200:
            return None
            
        data = presigned_resp.json()
        upload_url = data['data']['uploadUrl']
        
        public_url = upload_url.split('?')[0].replace(
            'https://storage.googleapis.com/testbook/', 
            'https://cdn.testbook.com/'
        )
        
        gcs_headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/146.0.0.0 Safari/537.36',
            'Origin': 'https://lms.testbook.com',
            'Referer': 'https://lms.testbook.com/',
            'Accept': '*/*',
        }
        
        with open(image_path, 'rb') as f:
            files = {'file': (filename, f, 'image/png')}
            upload_res = requests.post(upload_url, headers=gcs_headers, files=files, timeout=30)
        
        if upload_res.status_code in [200, 204]:
            return public_url
        return None
    except Exception:
        return None

def convert_svg_to_png(svg_input, output_path):
    """
    Converts SVG to PNG using a persistent Playwright browser.
    """
    page = None
    try:
        svg_text = ""
        if os.path.exists(svg_input):
            with open(svg_input, "r", encoding="utf-8") as f:
                svg_text = f.read()
        else:
            svg_text = svg_input

        if not svg_text or '<svg' not in svg_text.lower():
            return False

        # Ensure width and height are explicitly present from viewBox or fallback to avoid 0x0 collapse
        svg_tag_match = re.search(r'<svg\b([^>]*)>', svg_text, re.IGNORECASE)
        if svg_tag_match:
            attrs = svg_tag_match.group(1)
            has_w = bool(re.search(r'\bwidth=', attrs, re.IGNORECASE))
            has_h = bool(re.search(r'\bheight=', attrs, re.IGNORECASE))
            vb_match = re.search(r'\bviewbox=["\']([\d\.\s,-]+)["\']', attrs, re.IGNORECASE)
            
            if not has_w or not has_h:
                if vb_match:
                    vb_parts = [p for p in re.split(r'[,\s]+', vb_match.group(1).strip()) if p]
                    if len(vb_parts) == 4:
                        vb_w = float(vb_parts[2])
                        vb_h = float(vb_parts[3])
                        if not has_w:
                            svg_text = re.sub(r'<svg\b', f'<svg width="{int(vb_w)}"', svg_text, count=1, flags=re.IGNORECASE)
                        if not has_h:
                            svg_text = re.sub(r'<svg\b', f'<svg height="{int(vb_h)}"', svg_text, count=1, flags=re.IGNORECASE)
                else:
                    if not has_w and not has_h:
                        svg_text = re.sub(r'<svg\b', '<svg width="800" height="800"', svg_text, count=1, flags=re.IGNORECASE)

        html_content = f"""<!DOCTYPE html><html><head><style>
            * {{ box-sizing: border-box; }}
            html, body {{ margin: 0; padding: 0; background: #ffffff; display: inline-block; }} 
            svg {{ display: block !important; visibility: visible !important; opacity: 1 !important; }}
        </style></head><body>{svg_text}</body></html>"""

        # Use the persistent manager (now background-threaded)
        return browser_manager.convert_sync(html_content, output_path)
    except Exception as e:
        print(f"  ❌ SVG conversion error: {e}")
        return False

def replace_svgs_with_pngs(html_content, token):
    """
    Scans HTML for SVGs, converts them to PNG, uploads to CDN, and replaces tags.
    Preserves original width/height dimensions while rendering PNG at 3x High-DPI.
    """
    if not html_content:
        return html_content

    # 1. Unescape any HTML-escaped SVGs (e.g., &lt;svg...&lt;/svg&gt;)
    import html
    escaped_matches = re.findall(r'&lt;svg.*?&lt;/svg&gt;', html_content, re.DOTALL | re.IGNORECASE)
    for esc_svg in escaped_matches:
        unescaped_svg = html.unescape(esc_svg)
        html_content = html_content.replace(esc_svg, unescaped_svg)

    # 2. Strip any code/pre or markdown wrappers around SVGs
    html_content = re.sub(r'<(?:code|pre)[^>]*>\s*(<svg.*?</svg>)\s*</(?:code|pre)>', r'\1', html_content, flags=re.DOTALL | re.IGNORECASE)
    html_content = re.sub(r'```(?:svg|xml|html)?\s*(<svg.*?</svg>)\s*```', r'\1', html_content, flags=re.DOTALL | re.IGNORECASE)

    if '<svg' not in html_content.lower():
        return html_content

    svg_matches = re.findall(r'<svg.*?</svg>', html_content, re.DOTALL | re.IGNORECASE)
    if not svg_matches:
        return html_content

    new_html = html_content
    for svg_text in svg_matches:
        temp_png = f"tb_solImg_{uuid.uuid4().hex[:8]}.png"
        if convert_svg_to_png(svg_text, temp_png):
            cdn_url = upload_to_cdn(temp_png, token)
            if cdn_url:
                # Extract width and height ONLY from the root <svg ...> tag attributes (NOT from inner shapes like <rect height="22">)
                svg_tag_match = re.search(r'<svg\b([^>]*)>', svg_text, re.IGNORECASE)
                svg_attrs = svg_tag_match.group(1) if svg_tag_match else ""

                width_match = re.search(r'\bwidth=["\']([0-9\.]+(?:px|%)?)["\']', svg_attrs, re.IGNORECASE)
                height_match = re.search(r'\bheight=["\']([0-9\.]+(?:px|%)?)["\']', svg_attrs, re.IGNORECASE)

                style_parts = ["max-width: 100%", "height: auto"]
                if width_match and width_match.group(1) not in ("800", "800px"):
                    orig_w = width_match.group(1)
                    if not (orig_w.endswith("px") or orig_w.endswith("%")):
                        orig_w += "px"
                    style_parts.append(f"width: {orig_w}")
                if height_match and height_match.group(1) not in ("800", "800px"):
                    orig_h = height_match.group(1)
                    if not (orig_h.endswith("px") or orig_h.endswith("%")):
                        orig_h += "px"
                    style_parts.append(f"max-height: {orig_h}")

                style_str = "; ".join(style_parts) + ";"
                img_tag = f'<div style="text-align: left;"><img src="{cdn_url}" style="{style_str}"></div>'
                new_html = new_html.replace(svg_text, img_tag)
        if os.path.exists(temp_png):
            os.remove(temp_png)
    return new_html
