import os
import time
import random
import base64
import requests
import json
from . import types

class Client:
    def __init__(self, vertexai=False, api_key=None, http_options=None):
        resolved_key = api_key
        if not resolved_key:
            resolved_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or os.getenv("LITELLM_API_KEY")
        if resolved_key and "," in resolved_key:
            resolved_key = resolved_key.split(",")[0].strip()
        self.api_key = resolved_key.strip() if resolved_key else None
        self.http_options = http_options
        self.models = Models(self)

class UsageMetadata:
    def __init__(self, prompt_tokens=0, completion_tokens=0, completion_tokens_details=None):
        self.prompt_token_count = prompt_tokens
        self.candidates_token_count = completion_tokens
        self.completion_tokens_details = completion_tokens_details or {}

class Candidate:
    def __init__(self, finish_reason="STOP"):
        # Map OpenAI's 'stop' finish reason to Gemini's 'STOP'
        if finish_reason and finish_reason.lower() == "stop":
            self.finish_reason = "STOP"
        else:
            self.finish_reason = finish_reason or "STOP"

class GenerateContentResponse:
    def __init__(self, text="", prompt_tokens=0, completion_tokens=0, finish_reason="STOP", completion_tokens_details=None):
        self.text = text or ""
        self.usage_metadata = UsageMetadata(prompt_tokens, completion_tokens, completion_tokens_details)
        self.candidates = [Candidate(finish_reason)]

def normalize_schema(schema):
    if isinstance(schema, dict):
        new_schema = {}
        for k, v in schema.items():
            if k == "type" and isinstance(v, str):
                new_schema[k] = v.lower()
            else:
                new_schema[k] = normalize_schema(v)
        return new_schema
    elif isinstance(schema, list):
        return [normalize_schema(item) for item in schema]
    else:
        return schema

def estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    try:
        import tiktoken
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except ImportError:
        return max(1, len(text) // 4)

class Models:
    def __init__(self, client):
        self.client = client

    def generate_content(self, model, contents, config=None):
        # Merge headers from client initialization and config
        headers = {
            "Content-Type": "application/json"
        }
        if self.client.api_key:
            headers["Authorization"] = f"Bearer {self.client.api_key}"

        # Inherit headers from client http_options
        if self.client.http_options and hasattr(self.client.http_options, "headers"):
            headers.update(self.client.http_options.headers)

        labels = headers.get("X-Custom-Labels", "unknown")

        # Build prompt & messages content
        message_content = []
        
        # If contents is a single item, wrap it in a list
        if not isinstance(contents, list):
            contents = [contents]

        for item in contents:
            if isinstance(item, str):
                message_content.append({
                    "type": "text",
                    "text": item
                })
            elif isinstance(item, types.Part) or hasattr(item, "data") or hasattr(item, "url"):
                if getattr(item, "url", None):
                    message_content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": item.url
                        }
                    })
                elif getattr(item, "data", None):
                    mime = getattr(item, "mime_type", "image/png") or "image/png"
                    data_bytes = item.data
                    if isinstance(data_bytes, str):
                        b64_str = data_bytes
                    else:
                        b64_str = base64.b64encode(data_bytes).decode('utf-8')
                    message_content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime};base64,{b64_str}"
                        }
                    })
            else:
                # Direct string cast as fallback
                message_content.append({
                    "type": "text",
                    "text": str(item)
                })

        # Count images for prompt token adjustments
        num_images = sum(1 for item in message_content if isinstance(item, dict) and item.get("type") == "image_url")

        # Simplify if it's only text to a single string (some providers prefer this)
        if len(message_content) == 1 and message_content[0]["type"] == "text":
            payload_content = message_content[0]["text"]
        else:
            payload_content = message_content

        # Build final chat completions payload
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": payload_content
                }
            ]
        }

        # Translate generate config arguments to OpenAI equivalent
        if config:
            if hasattr(config, "max_output_tokens") and config.max_output_tokens is not None:
                payload["max_tokens"] = config.max_output_tokens
            if hasattr(config, "temperature") and config.temperature is not None:
                payload["temperature"] = config.temperature

            # Enable/Disable thinking based on config. Gemini 2.0+ via LiteLLM controls reasoning with reasoning_effort.
            # If thinking_config is not explicitly enabled with include_thoughts=True, we disable it.
            include_thoughts = False
            if hasattr(config, "thinking_config") and config.thinking_config is not None:
                include_thoughts = getattr(config.thinking_config, "include_thoughts", False)

            if not include_thoughts:
                # Disable thinking budget via Gemini REST API spec inside extra_body
                payload["extra_body"] = {
                    "generationConfig": {
                        "thinkingConfig": {
                            "thinkingBudget": 0
                        }
                    }
                }
            else:
                pass

            if hasattr(config, "tools") and config.tools is not None:
                payload["tools"] = config.tools

            # Map Gemini response_schema to OpenAI json_schema
            if hasattr(config, "response_schema") and config.response_schema is not None:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "response_schema",
                        "schema": normalize_schema(config.response_schema)
                    }
                }
            elif hasattr(config, "response_mime_type") and config.response_mime_type == "application/json":
                # For json mode in OpenAI
                payload["response_format"] = {"type": "json_object"}

        # Litellm endpoint URL
        url = "https://litellm.classplusapp.com/v1/chat/completions"

        # Robust call with retry (exponential backoff & jitter)
        retries = 3
        delay = 2
        last_error_detail = ""
        for attempt in range(1, retries + 1):
            try:
                response = requests.post(url, json=payload, headers=headers, timeout=120)
                if response.status_code == 200:
                    res_json = response.json()
                    choices = res_json.get("choices", [])
                    text = ""
                    finish_reason = "STOP"
                    if choices:
                        choice = choices[0]
                        text = choice.get("message", {}).get("content") or ""
                        finish_reason = choice.get("finish_reason") or "STOP"
                    elif "prompt_filter_results" in res_json:
                        finish_reason = "content_filter"
                    
                    usage = res_json.get("usage", {})
                    prompt_tokens = usage.get("prompt_tokens", 0)
                    completion_tokens = usage.get("completion_tokens", 0)
                    details = usage.get("completion_tokens_details", {}) or {}
                    reasoning_tok = details.get("reasoning_tokens", 0)
                    text_tok = details.get("text_tokens", max(0, completion_tokens - reasoning_tok))

                    # --- OVERRIDE LOGIC FOR TOKEN DISCREPANCIES ---
                    # 1. Output token correction
                    max_limit = payload.get("max_tokens")
                    if max_limit and completion_tokens >= max_limit:
                        completion_tokens = estimate_text_tokens(text)

                    # 2. Input token correction for images
                    if num_images > 0:
                        estimated_litellm_image_tokens = num_images * 1105
                        gemini_image_tokens = num_images * 258
                        prompt_tokens = max(
                            gemini_image_tokens,
                            prompt_tokens - estimated_litellm_image_tokens + gemini_image_tokens
                        )

                    return GenerateContentResponse(
                        text=text,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        finish_reason=finish_reason,
                        completion_tokens_details=details
                    )
                else:
                    last_error_detail = f"Status Code: {response.status_code} | Body: {response.text}"
                    print(f" [LiteLLM Error] Attempt {attempt} failed: {last_error_detail}")
            except Exception as e:
                last_error_detail = f"Exception: {str(e)}"
                print(f" [LiteLLM Error] Attempt {attempt} failed with exception: {last_error_detail}")
            
            if attempt < retries:
                sleep_time = delay * (2 ** (attempt - 1)) + random.uniform(0, 1)
                time.sleep(sleep_time)

        raise Exception(f"Failed to call LiteLLM gateway after multiple attempts. Last error: {last_error_detail}")
