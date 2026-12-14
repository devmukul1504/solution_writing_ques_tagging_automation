class HttpOptions:
    def __init__(self, headers=None):
        self.headers = headers or {}

class ThinkingConfig:
    def __init__(self, include_thoughts=False, thinking_budget=0):
        self.include_thoughts = include_thoughts
        self.thinking_budget = thinking_budget

class SafetySetting:
    def __init__(self, category=None, threshold=None):
        self.category = category
        self.threshold = threshold

class GenerateContentConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

class Part:
    def __init__(self, data=None, mime_type=None, url=None):
        self.data = data
        self.mime_type = mime_type
        self.url = url

    @classmethod
    def from_bytes(cls, data, mime_type):
        return cls(data=data, mime_type=mime_type)

class Tool:
    def __init__(self, google_search=None, **kwargs):
        self.google_search = google_search
        for k, v in kwargs.items():
            setattr(self, k, v)

class GoogleSearch:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

class Type:
    OBJECT = "OBJECT"
    ARRAY = "ARRAY"
    STRING = "STRING"
    INTEGER = "INTEGER"
    BOOLEAN = "BOOLEAN"
    NUMBER = "NUMBER"


