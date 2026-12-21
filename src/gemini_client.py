import json
import logging
from typing import Any, Optional

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

from config.settings import GEMINI_API_KEY, GEMINI_MODEL


LOGGER = logging.getLogger(__name__)


class GeminiClient:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None) -> None:
        self.api_key = api_key or GEMINI_API_KEY
        self.model = model or GEMINI_MODEL
        self.client = None
        if not self.api_key:
            return
        if genai is None:
            return
        try:
            self.client = genai.Client(api_key=self.api_key)
        except Exception as exc:
            LOGGER.error("Gemini client initialization failed: %s", type(exc).__name__)

    def _friendly_error(self, exc: Exception) -> str:
        text = str(exc).lower()
        status_code = getattr(exc, "code", None)
        status = str(getattr(exc, "status", "")).upper()

        if status_code == 429 or status == "RESOURCE_EXHAUSTED" or "quota" in text:
            return "Gemini quota or rate limit reached. Please wait and try again."
        if status_code in (401, 403) or "api key" in text:
            return "Gemini authentication failed. Check GEMINI_API_KEY."
        if status_code == 404 or status == "NOT_FOUND" or "not found" in text:
            return f"The configured Gemini model '{self.model}' is unavailable. Set a valid GEMINI_MODEL."
        if status_code == 503 or status == "UNAVAILABLE":
            return "Gemini is temporarily unavailable (503). Wait a moment and retry."
        if isinstance(status_code, int) and status_code >= 500:
            return f"Gemini returned a server error (HTTP {status_code}). Wait a moment and retry."
        return f"Gemini request failed: {type(exc).__name__}. Please try again."

    def generate_text(
        self,
        prompt: str,
        temperature: float = 0.1,
        timeout_seconds: float = 45.0,
        json_output: bool = False,
    ) -> str:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        if self.client is None:
            raise RuntimeError("The google-genai SDK is not installed or the Gemini client could not initialize.")
        try:
            config = types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=2048,
                http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
                response_mime_type="application/json" if json_output else "text/plain",
            )
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
            return (response.text or "").strip()
        except Exception as exc:
            raise RuntimeError(self._friendly_error(exc)) from exc

    def generate_json(self, prompt: str, **kwargs: Any) -> dict:
        text = self.generate_text(prompt, json_output=True, **kwargs)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Gemini returned invalid JSON.") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError("Gemini returned JSON that was not an object.")
        return parsed
