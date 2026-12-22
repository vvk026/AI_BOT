import json
import logging
from typing import Any, Optional

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

from config.settings import GROK_API_KEY, GROK_MODEL


LOGGER = logging.getLogger(__name__)


class GroqClient:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None) -> None:
        self.api_key = api_key or GROK_API_KEY
        self.model = model or GROK_MODEL
        self.client = None
        if not self.api_key:
            return
        if OpenAI is None:
            return
        try:
            self.client = OpenAI(
                api_key=self.api_key,
                base_url="https://api.groq.com/openai/v1",
            )
        except Exception as exc:
            LOGGER.error("Groq client initialization failed: %s", type(exc).__name__)

    def _friendly_error(self, exc: Exception) -> str:
        text = str(exc).lower()
        status_code = getattr(exc, "status_code", None)
        status = str(getattr(exc, "status", "")).upper()

        if status_code == 429 or status == "RESOURCE_EXHAUSTED" or "quota" in text:
            return "Groq quota or rate limit reached. Please wait and try again."
        if status_code in (401, 403) or "api key" in text:
            return "Groq authentication failed. Check GROK_API_KEY."
        if status_code == 404 or "not found" in text:
            return f"The configured model '{self.model}' is unavailable. Set a valid GROK_MODEL."
        if status_code == 503:
            return "Groq is temporarily unavailable (503). Wait a moment and retry."
        if isinstance(status_code, int) and status_code >= 500:
            return f"Groq returned a server error (HTTP {status_code}). Wait a moment and retry."
        return f"Groq request failed: {type(exc).__name__}. Please try again."

    def generate_text(
        self,
        prompt: str,
        temperature: float = 0.1,
        timeout_seconds: float = 45.0,
        json_output: bool = False,
    ) -> str:
        if not self.api_key:
            raise RuntimeError("GROK_API_KEY is not configured.")
        if self.client is None:
            raise RuntimeError("The OpenAI SDK is not installed or the Groq client could not initialize.")
        try:
            request: dict[str, Any] = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": 2048,
                "timeout": timeout_seconds,
            }
            if json_output:
                request["response_format"] = {"type": "json_object"}
            response = self.client.chat.completions.create(**request)
            content = response.choices[0].message.content
            return (content or "").strip()
        except Exception as exc:
            raise RuntimeError(self._friendly_error(exc)) from exc

    def generate_json(self, prompt: str, **kwargs: Any) -> dict:
        text = self.generate_text(prompt, json_output=True, **kwargs)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Groq returned invalid JSON.") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError("Groq returned JSON that was not an object.")
        return parsed
