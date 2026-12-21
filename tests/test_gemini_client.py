from src.gemini_client import GeminiClient


class FakeGeminiError(Exception):
    def __init__(self, code: int, status: str) -> None:
        self.code = code
        self.status = status


def test_gemini_server_error_message_includes_http_status() -> None:
    client = GeminiClient.__new__(GeminiClient)
    client.model = "gemini-3.8-flash"

    message = client._friendly_error(FakeGeminiError(503, "UNAVAILABLE"))

    assert "503" in message
    assert "retry" in message.lower()


def test_gemini_model_not_found_is_reported() -> None:
    client = GeminiClient.__new__(GeminiClient)
    client.model = "example-unavailable-model"

    message = client._friendly_error(FakeGeminiError(404, "NOT_FOUND"))

    assert "example-unavailable-model" in message
    assert "unavailable" in message
