from src.groq_client import GroqClient


class FakeGroqError(Exception):
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


def test_generate_json_uses_groq_chat_completions_json_mode() -> None:
    class FakeCompletions:
        def create(self, **kwargs):
            self.kwargs = kwargs
            message = type("Message", (), {"content": '{"ok": true}'})()
            choice = type("Choice", (), {"message": message})()
            return type("Response", (), {"choices": [choice]})()

    client = GroqClient.__new__(GroqClient)
    client.api_key = "test-key"
    client.model = "openai/gpt-oss-120b"
    completions = FakeCompletions()
    chat = type("Chat", (), {"completions": completions})()
    client.client = type("FakeClient", (), {"chat": chat})()

    result = client.generate_json("Return a JSON object")

    assert result == {"ok": True}
    assert completions.kwargs["model"] == "openai/gpt-oss-120b"
    assert completions.kwargs["response_format"] == {"type": "json_object"}


def test_groq_server_error_message_includes_http_status() -> None:
    client = GroqClient.__new__(GroqClient)
    client.model = "openai/gpt-oss-120b"

    message = client._friendly_error(FakeGroqError(503))

    assert "503" in message
    assert "retry" in message.lower()


def test_groq_model_not_found_is_reported() -> None:
    client = GroqClient.__new__(GroqClient)
    client.model = "example-unavailable-model"

    message = client._friendly_error(FakeGroqError(404))

    assert "example-unavailable-model" in message
    assert "unavailable" in message
