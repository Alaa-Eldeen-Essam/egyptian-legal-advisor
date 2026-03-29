from app.services.provider_client import _GeminiProviderClient


def test_gemini_adapter_maps_assistant_role_to_model() -> None:
    """Map assistant-role messages to Gemini's required `model` role."""
    client = _GeminiProviderClient(
        api_key=None,
        api_url="https://example.test",
        chat_model="gemini-2.5-flash-lite",
        embedding_model="gemini-embedding-001",
        vision_model="gemini-2.5-flash-lite",
        embedding_output_dimensionality=1024,
    )

    messages = [
        {"role": "system", "content": "System message"},
        {"role": "user", "content": "User message"},
        {"role": "assistant", "content": "Assistant example"},
    ]
    system_instruction, contents = client._messages_to_request(messages)

    assert system_instruction == "System message"
    assert contents[0]["role"] == "user"
    assert contents[1]["role"] == "model"
