from app.services.provider_client import (
    SupportedProviderError,
    _GeminiProviderClient,
    _OpenAIStyleProviderClient,
)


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


def test_openai_style_embeddings_split_large_batches_and_preserve_order() -> None:
    """Split large embedding inputs into multiple requests before sending them."""

    class FakeOpenAIEmbeddingClient(_OpenAIStyleProviderClient):
        def __init__(self) -> None:
            super().__init__(
                provider_name="mistral",
                api_key=None,
                api_url="https://example.test",
                chat_model="mistral-small-latest",
                embedding_model="mistral-embed",
                vision_model="mistral-small-latest",
            )
            self.calls: list[list[str]] = []

        def _post(self, path, payload):  # noqa: ANN001, ANN201
            assert path == "/embeddings"
            batch = list(payload["input"])
            self.calls.append(batch)
            return {
                "data": [
                    {"embedding": [float(len(text)), float(index)]}
                    for index, text in enumerate(batch, start=1)
                ]
            }

    client = FakeOpenAIEmbeddingClient()
    texts = ["أ" * 7000, "ب" * 7000, "ج" * 300]

    vectors = client.embed(texts)

    assert len(vectors) == 3
    assert client.calls == [["أ" * 7000], ["ب" * 7000, "ج" * 300]]
    assert vectors[0][0] == 7000.0
    assert vectors[2][0] == 300.0


def test_openai_style_embeddings_retry_with_smaller_batches_after_provider_limit_error() -> None:
    """Retry large embedding batches by recursively splitting them after provider rejection."""

    class FakeOpenAIEmbeddingClient(_OpenAIStyleProviderClient):
        def __init__(self) -> None:
            super().__init__(
                provider_name="mistral",
                api_key=None,
                api_url="https://example.test",
                chat_model="mistral-small-latest",
                embedding_model="mistral-embed",
                vision_model="mistral-small-latest",
            )
            self.calls: list[list[str]] = []

        def _post(self, path, payload):  # noqa: ANN001, ANN201
            assert path == "/embeddings"
            batch = list(payload["input"])
            self.calls.append(batch)
            if len(batch) > 1:
                raise SupportedProviderError(
                    'mistral request failed with HTTP 400: {"message":"Too many tokens overall, split into more batches."}'
                )
            return {"data": [{"embedding": [float(len(batch[0]))]}]}

    client = FakeOpenAIEmbeddingClient()
    texts = ["نص أول", "نص ثان", "نص ثالث"]

    vectors = client.embed(texts)

    assert len(vectors) == 3
    assert client.calls[0] == texts
    assert client.calls[1:] == [["نص أول"], ["نص ثان", "نص ثالث"], ["نص ثان"], ["نص ثالث"]]
