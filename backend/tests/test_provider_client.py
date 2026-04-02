from types import SimpleNamespace

from app.services.provider_client import (
    ProviderManager,
    SupportedProviderError,
    _FallbackProviderClient,
    _GeminiProviderClient,
    _OpenAIStyleProviderClient,
    describe_provider_error,
    is_quota_exhausted_error,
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


def test_quota_error_detection_and_user_message() -> None:
    """Recognize quota exhaustion and return a short actionable message."""
    exc = SupportedProviderError(
        'gemini request failed with HTTP 429: {"status":"RESOURCE_EXHAUSTED","message":"You exceeded your current quota"}'
    )

    assert is_quota_exhausted_error(exc) is True
    assert "Gemini quota is exhausted" in describe_provider_error(exc)


def test_fallback_provider_client_retries_next_provider_after_quota_exhaustion() -> None:
    """Retry the next configured provider when the primary one is quota-exhausted."""

    class QuotaFailingProvider:
        def generate(self, messages, model_key=None, temperature=0.0):  # noqa: ANN001, ANN201
            raise SupportedProviderError(
                'gemini request failed with HTTP 429: {"status":"RESOURCE_EXHAUSTED"}'
            )

        def embed(self, texts, model_key=None):  # noqa: ANN001, ANN201
            raise SupportedProviderError(
                'gemini request failed with HTTP 429: {"status":"RESOURCE_EXHAUSTED"}'
            )

        def extract_text_from_images(self, images, instruction, model_key=None):  # noqa: ANN001, ANN201
            raise SupportedProviderError(
                'gemini request failed with HTTP 429: {"status":"RESOURCE_EXHAUSTED"}'
            )

        def supports_vision(self):  # noqa: ANN201
            return True

    class WorkingProvider:
        def generate(self, messages, model_key=None, temperature=0.0):  # noqa: ANN001, ANN201
            return "fallback answer"

        def embed(self, texts, model_key=None):  # noqa: ANN001, ANN201
            return [[0.2] for _ in texts]

        def extract_text_from_images(self, images, instruction, model_key=None):  # noqa: ANN001, ANN201
            return SimpleNamespace(text="fallback vision", provider="mistral", model_key=model_key)

        def supports_vision(self):  # noqa: ANN201
            return True

    client = _FallbackProviderClient(
        [
            ("gemini", QuotaFailingProvider()),
            ("mistral", WorkingProvider()),
        ]
    )

    assert client.generate([{"role": "user", "content": "hi"}]) == "fallback answer"
    assert client.active_provider_name == "mistral"
    assert client.embed(["one", "two"]) == [[0.2], [0.2]]
    assert client.extract_text_from_images([b"img"], "read").text == "fallback vision"


def test_provider_manager_auto_generation_resolves_with_fallback_wrapper() -> None:
    """Use a fallback wrapper for auto provider selection."""
    settings = SimpleNamespace(
        default_provider="gemini",
        default_embedding_provider="gemini",
        default_vision_provider="gemini",
    )
    manager = ProviderManager(settings)
    manager._clients = {
        "gemini": SimpleNamespace(supports_vision=lambda: True),
        "mistral": SimpleNamespace(supports_vision=lambda: True),
        "openai_compatible": SimpleNamespace(supports_vision=lambda: False),
    }
    manager._client_for = lambda provider: manager._clients[provider]  # type: ignore[method-assign]

    provider_name, client = manager.resolve_generation_provider(None)

    assert provider_name == "gemini"
    assert isinstance(client, _FallbackProviderClient)
