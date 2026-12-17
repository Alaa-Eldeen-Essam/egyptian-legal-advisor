from __future__ import annotations

from dataclasses import dataclass
import base64
import json
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from typing import Any, Iterable


EMBEDDING_BATCH_MAX_ITEMS = 8
EMBEDDING_BATCH_MAX_CHARS = 12000
EMBEDDING_BATCH_LIMIT_MARKERS = (
    "too many tokens overall",
    "maximum context length",
    "context length",
    "input too large",
    "input is too long",
    "too many tokens",
)
QUOTA_EXHAUSTION_MARKERS = (
    "http 429",
    "resource_exhausted",
    "exceeded your current quota",
    "check your plan and billing details",
    "rate-limits",
    "quota",
)


@dataclass
class VisionExtractionResult:
    """Structured text extracted from one or more images by a model.

    Attributes:
        provider: Provider name that handled the extraction request.
        model_key: Concrete model used for the extraction.
        text: Extracted plain text returned by the provider.
        raw: Raw provider payload when retained for debugging.
        images_processed: Number of images sent in the request.
    """

    provider: str
    model_key: str | None
    text: str
    raw: dict[str, Any] | None = None
    images_processed: int = 0


class SupportedProviderError(ValueError):
    """Raised when a provider is unsupported or misconfigured."""


def is_quota_exhausted_error(exc: SupportedProviderError | str) -> bool:
    """Return whether a provider failure indicates quota or rate-limit exhaustion.

    Args:
        exc: Provider exception or message string.

    Returns:
        bool: ``True`` when the provider error looks like quota exhaustion.
    """
    message = str(exc).lower()
    return any(marker in message for marker in QUOTA_EXHAUSTION_MARKERS)


def _provider_label_from_error(exc: SupportedProviderError | str) -> str:
    """Infer the provider label from an error message.

    Args:
        exc: Provider exception or message string.

    Returns:
        str: Best-effort provider label for user-facing messages.
    """
    message = str(exc).lower()
    if "gemini" in message:
        return "Gemini"
    if "mistral" in message:
        return "Mistral"
    if "openai_compatible" in message:
        return "OpenAI-compatible provider"
    return "The configured provider"


def describe_provider_error(exc: SupportedProviderError | str) -> str:
    """Return a concise user-facing provider failure message.

    Args:
        exc: Provider exception or message string.

    Returns:
        str: Friendly error summary suitable for API responses.
    """
    if is_quota_exhausted_error(exc):
        provider_label = _provider_label_from_error(exc)
        return (
            f"{provider_label} quota is exhausted right now. "
            "Add billing or quota for that provider, or switch to another configured provider."
        )
    return str(exc)


class _BaseProviderClient:
    """Minimal interface shared by generation, embedding, and vision providers."""

    def generate(
        self,
        messages: list[dict],
        model_key: str | None = None,
        temperature: float = 0.1,
    ) -> str:
        """Generate a chat response for the given messages.

        Args:
            messages: Provider-normalized chat messages.
            model_key: Optional explicit model override.
            temperature: Sampling temperature for text generation.

        Returns:
            str: Generated assistant text.
        """
        raise NotImplementedError

    def embed(
        self,
        texts: list[str],
        model_key: str | None = None,
    ) -> list[list[float]]:
        """Return embedding vectors for the supplied texts.

        Args:
            texts: Input strings to embed.
            model_key: Optional explicit model override.

        Returns:
            list[list[float]]: Embedding vectors in provider order.
        """
        raise NotImplementedError

    def extract_text_from_images(
        self,
        images: list[bytes],
        instruction: str,
        model_key: str | None = None,
    ) -> VisionExtractionResult:
        """Extract text from images using a vision-capable model.

        Args:
            images: Raw image bytes to process.
            instruction: Prompt instructing the model how to extract text.
            model_key: Optional explicit model override.

        Returns:
            VisionExtractionResult: Structured extraction result.
        """
        raise NotImplementedError

    def supports_vision(self) -> bool:
        """Return whether this client can accept image inputs.

        Returns:
            bool: ``True`` when the client has a usable vision-capable model.
        """
        raise NotImplementedError


def _compact_text(value: Any) -> str:
    """Flatten provider-specific content payloads into plain text."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    text = str(item.get("text") or "").strip()
                    if text:
                        parts.append(text)
                elif item.get("text"):
                    text = str(item.get("text") or "").strip()
                    if text:
                        parts.append(text)
            elif item is not None:
                text = str(item).strip()
                if text:
                    parts.append(text)
        return "\n".join(parts).strip()
    if value is None:
        return ""
    return str(value).strip()


def _image_mime(image: bytes) -> str:
    """Infer an image MIME type from magic bytes."""
    if image.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if image.startswith(b"GIF87a") or image.startswith(b"GIF89a"):
        return "image/gif"
    if len(image) >= 12 and image[0:4] == b"RIFF" and image[8:12] == b"WEBP":
        return "image/webp"
    if image.startswith(b"BM"):
        return "image/bmp"
    if len(image) >= 4 and (
        image.startswith(b"II*\x00")
        or image.startswith(b"MM\x00*")
    ):
        return "image/tiff"
    return "image/png"


def _join_unique(values: Iterable[str]) -> str:
    """Join unique non-empty strings while preserving order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        item = (value or "").strip()
        if not item or item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    return "\n\n".join(ordered).strip()


def _normalize_model(model_key: str | None, fallback: str | None) -> str:
    """Resolve the effective model name or raise when none is configured."""
    model = (model_key or fallback or "").strip()
    if not model:
        raise SupportedProviderError("No model is configured for this provider.")
    return model


def _is_embedding_batch_limit_error(exc: SupportedProviderError) -> bool:
    """Return whether an embedding error indicates the batch is too large.

    Args:
        exc: Provider error raised during embedding generation.

    Returns:
        bool: ``True`` when the provider rejected the batch size or token load.
    """
    message = str(exc).lower()
    return any(marker in message for marker in EMBEDDING_BATCH_LIMIT_MARKERS)


def _iter_embedding_batches(
    texts: list[str],
    *,
    max_items: int = EMBEDDING_BATCH_MAX_ITEMS,
    max_chars: int = EMBEDDING_BATCH_MAX_CHARS,
) -> Iterable[list[str]]:
    """Yield conservatively sized embedding batches.

    Args:
        texts: Input strings that should be embedded in order.
        max_items: Maximum items per outbound provider request.
        max_chars: Maximum combined character count per provider request.

    Yields:
        list[str]: Consecutive text batches that preserve the original order.
    """
    batch: list[str] = []
    batch_chars = 0
    for text in texts:
        normalized_text = str(text or "")
        text_chars = len(normalized_text)
        exceeds_limits = len(batch) >= max_items or (batch and batch_chars + text_chars > max_chars)
        if exceeds_limits:
            yield batch
            batch = []
            batch_chars = 0
        batch.append(normalized_text)
        batch_chars += text_chars
    if batch:
        yield batch


class _OpenAIStyleProviderClient(_BaseProviderClient):
    """Client for providers that implement the OpenAI-compatible schema."""

    def __init__(
        self,
        *,
        provider_name: str,
        api_key: str | None,
        api_url: str,
        chat_model: str | None,
        embedding_model: str | None,
        vision_model: str | None,
        default_temperature: float = 0.1,
    ) -> None:
        """Store provider credentials and model defaults.

        Args:
            provider_name: External provider label used in errors and results.
            api_key: Provider API key.
            api_url: Base URL for the provider API.
            chat_model: Default chat model.
            embedding_model: Default embedding model.
            vision_model: Default image-capable model.
            default_temperature: Reserved default temperature for generation.
        """
        self.provider_name = provider_name
        self.api_key = api_key or ""
        self.api_url = api_url.rstrip("/")
        self.chat_model = chat_model
        self.embedding_model = embedding_model
        self.vision_model = vision_model
        self.default_temperature = default_temperature

    def _headers(self) -> dict[str, str]:
        """Build provider request headers."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """POST a JSON payload to an OpenAI-compatible endpoint."""
        url = f"{self.api_url}{path}"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = Request(url, data=body, headers=self._headers(), method="POST")
        try:
            with urlopen(request, timeout=90.0) as response:
                raw = response.read().decode("utf-8")
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore") if exc.fp else ""
            raise SupportedProviderError(
                f"{self.provider_name} request failed with HTTP {exc.code}: {detail or exc.reason}"
            ) from exc
        except URLError as exc:
            raise SupportedProviderError(
                f"{self.provider_name} request failed: {exc.reason}"
            ) from exc
        if not raw.strip():
            return {}
        return json.loads(raw)

    def _extract_chat_content(self, data: dict[str, Any]) -> str:
        """Extract plain text from a chat-completions style response."""
        choices = data.get("choices") or []
        if choices:
            first = choices[0] or {}
            message = first.get("message") or {}
            content = message.get("content")
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                return _join_unique(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
        if isinstance(data.get("output_text"), str):
            return data["output_text"].strip()
        return json.dumps(data, ensure_ascii=False)

    def _extract_embedding_vectors(self, data: dict[str, Any]) -> list[list[float]]:
        """Extract embeddings from provider response payloads."""
        vectors: list[list[float]] = []
        for item in data.get("data") or data.get("embeddings") or []:
            if isinstance(item, dict):
                vector = item.get("embedding") or item.get("values") or item.get("vector")
            else:
                vector = item
            if isinstance(vector, list):
                vectors.append([float(value) for value in vector])
        if vectors:
            return vectors
        if isinstance(data.get("embedding"), list):
            return [[float(value) for value in data["embedding"]]]
        raise SupportedProviderError(
            f"{self.provider_name} embedding response did not contain vectors."
        )

    def _embed_batch(self, batch: list[str], model: str) -> list[list[float]]:
        """Embed one batch and split it recursively when the provider rejects its size.

        Args:
            batch: Ordered texts to embed in a single outbound request.
            model: Concrete embedding model name.

        Returns:
            list[list[float]]: Embedding vectors for the batch in input order.

        Raises:
            SupportedProviderError: If the provider still rejects a single-item batch.
        """
        payload = {"model": model, "input": batch}
        try:
            data = self._post("/embeddings", payload)
        except SupportedProviderError as exc:
            if len(batch) <= 1 or not _is_embedding_batch_limit_error(exc):
                raise
            midpoint = max(1, len(batch) // 2)
            return self._embed_batch(batch[:midpoint], model) + self._embed_batch(batch[midpoint:], model)
        return self._extract_embedding_vectors(data)

    def generate(
        self,
        messages: list[dict],
        model_key: str | None = None,
        temperature: float = 0.1,
    ) -> str:
        """Generate a response using the configured chat-completions endpoint.

        Args:
            messages: Provider-normalized chat messages.
            model_key: Optional explicit model override.
            temperature: Sampling temperature for text generation.

        Returns:
            str: Generated assistant text.
        """
        model = _normalize_model(model_key, self.chat_model)
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        data = self._post("/chat/completions", payload)
        return self._extract_chat_content(data)

    def embed(
        self,
        texts: list[str],
        model_key: str | None = None,
    ) -> list[list[float]]:
        """Embed text using the provider's embeddings endpoint.

        Args:
            texts: Input strings to embed.
            model_key: Optional explicit model override.

        Returns:
            list[list[float]]: Embedding vectors in provider order.
        """
        model = _normalize_model(model_key, self.embedding_model)
        vectors: list[list[float]] = []
        for batch in _iter_embedding_batches(texts):
            vectors.extend(self._embed_batch(batch, model))
        return vectors

    def extract_text_from_images(
        self,
        images: list[bytes],
        instruction: str,
        model_key: str | None = None,
    ) -> VisionExtractionResult:
        """Send image inputs through a vision-capable chat model.

        Args:
            images: Raw image bytes to process.
            instruction: Prompt instructing the model how to extract text.
            model_key: Optional explicit model override.

        Returns:
            VisionExtractionResult: Structured extraction result.
        """
        model = _normalize_model(model_key, self.vision_model or self.chat_model)
        image_parts = []
        for image in images:
            mime_type = _image_mime(image)
            encoded = base64.b64encode(image).decode("ascii")
            image_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
                }
            )
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": instruction}, *image_parts],
                }
            ],
            "temperature": 0.0,
        }
        data = self._post("/chat/completions", payload)
        text = self._extract_chat_content(data)
        return VisionExtractionResult(
            provider=self.provider_name,
            model_key=model,
            text=text,
            raw=data,
            images_processed=len(images),
        )

    def supports_vision(self) -> bool:
        """Return whether a vision-capable model is available for this client."""
        return bool(self.vision_model or self.chat_model)


class _GeminiProviderClient(_BaseProviderClient):
    """Client for Gemini chat, embedding, and multimodal endpoints."""

    def __init__(
        self,
        *,
        api_key: str | None,
        api_url: str,
        chat_model: str | None,
        embedding_model: str | None,
        vision_model: str | None,
        embedding_output_dimensionality: int | None = None,
        default_temperature: float = 0.1,
    ) -> None:
        """Store Gemini credentials and model defaults.

        Args:
            api_key: Gemini API key.
            api_url: Base URL for the Gemini REST API.
            chat_model: Default chat model.
            embedding_model: Default embedding model.
            vision_model: Default multimodal model for image extraction.
            embedding_output_dimensionality: Optional reduced embedding size.
            default_temperature: Reserved default temperature for generation.
        """
        self.api_key = api_key or ""
        self.api_url = api_url.rstrip("/")
        self.chat_model = chat_model
        self.embedding_model = embedding_model
        self.vision_model = vision_model
        self.embedding_output_dimensionality = embedding_output_dimensionality
        self.default_temperature = default_temperature

    def _request_url(self, model: str, suffix: str) -> str:
        """Build a Gemini REST endpoint for a specific model action."""
        return f"{self.api_url}/models/{model}:{suffix}"

    def _post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        """POST JSON to a Gemini endpoint and return the decoded payload."""
        if self.api_key:
            url = f"{url}?{urlencode({'key': self.api_key})}"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        for attempt in range(5):
            try:
                with urlopen(request, timeout=90.0) as response:
                    raw = response.read().decode("utf-8")
                break
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="ignore") if exc.fp else ""
                # per-minute limits and overloads clear quickly; a per-day quota does not, so fail over at once
                if exc.code in (429, 500, 503) and "PerDay" not in detail and attempt < 4:
                    time.sleep(5 * 2**attempt)
                    continue
                raise SupportedProviderError(
                    f"gemini request failed with HTTP {exc.code}: {detail or exc.reason}"
                ) from exc
            except URLError as exc:
                raise SupportedProviderError(f"gemini request failed: {exc.reason}") from exc
        if not raw.strip():
            return {}
        return json.loads(raw)

    def _to_gemini_parts(self, message: dict) -> list[dict[str, Any]]:
        """Convert OpenAI-style message content into Gemini parts."""
        content = message.get("content")
        role = (message.get("role") or "user").strip().lower()
        gemini_role = "user" if role == "system" else "model" if role == "assistant" else role
        parts: list[dict[str, Any]] = []
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    image_url = part.get("image_url") or {}
                    url = image_url.get("url") if isinstance(image_url, dict) else None
                    if url:
                        mime_type = "image/png"
                        encoded = url
                        if url.startswith("data:") and ";base64," in url:
                            mime_type = url[5 : url.index(";base64,")]
                            encoded = url.split(";base64,", 1)[1]
                        parts.append(
                            {
                                "inlineData": {
                                    "mimeType": mime_type,
                                    "data": encoded,
                                }
                            }
                        )
                else:
                    text = _compact_text(part)
                    if text:
                        parts.append({"text": text})
        else:
            text = _compact_text(content)
            if text:
                parts.append({"text": text})
        if not parts:
            parts.append({"text": ""})
        return [{"role": gemini_role, "parts": parts}]

    def _messages_to_request(self, messages: list[dict]) -> tuple[str | None, list[dict[str, Any]]]:
        """Convert chat messages into Gemini request content and instructions."""
        system_messages: list[str] = []
        contents: list[dict[str, Any]] = []
        for message in messages:
            role = (message.get("role") or "user").strip().lower()
            if role == "system":
                text = _compact_text(message.get("content"))
                if text:
                    system_messages.append(text)
                continue
            contents.extend(self._to_gemini_parts(message))
        system_instruction = _join_unique(system_messages) or None
        return system_instruction, contents

    def _extract_gemini_text(self, data: dict[str, Any]) -> str:
        """Extract plain text from a Gemini response payload."""
        candidates = data.get("candidates") or []
        if candidates:
            parts = candidates[0].get("content", {}).get("parts") or []
            texts = []
            for part in parts:
                if isinstance(part, dict) and part.get("text"):
                    texts.append(str(part["text"]))
            if texts:
                return _join_unique(texts)
        return json.dumps(data, ensure_ascii=False)

    def _embed_single_text(self, model: str, text: str) -> list[float]:
        """Embed one text input with Gemini's single-item endpoint.

        Args:
            model: Concrete embedding model name.
            text: Input text to embed.

        Returns:
            list[float]: Embedding vector for the supplied text.
        """
        single_payload: dict[str, Any] = {"content": {"parts": [{"text": text}]}}
        if self.embedding_output_dimensionality:
            single_payload["outputDimensionality"] = self.embedding_output_dimensionality
        single = self._post(
            self._request_url(model, "embedContent"),
            single_payload,
        )
        vector = (
            single.get("embedding", {}).get("values")
            if isinstance(single.get("embedding"), dict)
            else single.get("embedding")
        )
        if not isinstance(vector, list):
            raise SupportedProviderError("Gemini embedding response did not contain vectors.")
        return [float(value) for value in vector]

    def _embed_batch(self, batch: list[str], model: str) -> list[list[float]]:
        """Embed one Gemini batch and split it if the provider rejects its size.

        Args:
            batch: Ordered texts to embed in one outbound request.
            model: Concrete embedding model name.

        Returns:
            list[list[float]]: Embedding vectors for the batch in input order.
        """
        url = self._request_url(model, "batchEmbedContents")
        requests = []
        for text in batch:
            request_payload: dict[str, Any] = {
                "model": f"models/{model}",
                "content": {"parts": [{"text": text}]},
            }
            if self.embedding_output_dimensionality:
                request_payload["outputDimensionality"] = self.embedding_output_dimensionality
            requests.append(request_payload)
        payload = {"requests": requests}
        try:
            data = self._post(url, payload)
        except SupportedProviderError as exc:
            if len(batch) <= 1 or not _is_embedding_batch_limit_error(exc):
                raise
            midpoint = max(1, len(batch) // 2)
            return self._embed_batch(batch[:midpoint], model) + self._embed_batch(batch[midpoint:], model)
        vectors: list[list[float]] = []
        for item in data.get("embeddings") or []:
            vector = item.get("values") if isinstance(item, dict) else None
            if isinstance(vector, list):
                vectors.append([float(value) for value in vector])
        if vectors:
            return vectors
        return [self._embed_single_text(model, text) for text in batch]

    def generate(
        self,
        messages: list[dict],
        model_key: str | None = None,
        temperature: float = 0.1,
    ) -> str:
        """Generate text with a Gemini chat model.

        Args:
            messages: Provider-normalized chat messages.
            model_key: Optional explicit model override.
            temperature: Sampling temperature for text generation.

        Returns:
            str: Generated assistant text.
        """
        model = _normalize_model(model_key, self.chat_model)
        system_instruction, contents = self._messages_to_request(messages)
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": temperature},
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        data = self._post(self._request_url(model, "generateContent"), payload)
        return self._extract_gemini_text(data)

    def embed(
        self,
        texts: list[str],
        model_key: str | None = None,
    ) -> list[list[float]]:
        """Embed text using Gemini's embedding APIs.

        Args:
            texts: Input strings to embed.
            model_key: Optional explicit model override.

        Returns:
            list[list[float]]: Embedding vectors in provider order.
        """
        model = _normalize_model(model_key, self.embedding_model)
        vectors: list[list[float]] = []
        for batch in _iter_embedding_batches(texts):
            vectors.extend(self._embed_batch(batch, model))
        return vectors

    def extract_text_from_images(
        self,
        images: list[bytes],
        instruction: str,
        model_key: str | None = None,
    ) -> VisionExtractionResult:
        """Extract text from images with a Gemini multimodal model.

        Args:
            images: Raw image bytes to process.
            instruction: Prompt instructing the model how to extract text.
            model_key: Optional explicit model override.

        Returns:
            VisionExtractionResult: Structured extraction result.
        """
        model = _normalize_model(model_key, self.vision_model or self.chat_model)
        parts: list[dict[str, Any]] = [{"text": instruction}]
        for image in images:
            mime_type = _image_mime(image)
            encoded = base64.b64encode(image).decode("ascii")
            parts.append({"inlineData": {"mimeType": mime_type, "data": encoded}})
        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0.0},
        }
        data = self._post(self._request_url(model, "generateContent"), payload)
        text = self._extract_gemini_text(data)
        return VisionExtractionResult(
            provider="gemini",
            model_key=model,
            text=text,
            raw=data,
            images_processed=len(images),
        )

    def supports_vision(self) -> bool:
        """Return whether a Gemini vision-capable model is available."""
        return bool(self.vision_model or self.chat_model)


class _FallbackProviderClient(_BaseProviderClient):
    """Provider wrapper that retries the next configured provider after quota exhaustion."""

    def __init__(self, candidates: list[tuple[str, _BaseProviderClient]]) -> None:
        """Store ordered provider candidates for retry-on-quota behavior.

        Args:
            candidates: Ordered provider/client pairs in preference order.
        """
        self.candidates = candidates
        self.primary_provider_name = candidates[0][0]
        self.active_provider_name = candidates[0][0]
        self.active_model_key: str | None = None

    def _iterate_candidates(self) -> Iterable[tuple[str, _BaseProviderClient]]:
        """Yield provider candidates in retry order.

        Returns:
            Iterable[tuple[str, _BaseProviderClient]]: Ordered provider/client pairs.
        """
        return list(self.candidates)

    def generate(
        self,
        messages: list[dict],
        model_key: str | None = None,
        temperature: float = 0.1,
    ) -> str:
        """Generate text and fall back after quota exhaustion.

        Args:
            messages: Provider-normalized chat messages.
            model_key: Optional explicit model override for the primary provider.
            temperature: Sampling temperature for text generation.

        Returns:
            str: Generated assistant text.
        """
        last_error: SupportedProviderError | None = None
        for provider_name, client in self._iterate_candidates():
            self.active_provider_name = provider_name
            try:
                provider_model_key = model_key if provider_name == self.primary_provider_name else None
                self.active_model_key = provider_model_key
                return client.generate(messages=messages, model_key=provider_model_key, temperature=temperature)
            except SupportedProviderError as exc:
                last_error = exc
                if not is_quota_exhausted_error(exc):
                    raise
                continue
        raise last_error or SupportedProviderError("No provider candidates were available.")

    def embed(
        self,
        texts: list[str],
        model_key: str | None = None,
    ) -> list[list[float]]:
        """Embed text and fall back after quota exhaustion.

        Args:
            texts: Input strings to embed.
            model_key: Optional explicit model override for the primary provider.

        Returns:
            list[list[float]]: Embedding vectors in provider order.
        """
        last_error: SupportedProviderError | None = None
        for provider_name, client in self._iterate_candidates():
            self.active_provider_name = provider_name
            try:
                provider_model_key = model_key if provider_name == self.primary_provider_name else None
                self.active_model_key = provider_model_key
                return client.embed(texts=texts, model_key=provider_model_key)
            except SupportedProviderError as exc:
                last_error = exc
                if not is_quota_exhausted_error(exc):
                    raise
                continue
        raise last_error or SupportedProviderError("No provider candidates were available.")

    def extract_text_from_images(
        self,
        images: list[bytes],
        instruction: str,
        model_key: str | None = None,
    ) -> VisionExtractionResult:
        """Extract text from images and fall back after quota exhaustion.

        Args:
            images: Raw image bytes to process.
            instruction: Prompt instructing the model how to extract text.
            model_key: Optional explicit model override for the primary provider.

        Returns:
            VisionExtractionResult: Structured extraction result.
        """
        last_error: SupportedProviderError | None = None
        for provider_name, client in self._iterate_candidates():
            if not client.supports_vision():
                continue
            self.active_provider_name = provider_name
            try:
                provider_model_key = model_key if provider_name == self.primary_provider_name else None
                self.active_model_key = provider_model_key
                return client.extract_text_from_images(
                    images=images,
                    instruction=instruction,
                    model_key=provider_model_key,
                )
            except SupportedProviderError as exc:
                last_error = exc
                if not is_quota_exhausted_error(exc):
                    raise
                continue
        raise last_error or SupportedProviderError("No vision-capable provider candidates were available.")

    def supports_vision(self) -> bool:
        """Return whether any fallback candidate supports vision inputs.

        Returns:
            bool: ``True`` when any candidate supports image inputs.
        """
        return any(client.supports_vision() for _, client in self.candidates)


class ProviderManager:
    """Factory and resolver for generation, embedding, and vision providers."""

    def __init__(self, settings: Any) -> None:
        """Initialize the provider registry from application settings.

        Args:
            settings: Loaded application settings object.
        """
        self.settings = settings
        self._clients: dict[str, _BaseProviderClient] = {}

    def _supported_generation_names(self) -> tuple[str, ...]:
        """Return provider names supported by the application."""
        return ("mistral", "gemini", "openai_compatible")

    def _generation_provider_candidates(self, requested_provider: str | None) -> list[str]:
        """Return ordered generation providers for the current request.

        Args:
            requested_provider: Explicit provider name or ``None``/``auto``.

        Returns:
            list[str]: Ordered provider names in retry preference order.
        """
        primary = self._normalized_provider_name(requested_provider)
        if requested_provider and requested_provider.strip().lower() not in {"", "auto"}:
            return [primary]
        candidates = [primary]
        for provider in self._supported_generation_names():
            if provider != primary:
                candidates.append(provider)
        return candidates

    def _embedding_provider_candidates(self) -> list[str]:
        """Return ordered embedding providers in fallback order.

        Returns:
            list[str]: Ordered provider names for embeddings.
        """
        primary = (
            getattr(self.settings, "default_embedding_provider", None)
            or getattr(self.settings, "default_provider", "gemini")
        ).strip().lower()
        if primary not in self._supported_generation_names():
            primary = "gemini"
        candidates = [primary]
        for provider in self._supported_generation_names():
            if provider != primary:
                candidates.append(provider)
        return candidates

    def _normalized_provider_name(self, requested_provider: str | None) -> str:
        """Normalize a requested provider name and resolve `auto`."""
        provider = (requested_provider or "").strip().lower()
        if not provider or provider == "auto":
            provider = (getattr(self.settings, "default_provider", "gemini") or "gemini").strip().lower()
        if provider not in self._supported_generation_names():
            raise SupportedProviderError(
                f"Unsupported provider '{requested_provider}'. Supported providers: {', '.join(self._supported_generation_names())}."
            )
        return provider

    def _client_for(self, provider: str) -> _BaseProviderClient:
        """Instantiate and cache the client for a named provider."""
        if provider in self._clients:
            return self._clients[provider]

        if provider == "mistral":
            client = _OpenAIStyleProviderClient(
                provider_name="mistral",
                api_key=getattr(self.settings, "mistral_api_key", None),
                api_url=getattr(self.settings, "mistral_api_url", "https://api.mistral.ai/v1"),
                chat_model=getattr(self.settings, "mistral_chat_model", None)
                or getattr(self.settings, "default_chat_model", None)
                or "mistral-small-latest",
                embedding_model=getattr(self.settings, "mistral_embedding_model", None)
                or getattr(self.settings, "default_embedding_model", None)
                or "mistral-embed",
                vision_model=getattr(self.settings, "mistral_vision_model", None)
                or getattr(self.settings, "mistral_chat_model", None)
                or getattr(self.settings, "default_vision_model", None),
            )
        elif provider == "gemini":
            client = _GeminiProviderClient(
                api_key=getattr(self.settings, "gemini_api_key", None),
                api_url=getattr(self.settings, "gemini_api_url", "https://generativelanguage.googleapis.com/v1beta"),
                chat_model=getattr(self.settings, "gemini_chat_model", None)
                or getattr(self.settings, "default_chat_model", None)
                or "gemini-2.5-flash-lite",
                embedding_model=getattr(self.settings, "gemini_embedding_model", None)
                or getattr(self.settings, "default_embedding_model", None)
                or "gemini-embedding-001",
                vision_model=getattr(self.settings, "gemini_vision_model", None)
                or getattr(self.settings, "gemini_chat_model", None)
                or getattr(self.settings, "default_vision_model", None)
                or "gemini-2.5-flash-lite",
                embedding_output_dimensionality=getattr(self.settings, "embedding_dim", None),
            )
        elif provider == "openai_compatible":
            client = _OpenAIStyleProviderClient(
                provider_name="openai_compatible",
                api_key=getattr(self.settings, "openai_compatible_api_key", None),
                api_url=getattr(self.settings, "openai_compatible_api_url", None)
                or "https://api.openai.com/v1",
                chat_model=getattr(self.settings, "openai_compatible_chat_model", None)
                or getattr(self.settings, "default_chat_model", None)
                or "gpt-4o-mini",
                embedding_model=getattr(self.settings, "openai_compatible_embedding_model", None)
                or getattr(self.settings, "default_embedding_model", None)
                or "text-embedding-3-small",
                vision_model=getattr(self.settings, "default_vision_model", None),
            )
        else:
            raise SupportedProviderError(f"Unsupported provider '{provider}'.")

        self._clients[provider] = client
        return client

    def resolve_generation_provider(
        self, requested_provider: str | None
    ) -> tuple[str, _BaseProviderClient]:
        """Resolve the provider used for answer generation.

        Args:
            requested_provider: Explicit provider name or ``None``/``auto``.

        Returns:
            tuple[str, _BaseProviderClient]: Provider name and initialized client.
        """
        candidates = self._generation_provider_candidates(requested_provider)
        if len(candidates) == 1:
            provider = candidates[0]
            return provider, self._client_for(provider)
        primary = candidates[0]
        return primary, _FallbackProviderClient(
            [(provider, self._client_for(provider)) for provider in candidates]
        )

    def get_embedding_provider(self) -> tuple[str, _BaseProviderClient]:
        """Resolve the provider used for embedding generation.

        Returns:
            tuple[str, _BaseProviderClient]: Provider name and initialized client.
        """
        candidates = self._embedding_provider_candidates()
        primary = candidates[0]
        if len(candidates) == 1:
            return primary, self._client_for(primary)
        return primary, _FallbackProviderClient(
            [(provider, self._client_for(provider)) for provider in candidates]
        )

    def _vision_provider_candidates(self) -> list[str]:
        """Return vision-provider candidates in preference order."""
        raw_candidates = [
            getattr(self.settings, "default_vision_provider", None),
            getattr(self.settings, "default_provider", None),
            "gemini",
            "mistral",
            "openai_compatible",
        ]
        seen: set[str] = set()
        candidates: list[str] = []
        for value in raw_candidates:
            provider = (value or "").strip().lower()
            if not provider or provider in seen:
                continue
            seen.add(provider)
            candidates.append(provider)
        return candidates

    def get_vision_provider(self) -> tuple[str, _BaseProviderClient]:
        """Resolve the preferred provider for image-based extraction.

        Returns:
            tuple[str, _BaseProviderClient]: Provider name and initialized client.
        """
        candidates: list[tuple[str, _BaseProviderClient]] = []
        for provider in self._vision_provider_candidates():
            if provider not in self._supported_generation_names():
                continue
            client = self._client_for(provider)
            if client.supports_vision():
                candidates.append((provider, client))
        if candidates:
            if len(candidates) == 1:
                return candidates[0]
            return candidates[0][0], _FallbackProviderClient(candidates)
        fallback = "gemini"
        return fallback, self._client_for(fallback)
