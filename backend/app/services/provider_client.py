from __future__ import annotations

from dataclasses import dataclass
import base64
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from typing import Any, Iterable


@dataclass
class VisionExtractionResult:
    provider: str
    model_key: str | None
    text: str
    raw: dict[str, Any] | None = None
    images_processed: int = 0


class SupportedProviderError(ValueError):
    pass


class _BaseProviderClient:
    def generate(
        self,
        messages: list[dict],
        model_key: str | None = None,
        temperature: float = 0.1,
    ) -> str:
        raise NotImplementedError

    def embed(
        self,
        texts: list[str],
        model_key: str | None = None,
    ) -> list[list[float]]:
        raise NotImplementedError

    def extract_text_from_images(
        self,
        images: list[bytes],
        instruction: str,
        model_key: str | None = None,
    ) -> VisionExtractionResult:
        raise NotImplementedError


def _compact_text(value: Any) -> str:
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
    model = (model_key or fallback or "").strip()
    if not model:
        raise SupportedProviderError("No model is configured for this provider.")
    return model


class _OpenAIStyleProviderClient(_BaseProviderClient):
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
        self.provider_name = provider_name
        self.api_key = api_key or ""
        self.api_url = api_url.rstrip("/")
        self.chat_model = chat_model
        self.embedding_model = embedding_model
        self.vision_model = vision_model
        self.default_temperature = default_temperature

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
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

    def generate(
        self,
        messages: list[dict],
        model_key: str | None = None,
        temperature: float = 0.1,
    ) -> str:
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
        model = _normalize_model(model_key, self.embedding_model)
        payload = {"model": model, "input": texts}
        data = self._post("/embeddings", payload)
        return self._extract_embedding_vectors(data)

    def extract_text_from_images(
        self,
        images: list[bytes],
        instruction: str,
        model_key: str | None = None,
    ) -> VisionExtractionResult:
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


class _GeminiProviderClient(_BaseProviderClient):
    def __init__(
        self,
        *,
        api_key: str | None,
        api_url: str,
        chat_model: str | None,
        embedding_model: str | None,
        vision_model: str | None,
        default_temperature: float = 0.1,
    ) -> None:
        self.api_key = api_key or ""
        self.api_url = api_url.rstrip("/")
        self.chat_model = chat_model
        self.embedding_model = embedding_model
        self.vision_model = vision_model
        self.default_temperature = default_temperature

    def _request_url(self, model: str, suffix: str) -> str:
        return f"{self.api_url}/models/{model}:{suffix}"

    def _post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self.api_key:
            url = f"{url}?{urlencode({'key': self.api_key})}"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=90.0) as response:
                raw = response.read().decode("utf-8")
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore") if exc.fp else ""
            raise SupportedProviderError(
                f"gemini request failed with HTTP {exc.code}: {detail or exc.reason}"
            ) from exc
        except URLError as exc:
            raise SupportedProviderError(f"gemini request failed: {exc.reason}") from exc
        if not raw.strip():
            return {}
        return json.loads(raw)

    def _to_gemini_parts(self, message: dict) -> list[dict[str, Any]]:
        content = message.get("content")
        role = (message.get("role") or "user").strip().lower()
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
        return [{"role": "user" if role == "system" else role, "parts": parts}]

    def _messages_to_request(self, messages: list[dict]) -> tuple[str | None, list[dict[str, Any]]]:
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

    def generate(
        self,
        messages: list[dict],
        model_key: str | None = None,
        temperature: float = 0.1,
    ) -> str:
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
        model = _normalize_model(model_key, self.embedding_model)
        url = self._request_url(model, "batchEmbedContents")
        requests = []
        for text in texts:
            requests.append(
                {
                    "model": f"models/{model}",
                    "content": {"parts": [{"text": text}]},
                }
            )
        payload = {"requests": requests}
        data = self._post(url, payload)
        vectors: list[list[float]] = []
        for item in data.get("embeddings") or []:
            vector = item.get("values") if isinstance(item, dict) else None
            if isinstance(vector, list):
                vectors.append([float(value) for value in vector])
        if vectors:
            return vectors
        # Fallback to one-by-one embedding if the batch shape is unavailable.
        vectors = []
        for text in texts:
            single = self._post(
                self._request_url(model, "embedContent"),
                {"content": {"parts": [{"text": text}]}},
            )
            vector = (
                single.get("embedding", {}).get("values")
                if isinstance(single.get("embedding"), dict)
                else single.get("embedding")
            )
            if not isinstance(vector, list):
                raise SupportedProviderError("Gemini embedding response did not contain vectors.")
            vectors.append([float(value) for value in vector])
        return vectors

    def extract_text_from_images(
        self,
        images: list[bytes],
        instruction: str,
        model_key: str | None = None,
    ) -> VisionExtractionResult:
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


class ProviderManager:
    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self._clients: dict[str, _BaseProviderClient] = {}

    def _supported_generation_names(self) -> tuple[str, ...]:
        return ("mistral", "gemini", "openai_compatible")

    def _normalized_provider_name(self, requested_provider: str | None) -> str:
        provider = (requested_provider or "").strip().lower()
        if not provider or provider == "auto":
            provider = (getattr(self.settings, "default_provider", "mistral") or "mistral").strip().lower()
        if provider not in self._supported_generation_names():
            raise SupportedProviderError(
                f"Unsupported provider '{requested_provider}'. Supported providers: {', '.join(self._supported_generation_names())}."
            )
        return provider

    def _client_for(self, provider: str) -> _BaseProviderClient:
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
                or "gemini-2.0-flash",
                embedding_model=getattr(self.settings, "gemini_embedding_model", None)
                or getattr(self.settings, "default_embedding_model", None)
                or "text-embedding-004",
                vision_model=getattr(self.settings, "gemini_vision_model", None)
                or getattr(self.settings, "gemini_chat_model", None)
                or getattr(self.settings, "default_vision_model", None)
                or "gemini-2.0-flash",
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
        provider = self._normalized_provider_name(requested_provider)
        return provider, self._client_for(provider)

    def get_embedding_provider(self) -> tuple[str, _BaseProviderClient]:
        provider = (
            getattr(self.settings, "default_embedding_provider", None)
            or getattr(self.settings, "default_provider", "mistral")
        ).strip().lower()
        if provider not in self._supported_generation_names():
            provider = "mistral"
        return provider, self._client_for(provider)

    def get_vision_provider(self) -> tuple[str, _BaseProviderClient]:
        provider = (
            getattr(self.settings, "default_vision_provider", None)
            or getattr(self.settings, "default_provider", "gemini")
        ).strip().lower()
        if provider not in self._supported_generation_names():
            provider = "gemini"
        return provider, self._client_for(provider)
