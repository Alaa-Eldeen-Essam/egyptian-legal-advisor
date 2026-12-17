from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app import main as main_module
from app.db.database import Base, get_db
from app.db import database
from app.main import app
from app.routes import chat as chat_routes
from app.routes import documents as document_routes
from app.services import document_service


class FakeProvider:
    """Minimal provider stub for API-level end-to-end tests."""

    def __init__(self, responses: list[str] | None = None, embedding_dim: int = 1024) -> None:
        self.responses = list(responses or [])
        self.embedding_dim = embedding_dim
        self.generate_calls = 0

    def generate(
        self,
        messages: list[dict],
        model_key: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        self.generate_calls += 1
        if not self.responses:
            raise AssertionError("No fake generation response was configured.")
        return self.responses.pop(0)

    def embed(self, texts: list[str], model_key: str | None = None) -> list[list[float]]:
        return [[0.01] * self.embedding_dim for _ in texts]

    def extract_text_from_images(
        self,
        images: list[bytes],
        instruction: str,
        model_key: str | None = None,
    ) -> SimpleNamespace:
        raise AssertionError("Vision extraction is not expected in these text-upload tests.")

    def supports_vision(self) -> bool:
        return True


class FakeProviderManager:
    """Provider-manager stub that routes all capabilities to one fake provider."""

    def __init__(self, provider: FakeProvider, provider_name: str = "mistral") -> None:
        self.provider = provider
        self.provider_name = provider_name

    def resolve_generation_provider(self, requested_provider: str | None) -> tuple[str, FakeProvider]:
        return requested_provider or self.provider_name, self.provider

    def get_embedding_provider(self) -> tuple[str, FakeProvider]:
        return self.provider_name, self.provider

    def get_vision_provider(self) -> tuple[str, FakeProvider]:
        return self.provider_name, self.provider


def _parse_sse_payload(raw_text: str) -> list[dict]:
    """Parse an SSE response body into a sequence of JSON payloads."""
    events: list[dict] = []
    current_event = ""
    current_data: list[str] = []
    for line in raw_text.splitlines():
        if line.startswith("event:"):
            current_event = line.split(":", 1)[1].strip()
            continue
        if line.startswith("data:"):
            current_data.append(line.split(":", 1)[1].strip())
            continue
        if line.strip():
            continue
        if current_data:
            payload = json.loads("".join(current_data))
            payload["event"] = current_event
            events.append(payload)
            current_event = ""
            current_data = []
    if current_data:
        payload = json.loads("".join(current_data))
        payload["event"] = current_event
        events.append(payload)
    return events


@pytest.fixture()
def api_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    """Yield a TestClient backed by an isolated PostgreSQL schema."""
    from app.core.config import get_settings

    settings = get_settings()
    schema_name = f"test_{uuid4().hex}"
    admin_engine = create_engine(settings.database_url, future=True, pool_pre_ping=True)
    test_engine = create_engine(
        settings.database_url,
        future=True,
        pool_pre_ping=True,
        connect_args={"options": f"-csearch_path={schema_name},public", "application_name": schema_name},
    ).execution_options(schema_translate_map={None: schema_name})  # every table lives in the test schema
    try:
        with admin_engine.begin() as connection:
            connection.execute(text(f'CREATE SCHEMA "{schema_name}"'))
        with test_engine.begin() as connection:
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(bind=test_engine)
    except Exception as exc:  # pragma: no cover - environment dependent
        test_engine.dispose()
        with admin_engine.begin() as connection:
            connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE'))
        admin_engine.dispose()
        pytest.skip(f"PostgreSQL schema for API tests could not be initialized: {exc}")

    TestSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    upload_dir = tmp_path / "uploads"

    monkeypatch.setattr(main_module, "init_db", lambda: None)
    monkeypatch.setattr(database, "init_db", lambda: None)
    monkeypatch.setattr(main_module.settings, "upload_dir", str(upload_dir))
    monkeypatch.setattr(document_service.settings, "upload_dir", str(upload_dir))

    def override_get_db():
        db = TestSessionLocal()
        try:
            db.execute(text(f'SET search_path TO "{schema_name}", public'))
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()
    test_engine.dispose()
    with admin_engine.begin() as connection:
        # a streamed response can leave its session open; close only this test's connections before dropping
        connection.execute(
            text("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE application_name = :name"),
            {"name": schema_name},
        )
        connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE'))
    admin_engine.dispose()


def test_upload_override_and_stream_chat_returns_structured_answer_and_sources(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persist a manual branch override and return a structured cited answer."""
    provider = FakeProvider(
        responses=[
            "المحكمة المختصة هي محكمة الأسرة.",
            "جواب ثانٍ غير صالح ولا يلتزم بالقالب أو الاستشهادات.",
            (
                "الخلاصة\n"
                "- المحكمة المختصة هي المحكمة المحددة في المستند المرفوع [1].\n\n"
                "الأساس القانوني\n"
                "- النص المرفوع يبين اختصاص الجهة المختصة بنظر هذا النوع من الدعاوى [1].\n\n"
                "المصادر\n"
                "- [1] family_upload - مادة 1\n\n"
                "تنبيه\n"
                "هذا الرد لأغراض معلوماتية عامة ولا يغني عن استشارة محام مرخص."
            ),
        ]
    )
    manager = FakeProviderManager(provider)
    monkeypatch.setattr(document_routes, "ProviderManager", lambda settings: manager)
    monkeypatch.setattr(chat_routes, "ProviderManager", lambda settings: manager)

    upload_response = api_client.post(
        "/api/documents/upload",
        files=[
            (
                "files",
                (
                    "family_upload.txt",
                    BytesIO(
                        (
                            "المادة 1\n"
                            "تختص محكمة الأسرة بنظر دعاوى النفقة والأحوال الشخصية."
                        ).encode("utf-8")
                    ),
                    "text/plain",
                ),
            )
        ],
        data={"legal_branch": "civil"},
    )
    assert upload_response.status_code == 200
    upload_payload = upload_response.json()
    assert upload_payload["applied_legal_branch"] == "civil"

    documents_response = api_client.get("/api/documents")
    assert documents_response.status_code == 200
    documents_payload = documents_response.json()["documents"]
    assert any(
        item.get("legal_branch") == "civil" and "family_upload" in str(item.get("filename", ""))
        for item in documents_payload
    )

    stream_response = api_client.post(
        "/api/chat/stream",
        json={
            "message": "ما المحكمة المختصة؟",
            "provider": "mistral",
            "retrieval_mode": "documents",
            "legal_branch": "civil",
        },
    )
    assert stream_response.status_code == 200

    events = _parse_sse_payload(stream_response.text)
    done_event = next(event for event in events if event["event"] == "done")
    answer_text = "".join(event.get("delta", "") for event in events if event["event"] == "delta")
    stream_response.close()

    assert "الخلاصة" in answer_text
    assert "درجة الثقة" in answer_text
    assert "الأساس القانوني" in answer_text
    assert "المصادر" in answer_text
    assert "هذا الرد لأغراض معلوماتية عامة" in answer_text
    assert "تم استخدام هذا الرد الاحتياطي" not in answer_text
    assert provider.generate_calls >= 2
    assert done_event["provider_used"] == "mistral"
    assert done_event["answer_confidence"] in {"high", "medium", "low"}
    assert done_event["answer_basis"] in {"official", "library", "supplementary", "mixed"}
    assert done_event["retrieval_summary"]["documents_used"] >= 1
    assert done_event["retrieval_summary"]["web_used"] == 0
    assert done_event["sources"]
    assert done_event["sources"][0]["kind"] == "document"
    assert done_event["sources"][0]["legal_branch"] == "civil"
    assert "grounding_text" not in done_event["sources"][0]
    assert "preview_excerpt" not in done_event["sources"][0]


def test_stream_chat_returns_rule_based_conflict_response_without_generation(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Short-circuit to a deterministic conflict answer when authorities disagree."""
    provider = FakeProvider(responses=["should not be used"])
    manager = FakeProviderManager(provider)
    monkeypatch.setattr(document_routes, "ProviderManager", lambda settings: manager)
    monkeypatch.setattr(chat_routes, "ProviderManager", lambda settings: manager)

    for name, content in (
        (
            "conflict_one.txt",
            "القانون رقم 10 لسنة 2004\nالمادة 1\nيجوز رفع الدعوى أمام محكمة الأسرة.",
        ),
        (
            "conflict_two.txt",
            "القانون رقم 10 لسنة 2004\nالمادة 1\nلا يجوز رفع الدعوى أمام محكمة الأسرة.",
        ),
    ):
        upload_response = api_client.post(
            "/api/documents/upload",
            files=[("files", (name, BytesIO(content.encode("utf-8")), "text/plain"))],
            data={"legal_branch": "family"},
        )
        assert upload_response.status_code == 200

    stream_response = api_client.post(
        "/api/chat/stream",
        json={
            "message": "هل يجوز رفع الدعوى أمام محكمة الأسرة؟",
            "provider": "mistral",
            "retrieval_mode": "documents",
            "legal_branch": "family",
        },
    )
    assert stream_response.status_code == 200

    events = _parse_sse_payload(stream_response.text)
    answer_text = "".join(event.get("delta", "") for event in events if event["event"] == "delta")
    stream_response.close()

    assert "درجة الثقة" in answer_text
    assert "تعارض" in answer_text
    assert "لا يمكن تقديم إجابة قانونية قاطعة" in answer_text
    assert "[1]" in answer_text and "[2]" in answer_text
    assert provider.generate_calls == 0
