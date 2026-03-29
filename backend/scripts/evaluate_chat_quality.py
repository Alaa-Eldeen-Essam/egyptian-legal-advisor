from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

from fastapi.testclient import TestClient


BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


LEGAL_SECTIONS = ("الخلاصة", "الأساس القانوني", "المصادر", "تنبيه")


@dataclass
class CaseResult:
    """Structured result for one evaluation case."""

    case_id: str
    provider: str
    passed: bool
    used_fallback: bool
    has_sections: bool
    has_summary_citation: bool
    has_basis_citation: bool
    has_expected_content: bool
    sources_count: int
    answer_preview: str
    error: str | None = None


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for evaluation runs."""
    parser = argparse.ArgumentParser(description="Evaluate legal chat quality against regression fixtures.")
    parser.add_argument("--provider", required=True, choices=["mistral", "gemini"])
    parser.add_argument("--fixtures", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _default_fixture_path(provider: str) -> Path:
    """Return the default fixture file path for a provider."""
    return BACKEND_DIR / "evals" / "fixtures" / f"{provider}_regression_cases.json"


def _parse_sse(text: str) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None]:
    """Parse a text/event-stream body into answer text and terminal payloads."""
    answer_parts: list[str] = []
    done_payload = None
    error_payload = None
    current_event = None
    current_data: list[str] = []

    def flush() -> None:
        nonlocal done_payload, error_payload, current_event, current_data
        if not current_data:
            current_event = None
            return
        payload = json.loads("\n".join(current_data))
        event = current_event or payload.get("signal")
        if event == "delta":
            delta = payload.get("delta")
            if isinstance(delta, str):
                answer_parts.append(delta)
        elif event == "done":
            done_payload = payload
        elif event == "error":
            error_payload = payload
        current_event = None
        current_data = []

    for raw_line in text.splitlines():
        line = raw_line.rstrip("\r")
        if not line:
            flush()
            continue
        if line.startswith("event:"):
            current_event = line.split(":", 1)[1].strip()
            continue
        if line.startswith("data:"):
            current_data.append(line.split(":", 1)[1].strip())

    flush()
    return "".join(answer_parts), done_payload, error_payload


def _section_slice(answer: str, start: str, end: str | None) -> str:
    """Extract a named section body from a structured answer."""
    if start not in answer:
        return ""
    after = answer.split(start, 1)[1]
    if end and end in after:
        return after.split(end, 1)[0]
    return after


def _evaluate_case(client: TestClient, provider: str, case: dict[str, Any]) -> CaseResult:
    """Run one regression case through upload and chat endpoints."""
    created_document_ids: list[int] = []
    created_conversation_ids: list[int] = []
    try:
        files = []
        for document in case.get("documents", []):
            files.append(
                (
                    "files",
                    (
                        document["filename"],
                        str(document["content"]).encode("utf-8"),
                        "text/plain",
                    ),
                )
            )
        upload_response = client.post("/api/documents/upload", files=files)
        upload_payload = upload_response.json()
        created_document_ids.extend(upload_payload.get("document_ids", []))

        response = client.post(
            "/api/chat/stream",
            json={
                "message": case["question"],
                "retrieval_mode": case.get("retrieval_mode", "documents"),
                "provider": provider,
                "legal_branch": case.get("legal_branch", "all"),
            },
        )
        answer, done_payload, error_payload = _parse_sse(response.text)
        if isinstance((done_payload or {}).get("conversation_id"), int):
            created_conversation_ids.append(done_payload["conversation_id"])

        if error_payload is not None:
            return CaseResult(
                case_id=case["case_id"],
                provider=provider,
                passed=False,
                used_fallback=False,
                has_sections=False,
                has_summary_citation=False,
                has_basis_citation=False,
                has_expected_content=False,
                sources_count=0,
                answer_preview=answer[:500],
                error=str(error_payload.get("detail") or error_payload),
            )

        has_sections = all(section in answer for section in LEGAL_SECTIONS)
        summary_body = _section_slice(answer, "الخلاصة", "الأساس القانوني")
        basis_body = _section_slice(answer, "الأساس القانوني", "المصادر")
        used_fallback = "تم استخدام هذا الرد الاحتياطي" in answer or "الصياغة التوليدية لم تستوف" in answer
        has_summary_citation = "[1]" in summary_body or "[2]" in summary_body or "[3]" in summary_body
        has_basis_citation = "[1]" in basis_body or "[2]" in basis_body or "[3]" in basis_body
        expected_terms = case.get("must_include_any", [])
        has_expected_content = any(term in answer for term in expected_terms) if expected_terms else True
        sources_count = len((done_payload or {}).get("sources", []))
        passed = all(
            [
                response.status_code == 200,
                has_sections,
                has_summary_citation,
                has_basis_citation,
                has_expected_content,
                not used_fallback,
                sources_count >= 1,
            ]
        )
        return CaseResult(
            case_id=case["case_id"],
            provider=provider,
            passed=passed,
            used_fallback=used_fallback,
            has_sections=has_sections,
            has_summary_citation=has_summary_citation,
            has_basis_citation=has_basis_citation,
            has_expected_content=has_expected_content,
            sources_count=sources_count,
            answer_preview=answer[:500],
            error=None,
        )
    finally:
        for conversation_id in created_conversation_ids:
            try:
                client.delete(f"/api/chat/conversations/{conversation_id}")
            except Exception:
                pass
        for document_id in created_document_ids:
            try:
                client.delete(f"/api/documents/{document_id}")
            except Exception:
                pass


def main() -> None:
    """Run regression evaluation and print a JSON summary."""
    args = _parse_args()
    fixture_path = args.fixtures or _default_fixture_path(args.provider)
    payload = json.loads(fixture_path.read_text(encoding="utf-8"))
    client = TestClient(app)

    case_results = [_evaluate_case(client, args.provider, case) for case in payload.get("cases", [])]
    total = len(case_results)
    summary = {
        "provider": args.provider,
        "fixture_path": str(fixture_path),
        "total_cases": total,
        "passed_cases": sum(1 for item in case_results if item.passed),
        "fallback_rate": (sum(1 for item in case_results if item.used_fallback) / total) if total else 0.0,
        "section_success_rate": (sum(1 for item in case_results if item.has_sections) / total) if total else 0.0,
        "summary_citation_rate": (sum(1 for item in case_results if item.has_summary_citation) / total) if total else 0.0,
        "basis_citation_rate": (sum(1 for item in case_results if item.has_basis_citation) / total) if total else 0.0,
        "expected_content_rate": (sum(1 for item in case_results if item.has_expected_content) / total) if total else 0.0,
        "results": [item.__dict__ for item in case_results],
    }

    rendered = json.dumps(summary, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
