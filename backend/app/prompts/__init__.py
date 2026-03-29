"""Prompt loading and rendering helpers."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from app.utils.legal_branches import legal_branch_label


PROMPTS_DIR = Path(__file__).resolve().parent


@lru_cache
def _load_prompt_template(filename: str) -> str:
    """Load a prompt template file from the prompts package.

    Args:
        filename: Template filename inside the prompts directory.

    Returns:
        str: Template text content.
    """
    return (PROMPTS_DIR / filename).read_text(encoding="utf-8").strip()


def render_chat_system_prompt(
    sources_block: str,
    legal_branch: str,
    answer_contract: str,
    allowed_markers: str,
) -> str:
    """Render the grounded chat system prompt.

    Args:
        sources_block: Preformatted evidence block for the current turn.
        legal_branch: Active branch filter for the current turn.
        answer_contract: Exact output format the model must follow.
        allowed_markers: Comma-separated citation markers allowed in the answer.

    Returns:
        str: Final system prompt text.
    """
    if legal_branch not in {"", "all"}:
        branch_context = (
            f"ركز على فرع قانوني محدد هو: {legal_branch_label(legal_branch)}. "
            "إذا كانت المصادر المعروضة لا تكفي لهذا الفرع فاذكر ذلك صراحة."
        )
    else:
        branch_context = "يمكنك النظر في جميع الفروع القانونية المتاحة داخل المصادر المعروضة."
    template = _load_prompt_template("chat_system_prompt.txt")
    return template.format(
        branch_context=branch_context,
        sources_block=sources_block,
        answer_contract=answer_contract,
        allowed_markers=allowed_markers,
    )


def render_vision_instruction(filename: str, page_number: int | None = None) -> str:
    """Render the vision extraction prompt for an uploaded file.

    Args:
        filename: Original uploaded filename.
        page_number: Optional page number for paginated documents.

    Returns:
        str: Final vision-extraction instruction.
    """
    page_suffix = f" للصفحة {page_number}" if page_number else ""
    template = _load_prompt_template("vision_extraction_prompt.txt")
    return template.format(filename=filename, page_suffix=page_suffix)
