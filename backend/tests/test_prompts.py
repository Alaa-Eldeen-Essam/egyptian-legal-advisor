from app.prompts import render_chat_system_prompt, render_vision_instruction


def test_render_chat_system_prompt_includes_branch_context_and_sources() -> None:
    """Render the system prompt with branch context and evidence text."""
    prompt = render_chat_system_prompt(
        "[1] قانون الأحوال الشخصية",
        "family",
        "الخلاصة\n- نقطة [1]\n\nالأساس القانوني\n- نقطة [1]\n\nالمصادر\n- [1] مصدر\n\nتنبيه\nتنبيه قانوني",
        "[1]",
    )
    assert "محكمة الأسرة" in prompt
    assert "[1] قانون الأحوال الشخصية" in prompt
    assert "الخلاصة" in prompt
    assert "[1]" in prompt


def test_render_vision_instruction_includes_filename_and_page() -> None:
    """Render the vision prompt with upload filename and page context."""
    prompt = render_vision_instruction("family-law.pdf", 2)
    assert "family-law.pdf" in prompt
    assert "2" in prompt
