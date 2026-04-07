"""Сборка промпта для Claude API."""

from pathlib import Path

from config import settings
from retrieve.searcher import SearchResult


TEMPLATES_DIR = Path(__file__).parent.parent / "templates"
MAX_EXAMPLE_LEN = 1500


def _load_system_prompt_template() -> str:
    """Загружает шаблон системного промпта."""
    path = TEMPLATES_DIR / "system_prompt.md"
    return path.read_text(encoding="utf-8")


def _format_example(index: int, result: SearchResult) -> str:
    """Форматирует один пример для промпта."""
    # Cosine distance → similarity score
    similarity = 1 - result.distance

    text = result.document
    if len(text) > MAX_EXAMPLE_LEN:
        text = text[:MAX_EXAMPLE_LEN] + "\n\n[...обрезано...]"

    return (
        f"---\n"
        f"**Пример {index}. {result.title}**\n"
        f"(Релевантность: {similarity:.0%})\n\n"
        f"{text}\n"
        f"---"
    )


def _estimate_tokens(text: str) -> int:
    """Грубая оценка токенов (~1 токен на 3.5 символа для русского текста)."""
    return len(text) // 4


def build_examples_block(results: list[SearchResult]) -> str:
    """Формирует блок с примерами, соблюдая лимит токенов."""
    examples = []
    total_tokens = 0

    for i, result in enumerate(results, 1):
        example_text = _format_example(i, result)
        example_tokens = _estimate_tokens(example_text)

        if total_tokens + example_tokens > settings.max_example_tokens:
            break

        examples.append(example_text)
        total_tokens += example_tokens

    if not examples:
        return "*Похожих задач в базе не найдено.*"

    return "\n\n".join(examples)


def build_prompt(
    user_query: str,
    results: list[SearchResult],
) -> tuple[str, str]:
    """
    Собирает system prompt и user prompt.

    Returns:
        (system_prompt, user_prompt)
    """
    template = _load_system_prompt_template()
    examples_block = build_examples_block(results)

    system_prompt = template.replace("{retrieved_examples}", examples_block)

    user_prompt = (
        f"Напиши постановку задачи по следующему описанию:\n\n"
        f"{user_query}"
    )

    return system_prompt, user_prompt
