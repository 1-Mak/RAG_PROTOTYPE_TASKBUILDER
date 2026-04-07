"""Вызов Claude API для генерации постановки задачи."""

import anthropic

from config import settings


def generate_task(system_prompt: str, user_prompt: str) -> str:
    """
    Отправляет промпт в Claude API и возвращает сгенерированный текст.
    """
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    message = client.messages.create(
        model=settings.llm_model,
        max_tokens=4096,
        temperature=0.3,
        system=system_prompt,
        messages=[
            {"role": "user", "content": user_prompt},
        ],
    )

    return message.content[0].text
