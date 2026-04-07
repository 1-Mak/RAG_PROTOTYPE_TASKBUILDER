"""Парсинг Description задачи на структурированные секции."""

import re
from dataclasses import dataclass, field

from ingest.loader import RawTask


@dataclass
class ParsedTask:
    id: str
    title: str
    problem: str | None = None
    user_role: str | None = None
    scenario: str | None = None
    solution: str | None = None
    raw_description: str = ""
    labels: list[str] = field(default_factory=list)
    source_file: str = ""
    is_well_structured: bool = False


# Паттерны для секций (поддержка ** и # разметки)
SECTION_PATTERNS = {
    "problem": re.compile(
        r"(?:\*{2}|#{1,4}\s*\*{0,2})\s*Существует проблема.*?(?:\*{2})?\s*\n",
        re.IGNORECASE,
    ),
    "user_role": re.compile(
        r"(?:\*{2}|#{1,4}\s*\*{0,2})\s*Кто будет работать.*?(?:\*{2})?\s*\n",
        re.IGNORECASE,
    ),
    "scenario": re.compile(
        r"(?:\*{2}|#{1,4}\s*\*{0,2})\s*Сценарий работы.*?(?:\*{2})?\s*\n",
        re.IGNORECASE,
    ),
    "solution": re.compile(
        r"(?:\*{2}|#{1,4}\s*\*{0,2})\s*Вариант решения.*?(?:\*{2})?\s*\n",
        re.IGNORECASE,
    ),
}

# Общий паттерн для любого заголовка секции
ANY_SECTION_HEADER = re.compile(
    r"(?:\*{2}|#{1,4}\s*\*{0,2})\s*(?:Существует проблема|Кто будет работать|Сценарий работы|Вариант решения)",
    re.IGNORECASE,
)


def _extract_section(text: str, pattern: re.Pattern) -> str | None:
    """Извлекает текст секции от её заголовка до следующего заголовка или конца."""
    match = pattern.search(text)
    if not match:
        return None

    start = match.end()

    # Ищем начало следующей секции
    next_header = ANY_SECTION_HEADER.search(text, start)
    end = next_header.start() if next_header else len(text)

    content = text[start:end].strip()
    return content if content else None


def parse_task(raw: RawTask) -> ParsedTask:
    """Парсит RawTask в ParsedTask с извлечением секций."""
    description = raw.description

    problem = _extract_section(description, SECTION_PATTERNS["problem"])
    user_role = _extract_section(description, SECTION_PATTERNS["user_role"])
    scenario = _extract_section(description, SECTION_PATTERNS["scenario"])
    solution = _extract_section(description, SECTION_PATTERNS["solution"])

    # Считаем задачу хорошо структурированной если >= 2 секции распарсились
    filled_sections = sum(1 for s in [problem, user_role, scenario, solution] if s)
    is_well_structured = filled_sections >= 2

    return ParsedTask(
        id=raw.id,
        title=raw.title,
        problem=problem,
        user_role=user_role,
        scenario=scenario,
        solution=solution,
        raw_description=description,
        labels=raw.labels,
        source_file=raw.source_file,
        is_well_structured=is_well_structured,
    )


def parse_all(raw_tasks: list[RawTask]) -> list[ParsedTask]:
    """Парсит список RawTask в ParsedTask."""
    parsed = [parse_task(t) for t in raw_tasks]
    well_structured = sum(1 for t in parsed if t.is_well_structured)
    print(f"Распарсено задач: {len(parsed)}, хорошо структурированных: {well_structured}")
    return parsed
