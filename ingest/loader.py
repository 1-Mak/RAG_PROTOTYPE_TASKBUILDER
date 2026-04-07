"""Чтение CSV/XLSX файлов и преобразование в список RawTask."""

import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class RawTask:
    id: str
    title: str
    description: str
    task_type: str
    labels: list[str] = field(default_factory=list)
    state: str = ""
    source_file: str = ""


def _parse_labels(raw: str | float) -> list[str]:
    """Парсит строку с лейблами (через запятую) в список."""
    if not isinstance(raw, str) or not raw.strip():
        return []
    return [label.strip() for label in raw.split(",") if label.strip()]


def load_file(file_path: Path) -> list[RawTask]:
    """Загружает один CSV или XLSX файл и возвращает список RawTask."""
    ext = file_path.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(file_path, dtype=str)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(file_path, dtype=str)
    else:
        return []

    df = df.fillna("")
    tasks = []
    source_name = file_path.name

    for _, row in df.iterrows():
        task_id = str(row.get("IID", row.get("iid", row.get("Id", "")))).strip()
        title = str(row.get("Title", row.get("title", ""))).strip()
        description = str(row.get("Description", row.get("description", ""))).strip()
        task_type = str(row.get("Type", row.get("type", ""))).strip()
        labels_raw = str(row.get("Labels", row.get("labels", "")))
        state = str(row.get("State", row.get("state", ""))).strip()

        if not task_id or not title:
            continue

        tasks.append(RawTask(
            id=task_id,
            title=title,
            description=description,
            task_type=task_type,
            labels=_parse_labels(labels_raw),
            state=state,
            source_file=source_name,
        ))

    return tasks


def load_all(data_dir: str) -> list[RawTask]:
    """Загружает все CSV/XLSX из папки. Дедупликация по (source_file, id)."""
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Папка с данными не найдена: {data_dir}")

    all_tasks: list[RawTask] = []
    seen: set[tuple[str, str]] = set()

    for file_path in sorted(data_path.iterdir()):
        if file_path.suffix.lower() not in (".csv", ".xlsx", ".xls"):
            continue

        print(f"  Загрузка {file_path.name}...")
        tasks = load_file(file_path)

        for task in tasks:
            key = (task.source_file, task.id)
            if key not in seen:
                seen.add(key)
                all_tasks.append(task)

        print(f"    Загружено {len(tasks)} задач")

    print(f"Всего задач после дедупликации: {len(all_tasks)}")
    return all_tasks
