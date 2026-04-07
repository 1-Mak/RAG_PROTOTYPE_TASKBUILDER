"""CLI точка входа: команды ingest и query."""

import click


@click.group()
def cli():
    """1C Task Writing Assistant — генерация постановок задач по образцам."""
    pass


@cli.command()
@click.option("--data-dir", default="./data", help="Папка с CSV/XLSX файлами")
@click.option("--chroma-dir", default=None, help="Папка для ChromaDB (по умолчанию из .env)")
@click.option("--rebuild", is_flag=True, help="Пересоздать коллекцию с нуля")
def ingest(data_dir: str, chroma_dir: str | None, rebuild: bool):
    """Индексация задач из CSV/XLSX в ChromaDB."""
    from config import settings

    if chroma_dir:
        settings.chroma_persist_dir = chroma_dir

    from ingest.loader import load_all
    from ingest.parser import parse_all
    from ingest.embedder import embed_tasks

    click.echo("=== Индексация задач ===\n")

    # 1. Загрузка
    click.echo("[1/3] Загрузка файлов...")
    raw_tasks = load_all(data_dir)

    if not raw_tasks:
        click.echo("Не найдено задач для индексации.")
        return

    # 2. Парсинг
    click.echo("\n[2/3] Парсинг описаний...")
    parsed_tasks = parse_all(raw_tasks)

    # 3. Эмбеддинг и запись
    click.echo("\n[3/3] Индексация в ChromaDB...")
    chunk_count = embed_tasks(parsed_tasks, rebuild=rebuild)

    click.echo(f"\nГотово! Записано {chunk_count} chunks.")


@cli.command()
@click.argument("query_text")
@click.option("--source", default=None, help="Фильтр по источнику (имя файла)")
@click.option("--top-k", default=None, type=int, help="Количество примеров")
@click.option("--show-examples", is_flag=True, help="Показать найденные примеры")
def query(query_text: str, source: str | None, top_k: int | None, show_examples: bool):
    """Генерация постановки задачи по короткому описанию."""
    from retrieve.searcher import search
    from generate.prompt_builder import build_prompt
    from generate.generator import generate_task

    click.echo("=== Генерация постановки задачи ===\n")

    # 1. Поиск похожих задач
    click.echo("[1/3] Поиск похожих задач...")
    results = search(query_text, top_k=top_k, source_filter=source)

    if not results:
        click.echo("Не найдено похожих задач в базе. Генерация без примеров...")

    click.echo(f"  Найдено {len(results)} похожих задач")

    if show_examples and results:
        click.echo("\n--- Найденные примеры ---")
        for i, r in enumerate(results, 1):
            similarity = 1 - r.distance
            click.echo(f"\n{i}. [{similarity:.0%}] {r.title} (из {r.source_file})")
        click.echo("--- Конец примеров ---\n")

    # 2. Сборка промпта
    click.echo("[2/3] Сборка промпта...")
    system_prompt, user_prompt = build_prompt(query_text, results)

    # 3. Генерация
    click.echo("[3/3] Генерация через Claude API...\n")
    result_text = generate_task(system_prompt, user_prompt)

    click.echo("=" * 60)
    click.echo(result_text)
    click.echo("=" * 60)


if __name__ == "__main__":
    cli()
