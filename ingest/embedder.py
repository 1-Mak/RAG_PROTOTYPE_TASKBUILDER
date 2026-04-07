"""Формирование chunks и запись в ChromaDB."""

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from config import settings
from ingest.parser import ParsedTask


COLLECTION_NAME = "tasks"
MAX_FULL_CHUNK_LEN = 2000


def get_chroma_client() -> chromadb.ClientAPI:
    """Возвращает persistent ChromaDB клиент."""
    return chromadb.PersistentClient(path=settings.chroma_persist_dir)


def get_embedding_function() -> SentenceTransformerEmbeddingFunction:
    """Возвращает embedding function для ChromaDB."""
    return SentenceTransformerEmbeddingFunction(
        model_name=settings.embedding_model,
    )


def _build_chunks(task: ParsedTask) -> list[tuple[str, str, dict]]:
    """
    Строит chunks для одной задачи.
    Возвращает список (id, text, metadata).
    """
    base_metadata = {
        "task_id": task.id,
        "title": task.title,
        "labels": ", ".join(task.labels),
        "source_file": task.source_file,
        "is_well_structured": task.is_well_structured,
    }

    chunks = []

    # Full chunk: title + description
    full_text = f"{task.title}\n{task.raw_description}"
    if len(full_text) > MAX_FULL_CHUNK_LEN:
        full_text = full_text[:MAX_FULL_CHUNK_LEN]

    chunks.append((
        f"{task.id}_full",
        full_text,
        {**base_metadata, "section": "full"},
    ))

    # Дополнительные chunks по секциям (только для хорошо структурированных)
    if task.is_well_structured:
        section_map = {
            "problem": task.problem,
            "scenario": task.scenario,
            "solution": task.solution,
        }
        for section_name, content in section_map.items():
            if content:
                chunks.append((
                    f"{task.id}_{section_name}",
                    f"{task.title}\n{content}",
                    {**base_metadata, "section": section_name},
                ))

    return chunks


def embed_tasks(parsed_tasks: list[ParsedTask], rebuild: bool = False) -> int:
    """
    Записывает задачи в ChromaDB.
    Возвращает количество записанных chunks.
    """
    client = get_chroma_client()
    ef = get_embedding_function()

    if rebuild:
        try:
            client.delete_collection(COLLECTION_NAME)
            print("Коллекция удалена, пересоздаём...")
        except ValueError:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    # Собираем все chunks
    all_ids = []
    all_documents = []
    all_metadatas = []

    for task in parsed_tasks:
        for chunk_id, text, metadata in _build_chunks(task):
            all_ids.append(chunk_id)
            all_documents.append(text)
            all_metadatas.append(metadata)

    if not all_ids:
        print("Нет данных для индексации.")
        return 0

    # Пишем батчами по 500 (ограничение ChromaDB)
    batch_size = 500
    for i in range(0, len(all_ids), batch_size):
        end = min(i + batch_size, len(all_ids))
        collection.upsert(
            ids=all_ids[i:end],
            documents=all_documents[i:end],
            metadatas=all_metadatas[i:end],
        )
        print(f"  Записано {end}/{len(all_ids)} chunks...")

    print(f"Индексация завершена: {len(all_ids)} chunks в коллекции '{COLLECTION_NAME}'")
    return len(all_ids)
