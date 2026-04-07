"""Поиск похожих задач в ChromaDB."""

from dataclasses import dataclass

import chromadb

from config import settings
from ingest.embedder import COLLECTION_NAME, get_chroma_client, get_embedding_function


@dataclass
class SearchResult:
    task_id: str
    title: str
    document: str
    distance: float
    section: str
    labels: str
    source_file: str
    is_well_structured: bool


def search(
    query: str,
    top_k: int | None = None,
    source_filter: str | None = None,
    only_well_structured: bool = True,
) -> list[SearchResult]:
    """
    Ищет top-K похожих задач по запросу.

    Args:
        query: Пользовательский запрос.
        top_k: Количество результатов (по умолчанию из конфига).
        source_filter: Фильтр по source_file (подстрока).
        only_well_structured: Искать только среди хорошо структурированных.
    """
    if top_k is None:
        top_k = settings.top_k

    client = get_chroma_client()
    ef = get_embedding_function()

    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
    )

    # Формируем фильтры
    where_conditions = []
    where_conditions.append({"section": "full"})  # Broad match по full chunks

    if only_well_structured:
        where_conditions.append({"is_well_structured": True})

    if source_filter:
        where_conditions.append({"source_file": {"$contains": source_filter}})

    if len(where_conditions) == 1:
        where = where_conditions[0]
    else:
        where = {"$and": where_conditions}

    results = collection.query(
        query_texts=[query],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    search_results = []
    if results["ids"] and results["ids"][0]:
        for i, doc_id in enumerate(results["ids"][0]):
            meta = results["metadatas"][0][i]
            search_results.append(SearchResult(
                task_id=meta.get("task_id", ""),
                title=meta.get("title", ""),
                document=results["documents"][0][i],
                distance=results["distances"][0][i],
                section=meta.get("section", ""),
                labels=meta.get("labels", ""),
                source_file=meta.get("source_file", ""),
                is_well_structured=meta.get("is_well_structured", False),
            ))

    return search_results
