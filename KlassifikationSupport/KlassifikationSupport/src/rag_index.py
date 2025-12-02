"""
Erzeugt einen FAISS-Index über Wissensbasis-Chunks und bietet eine einfache Suche.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import faiss
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer

from src.knowledge_base import load_knowledge_base


def chunk_text(text: str, max_words: int = 120) -> List[str]:
    """
    Teilt einen Text in kleinere Wort-Chunks, um den Vektor-Index zu verbessern.
    """
    words = text.split()
    chunks = []
    for i in range(0, len(words), max_words):
        part = " ".join(words[i : i + max_words])
        if part:
            chunks.append(part)
    return chunks


def build_knowledge_index(
    kb_df: pd.DataFrame, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
) -> Tuple[faiss.IndexFlatIP, List[dict], SentenceTransformer]:
    """
    Baut aus der Wissensbasis einen FAISS-Index und gibt Metadaten zurück.
    """
    encoder = SentenceTransformer(model_name)
    metadata: List[dict] = []
    texts: List[str] = []

    for _, row in kb_df.iterrows():
        chunks = chunk_text(row["text"])
        for idx, chunk in enumerate(chunks):
            metadata.append(
                {
                    "chunk_id": f"{row['id']}_c{idx}",
                    "article_id": row["id"],
                    "category": row["category"],
                    "title": row["title"],
                    "text_chunk": chunk,
                }
            )
            texts.append(chunk)

    embeddings = encoder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index, metadata, encoder


def persist_index(
    index: faiss.IndexFlatIP,
    metadata: List[dict],
    model_name: str,
    model_dir: str = "models",
) -> None:
    """
    Speichert FAISS-Index und Metadaten für späteren Start.
    """
    model_path = Path(model_dir)
    model_path.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(model_path / "kb_index.faiss"))
    joblib.dump({"metadata": metadata, "model_name": model_name}, model_path / "kb_metadata.joblib")


def load_persisted_index(model_dir: str = "models") -> Optional[Tuple[faiss.IndexFlatIP, List[dict], SentenceTransformer]]:
    """
    Lädt gespeicherten RAG-Index, falls vorhanden.
    """
    model_path = Path(model_dir)
    idx_file = model_path / "kb_index.faiss"
    meta_file = model_path / "kb_metadata.joblib"
    if not idx_file.exists() or not meta_file.exists():
        return None

    meta_payload = joblib.load(meta_file)
    metadata = meta_payload["metadata"]
    model_name = meta_payload["model_name"]
    index = faiss.read_index(str(idx_file))
    encoder = SentenceTransformer(model_name)
    return index, metadata, encoder


def search_knowledge(
    query: str,
    index: faiss.IndexFlatIP,
    metadata: List[dict],
    encoder: SentenceTransformer,
    category: Optional[str] = None,
    top_k: int = 5,
) -> List[dict]:
    """
    Sucht nach den besten Wissens-Chunks. Optional wird nach Kategorie gefiltert.
    """
    query_vec = encoder.encode([query], normalize_embeddings=True)
    scores, idxs = index.search(np.array(query_vec, dtype="float32"), top_k * 5)
    results: List[dict] = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx == -1:
            continue
        meta = metadata[idx]
        if category and meta["category"].lower() != category.lower():
            continue
        enriched = meta.copy()
        enriched["score"] = float(score)
        results.append(enriched)
        if len(results) >= top_k:
            break
    return results


if __name__ == "__main__":
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    kb = load_knowledge_base()
    idx, meta, enc = build_knowledge_index(kb, model_name=model_name)
    persist_index(idx, meta, model_name)
    hits = search_knowledge("VPN geht nicht", idx, meta, enc, category="Technical", top_k=3)
    for h in hits:
        print(h)
    # Hinweis: Aufruf als Modul empfohlen:
    # python -m src.rag_index
