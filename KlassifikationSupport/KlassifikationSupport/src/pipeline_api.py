"""
E2E-Pipeline: Klassifikation (Department + Priority) + RAG + LLM-Stubs.

Nutzt die in src.classification_model trainierten Modelle (Full-Script-Logik).
"""

from __future__ import annotations

from typing import Dict, List, Optional

from fastapi import FastAPI
from pydantic import BaseModel

from src.classification_model import _load_artifacts, classify_with_artifacts
from src.knowledge_base import load_knowledge_base
from src.llm_stub import generate_answer
from src.rag_index import (
    build_knowledge_index,
    load_persisted_index,
    persist_index,
    search_knowledge,
)

# FastAPI-Setup
app = FastAPI(title="Ticket-Klassifikation + RAG Demo", version="0.1.0")


class TicketRequest(BaseModel):
    text: str
    category_hint: Optional[str] = None


class PipelineState:
    """
    Haelt geladene Modelle und RAG-Ressourcen im Speicher.
    """

    def __init__(
        self,
        model_dir: str = "models",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.model_dir = model_dir
        self.embedding_model = embedding_model
        self.category_model = None
        self.prio_tfidf = None
        self.prio_scaler = None
        self.prio_logreg = None
        self.dept_bert = None
        self.dept_tokenizer = None
        self.kb_df = None
        self.kb_index = None
        self.kb_meta = None
        self.encoder = None

    def load_models(self) -> None:
        dept_model, prio_vec, prio_scaler, prio_model, bert_model, bert_tok = _load_artifacts(self.model_dir)
        self.category_model = dept_model
        self.prio_tfidf = prio_vec
        self.prio_scaler = prio_scaler
        self.prio_logreg = prio_model
        self.dept_bert = bert_model
        self.dept_tokenizer = bert_tok

    def load_knowledge(self) -> None:
        self.kb_df = load_knowledge_base()
        persisted = load_persisted_index(self.model_dir)
        if persisted:
            self.kb_index, self.kb_meta, self.encoder = persisted
        else:
            self.kb_index, self.kb_meta, self.encoder = build_knowledge_index(
                self.kb_df, model_name=self.embedding_model
            )
            persist_index(
                self.kb_index, self.kb_meta, model_name=self.embedding_model, model_dir=self.model_dir
            )

    def predict(self, text: str) -> Dict[str, str]:
        result = classify_with_artifacts(
            body_text=text,
            tags=None,
            artifacts=(
                self.category_model,
                self.prio_tfidf,
                self.prio_scaler,
                self.prio_logreg,
                self.dept_bert,
                self.dept_tokenizer,
            ),
        )
        return {"category": result["department_pred"], "priority": result["priority_pred"]}


STATE = PipelineState(model_dir="models")


@app.on_event("startup")
def _startup() -> None:
    STATE.load_models()
    STATE.load_knowledge()


@app.post("/ticket")
async def handle_ticket(req: TicketRequest):
    """
    Nimmt ein Ticket entgegen, klassifiziert, sucht RAG-Dokumente und erzeugt Antwort.
    """
    predicted = STATE.predict(req.text)
    category = req.category_hint or predicted["category"]
    kb_hits = search_knowledge(
        query=req.text,
        index=STATE.kb_index,
        metadata=STATE.kb_meta,
        encoder=STATE.encoder,
        category=category,
        top_k=5,
    )
    answer = generate_answer(req.text, category, predicted["priority"], kb_hits)
    simplified_hits: List[Dict[str, str]] = [
        {"title": hit["title"], "category": hit["category"], "score": round(hit["score"], 3)}
        for hit in kb_hits
    ]
    return {
        "predicted_category": category,
        "predicted_priority": predicted["priority"],
        "answer": answer,
        "retrieved_articles": simplified_hits,
    }


def run_cli():
    """
    Einfache CLI, falls FastAPI nicht gestartet werden soll.
    """
    STATE.load_models()
    STATE.load_knowledge()
    print("Gib einen Tickettext ein (oder 'quit'):")
    while True:
        user_input = input("> ").strip()
        if not user_input or user_input.lower() in {"quit", "exit"}:
            break
        result = STATE.predict(user_input)
        kb_hits = search_knowledge(
            query=user_input,
            index=STATE.kb_index,
            metadata=STATE.kb_meta,
            encoder=STATE.encoder,
            category=result["category"],
            top_k=3,
        )
        answer = generate_answer(user_input, result["category"], result["priority"], kb_hits)
        print(answer)
        print("-" * 60)


if __name__ == "__main__":
    # 1) Modelle trainieren: python -m src.classification_model
    # 2) RAG-Index aufbauen/testen: python -m src.rag_index
    # 3) API: uvicorn src.pipeline_api:app --reload
    #    oder CLI: python -m src.pipeline_api
    run_cli()
