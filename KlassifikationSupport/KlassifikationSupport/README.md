# KlassifikationSupport

End-to-End Demo für Ticket-Klassifikation + RAG-Antwortvorschläge.

## Schnellstart
- Abhängigkeiten installieren: `pip install -r requirements.txt`
- Klassifikationsmodell trainieren: `python -m src.classification_model`
- RAG-Index optional persistieren: `python -m src.rag_index`
- API starten: `uvicorn src.pipeline_api:app --reload`
- CLI statt API: `python -m src.pipeline_api`

Datensatz: Standardmäßig wird `data/IT Support Ticket Data.csv` verwendet (Spalten `Body`, `Department`, `Priority`, `Tags`). Modelle und RAG-Index werden in `models/` gespeichert.

Abweichende Spaltennamen? In `src/classification_model.py` lassen sich in `TicketClassifierConfig` die Felder `text_column`, `category_column`, `priority_column`, `subject_column` setzen.
