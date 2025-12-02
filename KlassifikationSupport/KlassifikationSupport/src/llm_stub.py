"""
LLM-Platzhalter: erzeugt eine strukturierte Antwort aus gefundenen Chunks.
"""

from typing import List, Dict


def generate_answer(
    ticket_text: str,
    predicted_category: str,
    predicted_priority: str,
    retrieved_chunks: List[Dict],
) -> str:
    """
    Simuliert eine LLM-Antwort, indem gefundene Textabschnitte zusammengefasst werden.
    """
    lines = [
        "Hallo,",
        f"wir haben Ihr Anliegen in der Kategorie '{predicted_category}' mit Priorität '{predicted_priority}' eingeordnet.",
        f"Ihre Beschreibung: {ticket_text}",
        "",
        "Vorschlag zur Bearbeitung:",
    ]

    if not retrieved_chunks:
        lines.append("- Keine passenden Artikel gefunden. Bitte manuell prüfen.")
    else:
        for idx, chunk in enumerate(retrieved_chunks, 1):
            lines.append(f"- Schritt {idx}: ({chunk['title']}) {chunk['text_chunk']}")

    if predicted_priority.lower() in {"high", "critical"}:
        lines.append("Hinweis: Ihr Anliegen wurde als kritisch eingestuft. Wir priorisieren dieses Ticket.")
    else:
        lines.append("Hinweis: Wir bearbeiten Ihr Anliegen zeitnah.")

    lines.append("Viele Grüße\nIhr Support-Team")
    return "\n".join(lines)


if __name__ == "__main__":
    demo = generate_answer(
        "VPN Fehler 720",
        "Technical",
        "High",
        [{"title": "VPN-Verbindung einrichten", "text_chunk": "Prüfen Sie den Client und MFA-Code."}],
    )
    print(demo)
