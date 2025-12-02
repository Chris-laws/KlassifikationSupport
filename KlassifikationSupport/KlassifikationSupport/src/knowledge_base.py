"""
Einfache interne Wissensbasis mit Beispielartikeln.
"""

from typing import List, Optional

import pandas as pd


def load_knowledge_base() -> pd.DataFrame:
    """
    Erzeugt eine kleine Demo-Wissensbasis mit Artikeln.
    """
    data = [
        {
            "id": "kb1",
            "title": "VPN-Verbindung einrichten",
            "category": "Technical",
            "text": "Schritt 1: Öffnen Sie den VPN-Client. Schritt 2: Wählen Sie Firmenprofil. "
            "Schritt 3: Geben Sie Ihren MFA-Code ein. Schritt 4: Verbinden und Fehlercode 720 prüfen.",
        },
        {
            "id": "kb2",
            "title": "Passwort für E-Mail-Konto zurücksetzen",
            "category": "Account",
            "text": "Rufen Sie das Self-Service-Portal auf, klicken Sie auf Passwort vergessen, bestätigen Sie per MFA "
            "und setzen Sie ein neues Passwort. Outlook neu starten.",
        },
        {
            "id": "kb3",
            "title": "Dienst-Notebook bestellen",
            "category": "Hardware",
            "text": "Nutzen Sie das interne Bestellformular. Geben Sie gewünschte Spezifikationen an. "
            "Lieferzeit beträgt ca. 5 Werktage.",
        },
        {
            "id": "kb4",
            "title": "Defekte Hardware reklamieren",
            "category": "Hardware",
            "text": "Melden Sie Seriennummer und Fehlerbild. Senden Sie das Gerät an die IT-Werkstatt oder vereinbaren Sie "
            "einen Vor-Ort-Termin. Austausch erfolgt nach Prüfung.",
        },
        {
            "id": "kb5",
            "title": "Fehlerhafte Rechnung prüfen",
            "category": "Billing",
            "text": "Vergleichen Sie Rechnungspositionen mit dem Vertrag. Öffnen Sie ein Billing-Ticket und fügen Sie "
            "Screenshots bei. Die Buchhaltung storniert doppelte Posten.",
        },
    ]
    return pd.DataFrame(data)


def get_articles_by_category(kb_df: pd.DataFrame, category: Optional[str] = None) -> pd.DataFrame:
    """
    Filtert die Wissensbasis nach Kategorie.
    """
    if category is None:
        return kb_df
    return kb_df[kb_df["category"].str.lower() == category.lower()].reset_index(drop=True)


if __name__ == "__main__":
    kb = load_knowledge_base()
    print(kb.head())
