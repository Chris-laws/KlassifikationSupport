"""
Lädt den IT-Support-Ticket-Datensatz aus CSV und gibt einen normalisierten DataFrame zurück.
Erwartete Spalten im aktuellen CSV: Body, Department, Priority, Tags.
"""

from pathlib import Path
import ast
from typing import Optional, Sequence

import pandas as pd


def _find_column(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    """Hilfsfunktion, um Spalten robust nach alternativen Namen zu erkennen."""
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        col = lower_map.get(cand.lower())
        if col:
            return col
    return None


def load_ticket_data(
    path: str,
    sample_size: Optional[int] = None,
    text_column: Optional[str] = None,
    category_column: Optional[str] = None,
    priority_column: Optional[str] = None,
    subject_column: Optional[str] = None,
    combine_subject: bool = True,
) -> pd.DataFrame:
    """
    Lädt den Ticket-Datensatz als DataFrame und wendet einfache Bereinigung an.

    Args:
        path: Pfad zur CSV-Datei.
        sample_size: Optional Anzahl Zeilen für schnelles Debugging.
        text_column: Spaltenname für Ticket-Beschreibung; None = automatische Erkennung.
        category_column: Spaltenname für Kategorie/Label; None = automatische Erkennung.
        priority_column: Spaltenname für Priorität; None = automatische Erkennung oder Fallback.
        subject_column: Optionaler Betreff; wenn gesetzt und combine_subject=True wird er angehängt.
        combine_subject: Bei True wird Betreff an die Beschreibung gehängt.

    Returns:
        pd.DataFrame mit Spalten text, category, priority.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Datendatei nicht gefunden unter {csv_path.resolve()}. Bitte das aktuelle CSV ablegen."
        )

    df = pd.read_csv(csv_path)
    drop_cols = [c for c in df.columns if c.lower().startswith("unnamed")]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    if sample_size:
        df = df.sample(n=min(sample_size, len(df)), random_state=42)

    text_col = text_column or _find_column(df, ["body", "text", "description"])
    category_col = category_column or _find_column(df, ["department", "category", "label"])
    priority_col = priority_column or _find_column(df, ["priority"])
    subject_col = subject_column or _find_column(df, ["subject", "ticket subject"])
    tags_col = _find_column(df, ["tags"])

    if not text_col or not category_col:
        raise ValueError("Konnte Spalten für Text oder Kategorie nicht erkennen. Bitte explizit angeben.")

    text_series = df[text_col].fillna("")
    if subject_col and combine_subject:
        text_series = text_series + " " + df[subject_col].fillna("")

    def _parse_tags(value: object) -> str:
        """Wandelt Tag-Listen (als String) in eine Leerzeichen-getrennte Zeichenkette um."""
        if pd.isna(value):
            return ""
        if isinstance(value, list):
            return " ".join([str(v) for v in value])
        text_val = str(value)
        try:
            parsed = ast.literal_eval(text_val)
            if isinstance(parsed, list):
                return " ".join([str(v) for v in parsed])
        except Exception:
            pass
        return text_val.replace(",", " ")

    if tags_col:
        tags_str = df[tags_col].apply(_parse_tags)
        text_series = text_series + " " + tags_str

    df_norm = pd.DataFrame(
        {
            "text": text_series,
            "category": df[category_col],
        }
    )
    if priority_col:
        df_norm["priority"] = df[priority_col].fillna("Unknown")
    else:
        df_norm["priority"] = "Unknown"

    df_norm = df_norm.dropna(subset=["text", "category"])
    df_norm = df_norm.reset_index(drop=True)
    return df_norm


if __name__ == "__main__":
    # Kleiner Selbsttest mit dem aktuellen IT-Support-CSV.
    data = load_ticket_data(
        "data/IT Support Ticket Data.csv",
        sample_size=5,
        text_column="Body",
        category_column="Department",
        priority_column="Priority",
        subject_column=None,
        combine_subject=False,
    )
    print(data.head())
