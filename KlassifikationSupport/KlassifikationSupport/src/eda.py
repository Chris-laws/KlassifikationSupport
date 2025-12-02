"""
Explorative Datenanalyse fuer den aktuellen IT-Support-Ticket-Datensatz.

Schreibt Reports/Plots nach reports/:
- missing_values.csv
- distribution_summary.json
- boxplot_text_length_by_department.png
- boxplot_text_length_by_priority.png
- corr_matrix.png / corr_matrix.csv
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402


REPORT_DIR = Path("reports")


def load_raw(path: str) -> pd.DataFrame:
    """Lädt den Roh-Datensatz ohne Normalisierung (direktes CSV)."""
    return pd.read_csv(path)


def fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Füllt fehlende Werte mit einfachen Defaults."""
    df_filled = df.copy()
    for col in df_filled.columns:
        if pd.api.types.is_numeric_dtype(df_filled[col]):
            median = df_filled[col].median()
            df_filled[col] = df_filled[col].fillna(median)
        else:
            df_filled[col] = df_filled[col].fillna("Unknown")
    return df_filled


def add_text_lengths(df: pd.DataFrame, text_col: str, subject_col: str | None = None) -> pd.DataFrame:
    """Ergänzt einfache Textlängen-Features."""
    df = df.copy()
    df["text_len_chars"] = df[text_col].astype(str).str.len()
    df["text_len_words"] = df[text_col].astype(str).str.split().str.len()
    if subject_col and subject_col in df.columns:
        df["subject_len_chars"] = df[subject_col].astype(str).str.len()
        df["subject_len_words"] = df[subject_col].astype(str).str.split().str.len()
    return df


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Erzeugt eine Korrelationsmatrix für numerische Spalten."""
    numeric_df = df.select_dtypes(include=[np.number])
    return numeric_df.corr().fillna(0.0)


def plot_boxplot(df: pd.DataFrame, x: str, y: str, title: str, outfile: Path) -> None:
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x=x, y=y)
    plt.title(title)
    plt.xticks(rotation=20)
    plt.tight_layout()
    outfile.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outfile)
    plt.close()


def plot_corr_heatmap(corr: pd.DataFrame, outfile: Path) -> None:
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=False, cmap="coolwarm", fmt=".2f", square=True)
    plt.title("Korrelationsmatrix (numerische Features)")
    plt.tight_layout()
    outfile.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outfile)
    plt.close()


def run_eda(
    data_path: str = "data/IT Support Ticket Data.csv",
    text_column: str = "Body",
    category_column: str = "Department",
    priority_column: str = "Priority",
    subject_column: str | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fuehrt EDA durch und schreibt Reports/Plots.
    Returns:
        (df_filled, corr_matrix)
    """
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_raw(data_path)
    filled = fill_missing(raw)
    filled = add_text_lengths(filled, text_col=text_column, subject_col=subject_column)

    # Missing-Report
    missing = raw.isna().sum().sort_values(ascending=False)
    missing.to_csv(REPORT_DIR / "missing_values.csv", header=["missing_count"])

    # Verteilungen
    distribution_summary = {
        "n_rows": len(filled),
        "category_counts": filled[category_column].value_counts().to_dict()
        if category_column in filled
        else {},
        "priority_counts": filled[priority_column].value_counts().to_dict()
        if priority_column in filled
        else {},
        "text_len_chars": {
            "mean": float(filled["text_len_chars"].mean()),
            "median": float(filled["text_len_chars"].median()),
        },
        "text_len_words": {
            "mean": float(filled["text_len_words"].mean()),
            "median": float(filled["text_len_words"].median()),
        },
    }
    with (REPORT_DIR / "distribution_summary.json").open("w", encoding="utf-8") as f:
        json.dump(distribution_summary, f, indent=2, ensure_ascii=False)

    # Boxplots: Textlaenge nach Department/Priority
    if category_column in filled:
        plot_boxplot(
            df=filled,
            x=category_column,
            y="text_len_words",
            title="Textlaenge (Woerter) nach Department",
            outfile=REPORT_DIR / "boxplot_text_length_by_department.png",
        )
    if priority_column in filled:
        plot_boxplot(
            df=filled,
            x=priority_column,
            y="text_len_words",
            title="Textlaenge (Woerter) nach Priority",
            outfile=REPORT_DIR / "boxplot_text_length_by_priority.png",
        )

    # Korrelationen
    corr = correlation_matrix(filled)
    plot_corr_heatmap(corr, REPORT_DIR / "corr_matrix.png")
    corr.to_csv(REPORT_DIR / "corr_matrix.csv")

    return filled, corr


if __name__ == "__main__":
    # Aufruf: python -m src.eda
    run_eda()
    print("EDA abgeschlossen. Berichte liegen im Ordner reports/.")
