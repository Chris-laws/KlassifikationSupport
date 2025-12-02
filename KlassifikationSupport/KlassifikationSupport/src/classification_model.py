"""
Training und Inferenz fuer das aktuelle IT-Support-Ticket-CSV.

Kernmodelle:
- Department: TF-IDF (Body+Tags) + Logistic Regression
- Priority:   TF-IDF (Body) + numerische Features (Word-Len, #Tags, Urgent-Flag) + Logistic Regression

Artefakte:
- models/department_tfidf_body_tags_logreg.joblib
- models/priority_tfidf_vectorizer.joblib
- models/priority_num_scaler.joblib
- models/priority_logreg.joblib
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import torch
from torch.nn.functional import softmax
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_DATA_PATH = "data/IT Support Ticket Data.csv"
MODEL_DIR = Path("models")
USE_TRANSFORMER = True  # optional DistilBERT-Feintuning

URGENT_WORDS = {
    "urgent",
    "immediately",
    "asap",
    "as soon as possible",
    "critical",
    "high priority",
    "important",
    "immediate",
    "emergency",
}


def parse_tags(x):
    if pd.isna(x):
        return []
    if isinstance(x, list):
        return x
    try:
        return ast.literal_eval(x)
    except (ValueError, SyntaxError):
        return [t.strip() for t in str(x).split(",") if t.strip()]


def has_urgent_flag(text: str) -> int:
    text_low = str(text).lower()
    for w in URGENT_WORDS:
        if w in text_low:
            return 1
    return 0


EN_STOPWORDS = set(
    """
a about above after again against all am an and any are as at be because been
before being below between both but by can come could did do does doing down
during each few for from further had has have having he her here hers herself
him himself his how i if in into is it its itself just ll me more most my
myself no nor not of off on once only or other our ours ourselves out over own
same she should so some such than that the their theirs them themselves then
there these they this those through to too under until up very was we were what
when where which while who whom why will with you your yours yourself yourselves
""".split()
)

EXTRA_STOPWORDS = {
    "im",
    "ive",
    "would",
    "could",
    "hi",
    "dear",
    "customer",
    "support",
    "team",
    "hello",
    "thanks",
    "thank",
    "regards",
}
ALL_STOPWORDS = EN_STOPWORDS.union(EXTRA_STOPWORDS)


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub("[({})?/$#|=]", " ", text)
    text = re.sub("\n", " ", text)
    text = re.sub("[.,:]", " ", text)
    text = re.sub("[-]", " ", text)
    text = re.sub("[\\']", " ", text)
    text = re.sub("<.*?>+", " ", text)
    text = re.sub("\\w*\\d\\w*", " ", text)
    text = re.sub("\\s+", " ", text)
    return text.strip()


def tokenize_and_remove_stopwords(text: str):
    text = clean_text(text)
    tokens = text.split()
    return [t for t in tokens if t not in ALL_STOPWORDS]


def extract_priority_features(body_text: str, tags=None):
    body_clean = clean_text(body_text)
    body_word_len = len(body_clean.split())

    if tags is None:
        tags_list = []
    else:
        if isinstance(tags, str):
            tags_list = [t.strip() for t in tags.split(",") if t.strip()]
        else:
            tags_list = list(tags)
    num_tags = len(tags_list)
    has_urgent = has_urgent_flag(body_text)

    num_feat = np.array([[body_word_len, num_tags, has_urgent]])
    return body_clean, num_feat, tags_list


def build_body_plus_tags_for_inference(body_text: str, tags_list):
    body_clean = clean_text(body_text)
    tags_text = " ".join([str(t) for t in tags_list])
    tags_clean = clean_text(tags_text)
    return (body_clean + " " + tags_clean).strip()


@dataclass
class TrainResult:
    dept_report: str
    dept_confusion: np.ndarray
    prio_report: str
    prio_confusion: np.ndarray


def train_models(data_path: str = DEFAULT_DATA_PATH) -> TrainResult:
    df = pd.read_csv(data_path)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    df = df.dropna(subset=["Body"])
    df["Department"] = df["Department"].astype(str).str.strip()
    df["Priority"] = df["Priority"].astype(str).str.strip().str.lower()
    df["Tags_list"] = df["Tags"].apply(parse_tags)
    df["Body_clean"] = df["Body"].apply(clean_text)
    df["tokens"] = df["Body_clean"].apply(tokenize_and_remove_stopwords)
    df["body_word_len"] = df["Body"].astype(str).str.split().str.len()
    df["num_tags"] = df["Tags_list"].apply(len)
    df["has_urgent_word"] = df["Body"].apply(has_urgent_flag)
    df["Body_plus_tags"] = df.apply(
        lambda row: (row["Body_clean"] + " " + clean_text(" ".join([str(t) for t in row["Tags_list"]]))).strip(),
        axis=1,
    )

    # Department model
    X_dept = df["Body_plus_tags"]
    y_dept = df["Department"]
    X_train_dept, X_test_dept, y_train_dept, y_test_dept = train_test_split(
        X_dept, y_dept, test_size=0.2, random_state=42, stratify=y_dept
    )
    tfidf_dept = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, min_df=3, max_df=0.9)
    logreg_dept = LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1)
    pipe_dept = Pipeline([("tfidf", tfidf_dept), ("clf", logreg_dept)])
    pipe_dept.fit(X_train_dept, y_train_dept)
    y_pred_dept = pipe_dept.predict(X_test_dept)
    dept_report = classification_report(y_test_dept, y_pred_dept)
    dept_cm = confusion_matrix(y_test_dept, y_pred_dept, labels=y_dept.unique())

    # Priority model
    X_prio_text = df["Body_clean"]
    X_prio_num = df[["body_word_len", "num_tags", "has_urgent_word"]]
    y_prio = df["Priority"]
    (
        X_train_text,
        X_test_text,
        X_train_num,
        X_test_num,
        y_train_prio,
        y_test_prio,
    ) = train_test_split(
        X_prio_text, X_prio_num, y_prio, test_size=0.2, random_state=42, stratify=y_prio
    )

    tfidf_prio = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, min_df=3, max_df=0.9)
    X_train_text_tfidf = tfidf_prio.fit_transform(X_train_text)
    X_test_text_tfidf = tfidf_prio.transform(X_test_text)
    scaler = StandardScaler(with_mean=False)
    X_train_num_scaled = scaler.fit_transform(X_train_num)
    X_test_num_scaled = scaler.transform(X_test_num)
    X_train_prio_final = hstack([X_train_text_tfidf, X_train_num_scaled])
    X_test_prio_final = hstack([X_test_text_tfidf, X_test_num_scaled])

    logreg_prio = LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1, multi_class="auto")
    logreg_prio.fit(X_train_prio_final, y_train_prio)
    y_pred_prio = logreg_prio.predict(X_test_prio_final)
    prio_report = classification_report(y_test_prio, y_pred_prio)
    prio_cm = confusion_matrix(y_test_prio, y_pred_prio, labels=sorted(y_prio.unique()))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe_dept, MODEL_DIR / "department_tfidf_body_tags_logreg.joblib")
    joblib.dump(tfidf_prio, MODEL_DIR / "priority_tfidf_vectorizer.joblib")
    joblib.dump(scaler, MODEL_DIR / "priority_num_scaler.joblib")
    joblib.dump(logreg_prio, MODEL_DIR / "priority_logreg.joblib")

    train_result = TrainResult(
        dept_report=dept_report,
        dept_confusion=dept_cm,
        prio_report=prio_report,
        prio_confusion=prio_cm,
    )

    if USE_TRANSFORMER:
        try:
            transformer_eval = _train_distilbert(df)
            print("\nDistilBERT eval results:", transformer_eval)
        except Exception as exc:  # pragma: no cover - optional path
            print("DistilBERT-Training fehlgeschlagen:", exc)

    return train_result


def _load_artifacts(model_dir: str | Path = MODEL_DIR):
    model_dir = Path(model_dir)

    def _try_load(base: Path):
        return (
            joblib.load(base / "department_tfidf_body_tags_logreg.joblib"),
            joblib.load(base / "priority_tfidf_vectorizer.joblib"),
            joblib.load(base / "priority_num_scaler.joblib"),
            joblib.load(base / "priority_logreg.joblib"),
        )

    try:
        pipe_dept, tfidf_prio, scaler, logreg_prio = _try_load(model_dir)
    except FileNotFoundError:
        fallback = Path("data")
        pipe_dept, tfidf_prio, scaler, logreg_prio = _try_load(fallback)

    # Optional: DistilBERT (falls aus Full-Script vorhanden)
    bert_model = None
    bert_tokenizer = None
    for base in [model_dir, Path("data")]:
        model_path = base / "distilbert_department_model"
        tok_path = base / "distilbert_department_tokenizer"
        if model_path.exists() and tok_path.exists():
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            bert_model = AutoModelForSequenceClassification.from_pretrained(model_path)
            bert_tokenizer = AutoTokenizer.from_pretrained(tok_path)
            break
    return pipe_dept, tfidf_prio, scaler, logreg_prio, bert_model, bert_tokenizer


def classify_with_artifacts(body_text: str, artifacts: Tuple, tags=None) -> Dict[str, object]:
    pipe_dept, tfidf_prio, scaler, logreg_prio, bert_model, bert_tokenizer = artifacts
    prio_body_clean, num_feat, tags_list = extract_priority_features(body_text, tags)
    body_plus_tags = build_body_plus_tags_for_inference(body_text, tags_list)

    if bert_model and bert_tokenizer:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        bert_model = bert_model.to(device)
        inputs = bert_tokenizer(body_plus_tags, return_tensors="pt", truncation=True, padding=True, max_length=256)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = bert_model(**inputs)
            probs = softmax(outputs.logits, dim=-1).cpu().numpy()[0]
        dept_labels = [bert_model.config.id2label[i] for i in range(len(probs))]
        dept_pred = dept_labels[int(np.argmax(probs))]
        dept_proba = probs
    else:
        dept_pred = pipe_dept.predict([body_plus_tags])[0]
        dept_proba = pipe_dept.predict_proba([body_plus_tags])[0]
        dept_labels = pipe_dept.classes_

    X_text_tfidf = tfidf_prio.transform([prio_body_clean])
    X_num_scaled = scaler.transform(num_feat)
    X_final = hstack([X_text_tfidf, X_num_scaled])
    prio_pred = logreg_prio.predict(X_final)[0]
    prio_proba = logreg_prio.predict_proba(X_final)[0]
    prio_labels = logreg_prio.classes_

    return {
        "department_pred": dept_pred,
        "department_proba": dict(zip(dept_labels, dept_proba)),
        "priority_pred": prio_pred,
        "priority_proba": dict(zip(prio_labels, prio_proba)),
    }


def predict_ticket(body_text: str, tags=None, model_dir: str | Path = MODEL_DIR) -> Dict[str, object]:
    artifacts = _load_artifacts(model_dir)
    return classify_with_artifacts(body_text, artifacts=artifacts, tags=tags)


def _train_distilbert(df: pd.DataFrame) -> Dict[str, float]:
    from torch.utils.data import Dataset
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

    labels_list = sorted(df["Department"].unique())
    label2id = {label: i for i, label in enumerate(labels_list)}
    id2label = {i: label for i, label in enumerate(labels_list)}

    df_dept = df[["Body_plus_tags", "Department"]].copy()
    df_dept["label_id"] = df_dept["Department"].map(label2id)

    train_texts, test_texts, train_labels, test_labels = train_test_split(
        df_dept["Body_plus_tags"].tolist(),
        df_dept["label_id"].tolist(),
        test_size=0.2,
        random_state=42,
        stratify=df_dept["label_id"],
    )

    MAX_TRAIN_SAMPLES = 160
    MAX_EVAL_SAMPLES = 64
    train_texts = list(train_texts)[:MAX_TRAIN_SAMPLES]
    train_labels = list(train_labels)[:MAX_TRAIN_SAMPLES]
    test_texts = list(test_texts)[:MAX_EVAL_SAMPLES]
    test_labels = list(test_labels)[:MAX_EVAL_SAMPLES]

    class TicketDataset(Dataset):
        def __init__(self, texts, labels, tokenizer, max_length=256):
            self.texts = texts
            self.labels = labels
            self.tokenizer = tokenizer
            self.max_length = max_length

        def __len__(self):
            return len(self.texts)

        def __getitem__(self, idx):
            enc = self.tokenizer(
                self.texts[idx],
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt",
            )
            item = {key: val.squeeze(0) for key, val in enc.items()}
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
            return item

    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_dataset = TicketDataset(train_texts, train_labels, tokenizer)
    test_dataset = TicketDataset(test_texts, test_labels, tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(labels_list), id2label=id2label, label2id=label2id
    )

    def compute_metrics(pred):
        logits, labels = pred
        preds = np.argmax(logits, axis=-1)
        acc = accuracy_score(labels, preds)
        f1_macro = f1_score(labels, preds, average="macro")
        f1_weighted = f1_score(labels, preds, average="weighted")
        return {"accuracy": acc, "f1_macro": f1_macro, "f1_weighted": f1_weighted}

    training_args = TrainingArguments(
        output_dir=str(MODEL_DIR / "dept_transformer"),
        evaluation_strategy="no",
        save_strategy="no",
        num_train_epochs=1,
        max_steps=20,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_steps=10,
        load_best_model_at_end=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    eval_results = trainer.evaluate()
    model.save_pretrained(MODEL_DIR / "distilbert_department_model")
    tokenizer.save_pretrained(MODEL_DIR / "distilbert_department_tokenizer")
    return eval_results


if __name__ == "__main__":
    results = train_models(DEFAULT_DATA_PATH)
    print("=== Department Report ===")
    print(results.dept_report)
    print("=== Priority Report ===")
    print(results.prio_report)
