"""Train TF-IDF + Logistic Regression baseline on GoEmotions and compare against DistilRoBERTa."""

import json
from pathlib import Path
import time
import joblib
import numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline

from backend.app.services.sentiment_service import SentimentService, TARGET_EMOTIONS


ROOT_DIR = Path(__file__).resolve().parents[1]
ML_DIR = ROOT_DIR / "ml"
SAVED_MODELS_DIR = ML_DIR / "saved_models"
SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)

# GoEmotions simplified 28 labels -> 7 MoodMirror emotion classes
GOEMOTIONS_TO_7: dict[str, str] = {
    "joy": "joy",
    "amusement": "joy",
    "excitement": "joy",
    "optimism": "joy",
    "pride": "joy",
    "relief": "joy",
    "sadness": "sadness",
    "disappointment": "sadness",
    "embarrassment": "sadness",
    "grief": "sadness",
    "remorse": "sadness",
    "anger": "anger",
    "annoyance": "anger",
    "disapproval": "anger",
    "disgust": "anger",
    "fear": "fear",
    "nervousness": "fear",
    "surprise": "surprise",
    "realization": "surprise",
    "confusion": "surprise",
    "curiosity": "surprise",
    "love": "love",
    "admiration": "love",
    "caring": "love",
    "gratitude": "love",
    "desire": "love",
    "neutral": "neutral",
}


def map_goemotions_dataset(split, label_names: list[str]) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []
    for row in split:
        raw_labels = row["labels"]
        if not raw_labels:
            continue
        first_name = label_names[raw_labels[0]]
        mapped = GOEMOTIONS_TO_7.get(first_name)
        if mapped:
            texts.append(row["text"])
            labels.append(mapped)
    return texts, labels


def compute_metrics(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(float(p_macro), 4),
        "recall_macro": round(float(r_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "precision_weighted": round(float(p_weighted), 4),
        "recall_weighted": round(float(r_weighted), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "confusion_matrix": cm,
        "per_class": {
            lbl: {
                "precision": round(float(report[lbl]["precision"]), 4),
                "recall": round(float(report[lbl]["recall"]), 4),
                "f1": round(float(report[lbl]["f1-score"]), 4),
                "support": int(report[lbl]["support"]),
            }
            for lbl in labels
        },
    }


def format_markdown_report(metrics: dict) -> str:
    labels = metrics["labels"]
    base = metrics["baseline_eval_sample"]
    trans = metrics["transformer_eval_sample"]
    full = metrics["baseline_full_test"]

    lines = [
        "# MoodMirror — Model Evaluation Report",
        "",
        f"- **Dataset:** GoEmotions (`google-research-datasets/go_emotions`, simplified)",
        f"- **Train samples:** {metrics['dataset_sizes']['train']}",
        f"- **Full Test samples:** {metrics['dataset_sizes']['test_full']}",
        f"- **Paired Benchmark samples (Test):** {metrics['dataset_sizes']['eval_sample']}",
        f"- **Target Emotion Classes (7):** {', '.join(labels)}",
        "",
        "## Head-to-Head Comparison (Paired Test Benchmark)",
        "",
        "| Metric | Baseline (TF-IDF + Logistic Regression) | Transformer (`j-hartmann/emotion-english-distilroberta-base`) |",
        "|---|---:|---:|",
        f"| Accuracy | {base['accuracy']:.4f} | {trans['accuracy']:.4f} |",
        f"| Precision (Macro) | {base['precision_macro']:.4f} | {trans['precision_macro']:.4f} |",
        f"| Recall (Macro) | {base['recall_macro']:.4f} | {trans['recall_macro']:.4f} |",
        f"| F1 Score (Macro) | {base['f1_macro']:.4f} | {trans['f1_macro']:.4f} |",
        f"| Precision (Weighted) | {base['precision_weighted']:.4f} | {trans['precision_weighted']:.4f} |",
        f"| Recall (Weighted) | {base['recall_weighted']:.4f} | {trans['recall_weighted']:.4f} |",
        f"| F1 Score (Weighted) | {base['f1_weighted']:.4f} | {trans['f1_weighted']:.4f} |",
        f"| Inference Time (s) | {metrics['timings_sec']['baseline_eval']:.2f}s | {metrics['timings_sec']['transformer_eval']:.2f}s |",
        "",
        f"*(Baseline on full GoEmotions test split of {metrics['dataset_sizes']['test_full']} rows: Accuracy = {full['accuracy']:.4f}, Macro F1 = {full['f1_macro']:.4f}, Weighted F1 = {full['f1_weighted']:.4f})*",
        "",
        "## Per-Class F1 Comparison",
        "",
        "| Emotion | Support | Baseline F1 | Transformer F1 |",
        "|---|---:|---:|---:|",
    ]
    for lbl in labels:
        b_f1 = base["per_class"][lbl]["f1"]
        t_f1 = trans["per_class"][lbl]["f1"]
        sup = base["per_class"][lbl]["support"]
        lines.append(f"| {lbl} | {sup} | {b_f1:.4f} | {t_f1:.4f} |")

    def _cm_table(title: str, cm: list[list[int]]) -> list[str]:
        out = ["", f"## {title}", "", "| True \\ Pred | " + " | ".join(labels) + " |", "|---|" + "|".join(["---:"] * len(labels)) + "|"]
        for lbl, row in zip(labels, cm):
            out.append(f"| **{lbl}** | " + " | ".join(str(v) for v in row) + " |")
        return out

    lines.extend(_cm_table("Confusion Matrix — Baseline (TF-IDF + Logistic Regression)", base["confusion_matrix"]))
    lines.extend(_cm_table("Confusion Matrix — Transformer (DistilRoBERTa)", trans["confusion_matrix"]))
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    print("Loading GoEmotions (simplified) from Hugging Face...")
    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    label_names = ds["train"].features["labels"].feature.names

    train_texts, train_labels = map_goemotions_dataset(ds["train"], label_names)
    test_texts, test_labels = map_goemotions_dataset(ds["test"], label_names)
    print(f"Mapped train={len(train_texts)}, test={len(test_texts)}")

    print("Training TF-IDF + Logistic Regression baseline...")
    t0 = time.perf_counter()
    baseline_pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=25000,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    C=2.0,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    baseline_pipeline.fit(train_texts, train_labels)
    train_time = time.perf_counter() - t0

    model_path = SAVED_MODELS_DIR / "baseline_tfidf_lr.joblib"
    joblib.dump(baseline_pipeline, model_path)
    print(f"Saved baseline model to {model_path} ({train_time:.2f}s)")

    labels_list = list(TARGET_EMOTIONS)
    full_preds = baseline_pipeline.predict(test_texts).tolist()
    baseline_full_metrics = compute_metrics(test_labels, full_preds, labels_list)

    # Paired benchmark on 600 deterministic test samples for fast CPU transformer eval
    rng = np.random.default_rng(42)
    sample_size = min(600, len(test_texts))
    indices = rng.choice(len(test_texts), size=sample_size, replace=False)
    eval_texts = [test_texts[i] for i in indices]
    eval_labels = [test_labels[i] for i in indices]

    t1 = time.perf_counter()
    base_eval_preds = baseline_pipeline.predict(eval_texts).tolist()
    base_eval_time = time.perf_counter() - t1
    baseline_eval_metrics = compute_metrics(eval_labels, base_eval_preds, labels_list)

    print("Evaluating pretrained transformer (j-hartmann/emotion-english-distilroberta-base)...")
    svc = SentimentService(load_transformer=True)
    if svc._hf_pipeline is None:
        raise RuntimeError("Failed to load Hugging Face transformer model for evaluation.")

    t2 = time.perf_counter()
    trans_eval_preds = [svc.analyze(txt, backend="transformer").emotion for txt in eval_texts]
    trans_eval_time = time.perf_counter() - t2
    transformer_eval_metrics = compute_metrics(eval_labels, trans_eval_preds, labels_list)

    metrics_payload = {
        "labels": labels_list,
        "dataset_sizes": {
            "train": len(train_texts),
            "test_full": len(test_texts),
            "eval_sample": sample_size,
        },
        "timings_sec": {
            "baseline_train": round(train_time, 2),
            "baseline_eval": round(base_eval_time, 2),
            "transformer_eval": round(trans_eval_time, 2),
        },
        "baseline_full_test": baseline_full_metrics,
        "baseline_eval_sample": baseline_eval_metrics,
        "transformer_eval_sample": transformer_eval_metrics,
    }

    metrics_json_path = ML_DIR / "evaluation_metrics.json"
    metrics_json_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    report_md_path = ML_DIR / "evaluation_report.md"
    report_md_path.write_text(format_markdown_report(metrics_payload), encoding="utf-8")

    print(f"Evaluation complete! Report saved to {report_md_path}")
    print(
        f"Baseline (sample): Acc={baseline_eval_metrics['accuracy']:.4f}, F1_macro={baseline_eval_metrics['f1_macro']:.4f}"
    )
    print(
        f"Transformer (sample): Acc={transformer_eval_metrics['accuracy']:.4f}, F1_macro={transformer_eval_metrics['f1_macro']:.4f}"
    )


if __name__ == "__main__":
    main()
