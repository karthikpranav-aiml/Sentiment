# MoodMirror — Model Evaluation Report

- **Dataset:** GoEmotions (`google-research-datasets/go_emotions`, simplified)
- **Train samples:** 40814
- **Full Test samples:** 5109
- **Paired Benchmark samples (Test):** 600
- **Target Emotion Classes (7):** joy, sadness, anger, fear, surprise, love, neutral

## Head-to-Head Comparison (Paired Test Benchmark)

| Metric | Baseline (TF-IDF + Logistic Regression) | Transformer (`j-hartmann/emotion-english-distilroberta-base`) |
|---|---:|---:|
| Accuracy | 0.6100 | 0.4517 |
| Precision (Macro) | 0.5267 | 0.4502 |
| Recall (Macro) | 0.5714 | 0.4611 |
| F1 Score (Macro) | 0.5425 | 0.4029 |
| Precision (Weighted) | 0.6229 | 0.5240 |
| Recall (Weighted) | 0.6100 | 0.4517 |
| F1 Score (Weighted) | 0.6140 | 0.4296 |
| Inference Time (s) | 0.01s | 7.85s |

*(Baseline on full GoEmotions test split of 5109 rows: Accuracy = 0.5974, Macro F1 = 0.5726, Weighted F1 = 0.6017)*

## Per-Class F1 Comparison

| Emotion | Support | Baseline F1 | Transformer F1 |
|---|---:|---:|---:|
| joy | 64 | 0.7164 | 0.3562 |
| sadness | 38 | 0.4000 | 0.4474 |
| anger | 97 | 0.5178 | 0.5316 |
| fear | 5 | 0.2667 | 0.3529 |
| surprise | 63 | 0.5211 | 0.3836 |
| love | 120 | 0.7521 | 0.2044 |
| neutral | 213 | 0.6231 | 0.5442 |

## Confusion Matrix — Baseline (TF-IDF + Logistic Regression)

| True \ Pred | joy | sadness | anger | fear | surprise | love | neutral |
|---|---:|---:|---:|---:|---:|---:|---:|
| **joy** | 48 | 3 | 1 | 1 | 5 | 3 | 3 |
| **sadness** | 2 | 16 | 5 | 2 | 1 | 3 | 9 |
| **anger** | 2 | 8 | 51 | 0 | 8 | 5 | 23 |
| **fear** | 0 | 0 | 1 | 2 | 1 | 0 | 1 |
| **surprise** | 0 | 3 | 4 | 0 | 37 | 4 | 15 |
| **love** | 10 | 0 | 4 | 3 | 5 | 88 | 10 |
| **neutral** | 8 | 12 | 34 | 2 | 22 | 11 | 124 |

## Confusion Matrix — Transformer (DistilRoBERTa)

| True \ Pred | joy | sadness | anger | fear | surprise | love | neutral |
|---|---:|---:|---:|---:|---:|---:|---:|
| **joy** | 26 | 1 | 4 | 0 | 10 | 2 | 21 |
| **sadness** | 1 | 17 | 12 | 3 | 3 | 0 | 2 |
| **anger** | 2 | 2 | 63 | 1 | 6 | 1 | 22 |
| **fear** | 0 | 0 | 1 | 3 | 0 | 0 | 1 |
| **surprise** | 0 | 2 | 5 | 1 | 28 | 0 | 27 |
| **love** | 43 | 7 | 7 | 3 | 11 | 14 | 35 |
| **neutral** | 10 | 9 | 48 | 1 | 25 | 0 | 120 |
