"""Real-time sentiment, emotion, and sarcasm detection service."""

from pathlib import Path
import re
from typing import Optional
import joblib

from backend.app.models.schemas import EmotionLabel, PolarityLabel, SentimentAnalysis


TARGET_EMOTIONS: tuple[EmotionLabel, ...] = (
    "joy",
    "sadness",
    "anger",
    "fear",
    "surprise",
    "love",
    "neutral",
)

LOVE_CUES = re.compile(
    r"\b(love|loved|loving|adore|cherish|affection|grateful|thankful|appreciate|"
    r"blessed|sweetheart|care about you|miss you|warmth|fond of)\b",
    re.IGNORECASE,
)

SARCASM_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(^|\s)/s(\s|$)", re.IGNORECASE), "Explicit '/s' sarcasm tag"),
    (
        re.compile(
            r"\b(oh great|just great|yeah right|sure thing|just what i needed|"
            r"love that for me|totally fine|wonderful,\s*another|how lovely|"
            r"what a surprise|thanks a lot)\b",
            re.IGNORECASE,
        ),
        "Sarcastic phrase pattern",
    ),
    (
        re.compile(r'["\'](great|amazing|wonderful|perfect|awesome|fantastic)["\']', re.IGNORECASE),
        "Quoted positive adjective",
    ),
]

NEGATIVE_CONTEXT_CUES = re.compile(
    r"\b(broken|crash|crashed|failed|ruined|late|stuck|annoying|worst|terrible|"
    r"again|wait|waiting|traffic|error|bug|ugh|sigh|monday)\b",
    re.IGNORECASE,
)


def detect_sarcasm(text: str) -> tuple[bool, Optional[str]]:
    """Detect likely sarcasm using explicit markers and positive/negative contrast."""
    for pattern, reason in SARCASM_PATTERNS:
        if pattern.search(text):
            return True, reason

    positive_words = re.findall(
        r"\b(great|amazing|awesome|fantastic|wonderful|perfect|brilliant|yay)\b",
        text,
        re.IGNORECASE,
    )
    if positive_words and NEGATIVE_CONTEXT_CUES.search(text):
        return True, "Positive wording paired with negative context"

    return False, None


class SentimentService:
    """Runs emotion & polarity inference via DistilRoBERTa or TF-IDF+LR baseline."""

    def __init__(
        self,
        hf_model_name: str = "j-hartmann/emotion-english-distilroberta-base",
        baseline_model_path: Optional[str] = None,
        load_transformer: bool = True,
    ) -> None:
        self.hf_model_name = hf_model_name
        self.baseline_model_path = baseline_model_path
        self._hf_pipeline = None
        self._baseline_pipeline = None

        if load_transformer:
            self._init_transformer()
        if baseline_model_path:
            self._init_baseline(baseline_model_path)

    def _init_transformer(self) -> None:
        try:
            from transformers import pipeline

            self._hf_pipeline = pipeline(
                "text-classification",
                model=self.hf_model_name,
                top_k=None,
                truncation=True,
                max_length=512,
            )
        except Exception as exc:
            # Allow graceful fallback to baseline/lexicon if offline or model unavailable
            print(f"[SentimentService] Warning: could not load HF model '{self.hf_model_name}': {exc}")
            self._hf_pipeline = None

    def _init_baseline(self, path: str) -> None:
        p = Path(path)
        if p.exists():
            try:
                self._baseline_pipeline = joblib.load(p)
            except Exception as exc:
                print(f"[SentimentService] Warning: could not load baseline model '{path}': {exc}")
                self._baseline_pipeline = None

    def reload_baseline(self) -> bool:
        if self.baseline_model_path:
            self._init_baseline(self.baseline_model_path)
        return self._baseline_pipeline is not None

    def analyze(self, text: str, backend: str = "transformer") -> SentimentAnalysis:
        cleaned = text.strip()
        if not cleaned:
            return SentimentAnalysis(
                polarity="neutral",
                confidence=1.0,
                sentiment_score=0.0,
                emotion="neutral",
                emotion_scores={e: (1.0 if e == "neutral" else 0.0) for e in TARGET_EMOTIONS},
                sarcasm_detected=False,
                model_used="fallback",
            )

        sarcasm_detected, sarcasm_reason = detect_sarcasm(cleaned)

        if backend == "baseline" and self._baseline_pipeline is not None:
            scores, model_used = self._predict_baseline(cleaned), "baseline_tfidf_lr"
        elif self._hf_pipeline is not None:
            scores, model_used = self._predict_transformer(cleaned), "transformer_distilroberta"
        elif self._baseline_pipeline is not None:
            scores, model_used = self._predict_baseline(cleaned), "baseline_tfidf_lr"
        else:
            scores, model_used = self._predict_lexicon(cleaned), "lexicon_fallback"

        emotion = max(TARGET_EMOTIONS, key=lambda e: scores.get(e, 0.0))
        confidence = round(float(scores.get(emotion, 0.5)), 4)

        sentiment_score = (
            scores.get("joy", 0.0) * 1.0
            + scores.get("love", 0.0) * 1.0
            + scores.get("surprise", 0.0) * 0.2
            - scores.get("sadness", 0.0) * 0.9
            - scores.get("anger", 0.0) * 0.95
            - scores.get("fear", 0.0) * 0.85
        )
        sentiment_score = max(-1.0, min(1.0, round(float(sentiment_score), 4)))

        if sarcasm_detected and sentiment_score > -0.1:
            sentiment_score = min(-0.45, -abs(sentiment_score) if sentiment_score != 0 else -0.45)
            if emotion in ("joy", "love", "surprise"):
                emotion = "anger"

        polarity: PolarityLabel
        if sentiment_score >= 0.15:
            polarity = "positive"
        elif sentiment_score <= -0.15:
            polarity = "negative"
        else:
            polarity = "neutral"

        return SentimentAnalysis(
            polarity=polarity,
            confidence=confidence,
            sentiment_score=sentiment_score,
            emotion=emotion,
            emotion_scores={k: round(float(v), 4) for k, v in scores.items()},
            sarcasm_detected=sarcasm_detected,
            sarcasm_reason=sarcasm_reason,
            model_used=model_used,
        )

    def _predict_transformer(self, text: str) -> dict[str, float]:
        raw = self._hf_pipeline(text)
        # transformers >= 4.x with top_k=None returns list[list[dict]]
        items = raw[0] if raw and isinstance(raw[0], list) else raw
        scores = {e: 0.0 for e in TARGET_EMOTIONS}
        for item in items:
            label = item["label"].lower()
            val = float(item["score"])
            if label == "disgust":
                scores["anger"] += val
            elif label in scores:
                scores[label] += val

        # Surface 'love' when affection cues appear alongside warm/positive emotion
        if LOVE_CUES.search(text) and (scores["joy"] + scores["neutral"]) > 0.25:
            love_boost = min(0.75, scores["joy"] * 0.8 + 0.25)
            scores["love"] = max(scores["love"], love_boost)
            scores["joy"] = max(0.0, scores["joy"] * 0.4)

        total = sum(scores.values()) or 1.0
        return {k: v / total for k, v in scores.items()}

    def _predict_baseline(self, text: str) -> dict[str, float]:
        probs = self._baseline_pipeline.predict_proba([text])[0]
        classes = self._baseline_pipeline.classes_
        scores = {e: 0.0 for e in TARGET_EMOTIONS}
        for cls, p in zip(classes, probs):
            if cls in scores:
                scores[cls] = float(p)
        total = sum(scores.values()) or 1.0
        return {k: v / total for k, v in scores.items()}

    @staticmethod
    def _predict_lexicon(text: str) -> dict[str, float]:
        lower = text.lower()
        scores = {e: 0.05 for e in TARGET_EMOTIONS}
        scores["neutral"] = 0.4
        if any(w in lower for w in ("happy", "excited", "great", "awesome", "yay", "glad", "wonderful")):
            scores["joy"] += 0.65
        if any(w in lower for w in ("sad", "cry", "depressed", "lonely", "heartbroken", "miserable", "down")):
            scores["sadness"] += 0.65
        if any(w in lower for w in ("angry", "mad", "furious", "annoyed", "hate", "frustrated", "irritated")):
            scores["anger"] += 0.65
        if any(w in lower for w in ("scared", "afraid", "anxious", "nervous", "worried", "panic", "terrified")):
            scores["fear"] += 0.65
        if any(w in lower for w in ("wow", "shocked", "surprised", "unbelievable", "whoa")):
            scores["surprise"] += 0.65
        if LOVE_CUES.search(text):
            scores["love"] += 0.70
        total = sum(scores.values())
        return {k: v / total for k, v in scores.items()}
