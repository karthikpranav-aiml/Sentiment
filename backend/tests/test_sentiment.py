"""Unit tests for sentiment, emotion, sarcasm, and crisis detection services."""

from backend.app.services.crisis_service import CrisisService
from backend.app.services.sentiment_service import SentimentService, detect_sarcasm


def test_sarcasm_detection_explicit_tag():
    flagged, reason = detect_sarcasm("Oh wonderful, another Monday morning crash /s")
    assert flagged is True
    assert reason is not None


def test_sarcasm_detection_contrast():
    flagged, reason = detect_sarcasm("Great, my laptop crashed again right before the demo")
    assert flagged is True
    assert reason is not None


def test_sarcasm_negative_case():
    flagged, _ = detect_sarcasm("I had a really peaceful walk in the park today.")
    assert flagged is False


def test_lexicon_fallback_emotions_and_polarity():
    svc = SentimentService(load_transformer=False)

    joy = svc.analyze("I am so happy and excited about this awesome news!")
    assert joy.emotion == "joy"
    assert joy.polarity == "positive"
    assert joy.sentiment_score > 0.15

    sad = svc.analyze("I feel so sad and lonely today, everything feels miserable.")
    assert sad.emotion == "sadness"
    assert sad.polarity == "negative"
    assert sad.sentiment_score < -0.15

    love = svc.analyze("I am so grateful and thankful, I really love my friends.")
    assert love.emotion == "love"
    assert love.polarity == "positive"


def test_crisis_phrase_detection():
    crisis = CrisisService()
    res = crisis.evaluate("I don't want to live anymore, I want to end my life.", -0.9, [])
    assert res.triggered is True
    assert len(res.helplines) >= 2


def test_crisis_negative_streak_detection():
    crisis = CrisisService()
    recent = [
        {"sentiment_score": -0.8},
        {"sentiment_score": -0.75},
    ]
    res = crisis.evaluate("Everything keeps getting worse and I feel hopeless.", -0.7, recent)
    assert res.triggered is True
    assert "streak" in (res.reason or "").lower()


def test_crisis_normal_message():
    crisis = CrisisService()
    res = crisis.evaluate("Just a bit tired after work.", -0.2, [{"sentiment_score": 0.3}])
    assert res.triggered is False
