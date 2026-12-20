"""Crisis safety layer for detecting high-risk phrases and negative streaks."""

import re
from backend.app.models.schemas import CrisisInfo


HIGH_RISK_PATTERNS = [
    re.compile(r"\b(kill myself|end my life|want to die|wanna die|suicide|suicidal)\b", re.IGNORECASE),
    re.compile(r"\b(self[- ]?harm|hurt myself|cut myself|harm myself)\b", re.IGNORECASE),
    re.compile(r"\b(no reason to live|better off dead|can'?t go on|give up on life)\b", re.IGNORECASE),
]

DEFAULT_HELPLINES = [
    {
        "name": "988 Suicide & Crisis Lifeline (US & Canada)",
        "contact": "Call or text 988 (Available 24/7, free & confidential)",
    },
    {
        "name": "Crisis Text Line",
        "contact": "Text HOME to 741741",
    },
    {
        "name": "International Helplines",
        "contact": "https://findahelpline.com",
    },
]


class CrisisService:
    """Evaluates user messages and recent sentiment streaks for crisis risk."""

    def evaluate(
        self,
        text: str,
        current_sentiment_score: float,
        recent_user_sentiments: list[dict],
    ) -> CrisisInfo:
        for pattern in HIGH_RISK_PATTERNS:
            if pattern.search(text):
                return CrisisInfo(
                    triggered=True,
                    reason="High-risk distress phrase detected",
                    helplines=DEFAULT_HELPLINES,
                )

        # Check for a sustained very negative streak (current + last 2 user messages <= -0.65)
        if current_sentiment_score <= -0.65 and len(recent_user_sentiments) >= 2:
            last_two_scores = [float(r.get("sentiment_score") or 0.0) for r in recent_user_sentiments[:2]]
            if all(s <= -0.65 for s in last_two_scores):
                return CrisisInfo(
                    triggered=True,
                    reason="Sustained very negative emotional streak detected",
                    helplines=DEFAULT_HELPLINES,
                )

        return CrisisInfo(triggered=False)

    @staticmethod
    def build_crisis_response() -> str:
        return (
            "I'm really sorry you're carrying so much pain right now, and I want you to know "
            "you don't have to go through this alone. While I'm an AI and can't provide medical "
            "or clinical advice, please consider reaching out to someone who can support you right away:\n\n"
            "• **988 Suicide & Crisis Lifeline (US & Canada):** Call or text **988** (24/7, free, confidential)\n"
            "• **Crisis Text Line:** Text **HOME** to **741741**\n"
            "• **Outside North America:** Visit **findahelpline.com** for free local support\n\n"
            "If you're in immediate danger, please call your local emergency number or reach out to a trusted person nearby."
        )
