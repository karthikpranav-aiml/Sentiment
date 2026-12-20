"""Pydantic schemas for MoodMirror API requests and responses."""

from typing import Literal, Optional
from pydantic import BaseModel, Field


EmotionLabel = Literal["joy", "sadness", "anger", "fear", "surprise", "love", "neutral"]
PolarityLabel = Literal["positive", "neutral", "negative"]


class SentimentAnalysis(BaseModel):
    polarity: PolarityLabel
    confidence: float = Field(..., ge=0.0, le=1.0)
    sentiment_score: float = Field(..., ge=-1.0, le=1.0, description="Signed score in [-1, 1]")
    emotion: EmotionLabel
    emotion_scores: dict[str, float] = Field(default_factory=dict)
    sarcasm_detected: bool = False
    sarcasm_reason: Optional[str] = None
    model_used: str = "transformer"


class MoodSuggestion(BaseModel):
    music: str
    breathing_exercise: dict[str, str]
    quote: str


class CrisisInfo(BaseModel):
    triggered: bool = False
    reason: Optional[str] = None
    helplines: list[dict[str, str]] = Field(default_factory=list)


class ChatRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=4000)
    mood_mirror_mode: bool = True
    model_backend: Literal["transformer", "baseline"] = "transformer"


class ChatResponse(BaseModel):
    session_id: str
    user_message_id: int
    assistant_message_id: int
    reply: str
    mirror_line: Optional[str] = None
    tone_used: str
    sentiment: SentimentAnalysis
    crisis: CrisisInfo
    suggestions: MoodSuggestion
    timestamp: str


class MessageRecord(BaseModel):
    id: int
    session_id: str
    role: Literal["user", "assistant"]
    content: str
    mirror_line: Optional[str] = None
    polarity: Optional[str] = None
    confidence: Optional[float] = None
    sentiment_score: Optional[float] = None
    emotion: Optional[str] = None
    sarcasm_detected: bool = False
    crisis_triggered: bool = False
    tone_used: Optional[str] = None
    created_at: str


class TimelinePoint(BaseModel):
    id: int
    timestamp: str
    sentiment_score: float
    polarity: str
    emotion: str
    confidence: float
    sarcasm_detected: bool = False
    snippet: str


class EmotionDistributionItem(BaseModel):
    emotion: str
    count: int
    percentage: float


class MoodTimelineResponse(BaseModel):
    session_id: str
    timeline: list[TimelinePoint]
    emotion_distribution: list[EmotionDistributionItem]
    total_messages: int


class PeriodSummary(BaseModel):
    period: str
    message_count: int
    avg_sentiment_score: float
    dominant_emotion: str
    dominant_polarity: str
    sarcasm_count: int
    crisis_count: int


class MoodSummaryResponse(BaseModel):
    daily: PeriodSummary
    weekly: PeriodSummary
    overall_insight: str
