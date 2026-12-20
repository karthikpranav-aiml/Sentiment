"""FastAPI route definitions for MoodMirror."""

from collections import Counter
import json
from pathlib import Path
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response

from backend.app.models.schemas import (
    ChatRequest,
    ChatResponse,
    EmotionDistributionItem,
    MessageRecord,
    MoodSummaryResponse,
    MoodTimelineResponse,
    PeriodSummary,
    TimelinePoint,
)


router = APIRouter(prefix="/api", tags=["MoodMirror"])


@router.get("/health")
def health_check(request: Request) -> dict:
    sentiment_svc = request.app.state.sentiment_service
    chat_svc = request.app.state.chat_service
    return {
        "status": "ok",
        "transformer_loaded": sentiment_svc._hf_pipeline is not None,
        "baseline_loaded": sentiment_svc._baseline_pipeline is not None,
        "gemini_configured": chat_svc._client is not None,
    }


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    db = request.app.state.db
    sentiment_svc = request.app.state.sentiment_service
    crisis_svc = request.app.state.crisis_service
    chat_svc = request.app.state.chat_service
    settings = request.app.state.settings

    # 1. Analyze sentiment, emotion, and sarcasm
    sentiment = sentiment_svc.analyze(payload.message, backend=payload.model_backend)

    # 2. Check crisis safety layer (phrase + negative streak)
    recent_sentiments = db.get_recent_user_sentiments(payload.session_id, limit=2)
    crisis = crisis_svc.evaluate(payload.message, sentiment.sentiment_score, recent_sentiments)

    # 3. Fetch short-term conversation memory BEFORE saving current turn
    recent_memory = db.get_recent_memory(payload.session_id, limit=settings.memory_window)

    # 4. Save user message
    user_msg_id, _ = db.save_message(
        session_id=payload.session_id,
        role="user",
        content=payload.message,
        polarity=sentiment.polarity,
        confidence=sentiment.confidence,
        sentiment_score=sentiment.sentiment_score,
        emotion=sentiment.emotion,
        sarcasm_detected=sentiment.sarcasm_detected,
        crisis_triggered=crisis.triggered,
    )

    # 5. Generate response (crisis override or adaptive Gemini/fallback)
    if crisis.triggered:
        reply = crisis_svc.build_crisis_response()
        mirror_line = (
            "I hear how much pain you're in right now, and your safety matters deeply."
            if payload.mood_mirror_mode
            else None
        )
        tone = "supportive & crisis-safe"
        from backend.app.services.chat_service import EMOTION_TONE_CONFIG

        suggestions = EMOTION_TONE_CONFIG["sadness"]["suggestions"]
    else:
        reply, mirror_line, tone, suggestions = chat_svc.generate_reply(
            user_message=payload.message,
            sentiment=sentiment,
            recent_memory=recent_memory,
            mood_mirror_mode=payload.mood_mirror_mode,
        )

    # 6. Save assistant message
    assistant_msg_id, ts = db.save_message(
        session_id=payload.session_id,
        role="assistant",
        content=reply,
        mirror_line=mirror_line,
        tone_used=tone,
        crisis_triggered=crisis.triggered,
    )

    return ChatResponse(
        session_id=payload.session_id,
        user_message_id=user_msg_id,
        assistant_message_id=assistant_msg_id,
        reply=reply,
        mirror_line=mirror_line,
        tone_used=tone,
        sentiment=sentiment,
        crisis=crisis,
        suggestions=suggestions,
        timestamp=ts,
    )


@router.get("/history/{session_id}", response_model=list[MessageRecord])
def get_history(session_id: str, request: Request, limit: int = Query(default=100, le=500)) -> list[MessageRecord]:
    db = request.app.state.db
    rows = db.get_history(session_id, limit=limit)
    return [MessageRecord(**r) for r in rows]


@router.delete("/history/{session_id}")
def clear_history(session_id: str, request: Request) -> dict:
    db = request.app.state.db
    db.clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}


@router.get("/mood/timeline", response_model=MoodTimelineResponse)
def get_mood_timeline(
    request: Request,
    session_id: str = Query(default="default"),
) -> MoodTimelineResponse:
    db = request.app.state.db
    points_raw = db.get_timeline(session_id)
    points = [TimelinePoint(**p) for p in points_raw]

    total = len(points)
    counts = Counter(p.emotion for p in points)
    distribution = [
        EmotionDistributionItem(
            emotion=emotion,
            count=count,
            percentage=round((count / total) * 100.0, 1) if total else 0.0,
        )
        for emotion, count in counts.most_common()
    ]

    return MoodTimelineResponse(
        session_id=session_id,
        timeline=points,
        emotion_distribution=distribution,
        total_messages=total,
    )


@router.get("/mood/summary", response_model=MoodSummaryResponse)
def get_mood_summary(
    request: Request,
    session_id: str = Query(default="all"),
) -> MoodSummaryResponse:
    db = request.app.state.db
    daily = PeriodSummary(**db.get_period_summary("daily", days=1, session_id=session_id))
    weekly = PeriodSummary(**db.get_period_summary("weekly", days=7, session_id=session_id))

    if weekly.message_count == 0:
        insight = "Start chatting with MoodMirror to build your personalized daily and weekly mood insights."
    elif weekly.avg_sentiment_score >= 0.25:
        insight = (
            f"Your mood over the past week has been predominantly positive "
            f"(avg {weekly.avg_sentiment_score:+.2f}), led by {weekly.dominant_emotion}."
        )
    elif weekly.avg_sentiment_score <= -0.25:
        insight = (
            f"You've navigated heavier emotions this week (avg {weekly.avg_sentiment_score:+.2f}), "
            f"most often {weekly.dominant_emotion}. Remember to lean on calming breaks and support."
        )
    else:
        insight = (
            f"Your emotional state this week has been balanced (avg {weekly.avg_sentiment_score:+.2f}), "
            f"with {weekly.dominant_emotion} appearing most frequently."
        )

    return MoodSummaryResponse(daily=daily, weekly=weekly, overall_insight=insight)


@router.get("/export/pdf")
def export_pdf(
    request: Request,
    session_id: str = Query(default="default"),
) -> Response:
    db = request.app.state.db
    pdf_svc = request.app.state.pdf_service

    messages = db.get_history(session_id, limit=500)
    daily = db.get_period_summary("daily", days=1, session_id=session_id)
    weekly = db.get_period_summary("weekly", days=7, session_id=session_id)

    pdf_bytes = pdf_svc.generate_report(
        session_id=session_id,
        messages=messages,
        daily_summary=daily,
        weekly_summary=weekly,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="moodmirror-{session_id}.pdf"'},
    )


@router.get("/models/evaluation")
def get_model_evaluation(request: Request) -> dict:
    settings = request.app.state.settings
    metrics_path = Path(settings.evaluation_metrics_path)
    if not metrics_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Evaluation metrics not found yet. Run ml/train_and_evaluate.py first.",
        )
    return json.loads(metrics_path.read_text(encoding="utf-8"))
