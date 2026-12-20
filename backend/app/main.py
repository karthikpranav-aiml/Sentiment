"""FastAPI application entry point for MoodMirror."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes import router
from backend.app.config import get_settings
from backend.app.database.db import Database
from backend.app.services.chat_service import ChatService
from backend.app.services.crisis_service import CrisisService
from backend.app.services.pdf_service import PDFService
from backend.app.services.sentiment_service import SentimentService


def create_app(load_transformer: bool = True, db_path: str | None = None) -> FastAPI:
    settings = get_settings()
    resolved_db_path = db_path or settings.database_path

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.db = Database(resolved_db_path)
        app.state.sentiment_service = SentimentService(
            hf_model_name=settings.hf_emotion_model,
            baseline_model_path=settings.baseline_model_path,
            load_transformer=load_transformer,
        )
        app.state.crisis_service = CrisisService()
        app.state.chat_service = ChatService(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_model,
        )
        app.state.pdf_service = PDFService()
        yield

    app = FastAPI(
        title="MoodMirror API",
        description="Emotion-aware AI chatbot powered by sentiment analysis",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)
    return app


app = create_app()
