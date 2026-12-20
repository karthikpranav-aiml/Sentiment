"""Integration tests for MoodMirror FastAPI endpoints."""

from fastapi.testclient import TestClient
from backend.app.main import create_app


def _make_client(tmp_path) -> TestClient:
    db_file = str(tmp_path / "test_moodmirror.db")
    app = create_app(load_transformer=False, db_path=db_file)
    return TestClient(app)


def test_health_endpoint(tmp_path):
    with _make_client(tmp_path) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"


def test_chat_history_timeline_summary_and_pdf(tmp_path):
    with _make_client(tmp_path) as client:
        # 1. Send a joyful message
        r1 = client.post(
            "/api/chat",
            json={
                "session_id": "test-sess",
                "message": "I am so happy and excited, I got the internship!",
                "mood_mirror_mode": True,
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["sentiment"]["emotion"] == "joy"
        assert d1["sentiment"]["polarity"] == "positive"
        assert d1["mirror_line"] is not None
        assert d1["suggestions"]["music"]

        # 2. Send an anxious message
        r2 = client.post(
            "/api/chat",
            json={
                "session_id": "test-sess",
                "message": "Now I am nervous and worried about the first day.",
                "mood_mirror_mode": False,
            },
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["sentiment"]["emotion"] == "fear"
        assert d2["mirror_line"] is None

        # 3. History
        hist = client.get("/api/history/test-sess")
        assert hist.status_code == 200
        assert len(hist.json()) == 4  # 2 user + 2 assistant

        # 4. Timeline
        tl = client.get("/api/mood/timeline?session_id=test-sess")
        assert tl.status_code == 200
        tl_data = tl.json()
        assert tl_data["total_messages"] == 2
        assert len(tl_data["emotion_distribution"]) == 2

        # 5. Summary
        summary = client.get("/api/mood/summary?session_id=test-sess")
        assert summary.status_code == 200
        assert summary.json()["daily"]["message_count"] == 2

        # 6. Export PDF
        pdf = client.get("/api/export/pdf?session_id=test-sess")
        assert pdf.status_code == 200
        assert pdf.headers["content-type"] == "application/pdf"
        assert pdf.content[:4] == b"%PDF"


def test_crisis_endpoint_response(tmp_path):
    with _make_client(tmp_path) as client:
        resp = client.post(
            "/api/chat",
            json={
                "session_id": "crisis-sess",
                "message": "I want to hurt myself tonight.",
                "mood_mirror_mode": True,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["crisis"]["triggered"] is True
        assert "988" in data["reply"]
