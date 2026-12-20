"""PDF report generator for MoodMirror chat history and mood analytics."""

from datetime import datetime, timezone
from fpdf import FPDF, XPos, YPos


def _safe_text(text: str) -> str:
    """Normalize text for FPDF core fonts (latin-1 safe)."""
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2014": "--",
        "\u2013": "-",
        "\u2022": "*",
        "\u2026": "...",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", errors="replace").decode("latin-1")


class PDFService:
    """Generates downloadable PDF reports of conversation and mood trends."""

    def generate_report(
        self,
        session_id: str,
        messages: list[dict],
        daily_summary: dict,
        weekly_summary: dict,
    ) -> bytes:
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        # Header
        pdf.set_font("Helvetica", "B", 20)
        pdf.set_text_color(79, 70, 229)
        pdf.cell(pdf.epw, 12, "MoodMirror - Emotion & Chat Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(100, 116, 139)
        generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        pdf.cell(
            pdf.epw,
            6,
            _safe_text(f"Session: {session_id}   |   Generated: {generated_at}"),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.ln(4)

        # Summary section
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(pdf.epw, 8, "Mood Summary", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        pdf.set_font("Helvetica", "", 10)
        for label, summary in [("Last 24 Hours", daily_summary), ("Last 7 Days", weekly_summary)]:
            line = (
                f"{label}: {summary['message_count']} messages | "
                f"Avg Score: {summary['avg_sentiment_score']:+.2f} | "
                f"Dominant Emotion: {summary['dominant_emotion']} | "
                f"Polarity: {summary['dominant_polarity']} | "
                f"Sarcasm Flags: {summary['sarcasm_count']}"
            )
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(pdf.epw, 6, _safe_text(line))

        pdf.ln(4)

        # Conversation log
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(pdf.epw, 8, "Conversation Transcript", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(2)

        if not messages:
            pdf.set_font("Helvetica", "I", 10)
            pdf.cell(pdf.epw, 6, "No messages recorded in this session yet.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        else:
            for msg in messages:
                role = "You" if msg["role"] == "user" else "MoodMirror"
                ts = str(msg.get("created_at", ""))[:19].replace("T", " ")

                pdf.set_font("Helvetica", "B", 10)
                if msg["role"] == "user":
                    pdf.set_text_color(30, 64, 175)
                    meta = (
                        f" | {msg.get('emotion', 'neutral')} "
                        f"({msg.get('polarity', 'neutral')}, "
                        f"score {float(msg.get('sentiment_score') or 0.0):+.2f})"
                    )
                    if msg.get("sarcasm_detected"):
                        meta += " [Sarcasm]"
                else:
                    pdf.set_text_color(6, 95, 70)
                    meta = f" | Tone: {msg.get('tone_used', 'balanced')}"

                pdf.set_x(pdf.l_margin)
                pdf.cell(pdf.epw, 6, _safe_text(f"[{ts}] {role}{meta}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

                if msg.get("mirror_line"):
                    pdf.set_font("Helvetica", "I", 9)
                    pdf.set_text_color(109, 40, 217)
                    pdf.set_x(pdf.l_margin)
                    pdf.multi_cell(pdf.epw, 5, _safe_text(f"Mirror: {msg['mirror_line']}"))

                pdf.set_font("Helvetica", "", 10)
                pdf.set_text_color(30, 41, 59)
                pdf.set_x(pdf.l_margin)
                pdf.multi_cell(pdf.epw, 5, _safe_text(msg.get("content", "")))
                pdf.ln(3)

        out = pdf.output()
        return bytes(out)
