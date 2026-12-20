"""Adaptive chatbot service using Gemini API with emotion-aware system prompts."""

from typing import Optional
from google import genai

from backend.app.models.schemas import MoodSuggestion, SentimentAnalysis


EMOTION_TONE_CONFIG: dict[str, dict] = {
    "joy": {
        "tone": "energetic & celebratory",
        "system_prompt": (
            "You are MoodMirror, an emotionally intelligent AI companion. "
            "The user is feeling joyful and upbeat. Match their positive energy with warmth, "
            "enthusiasm, and encouragement. Celebrate their win or good mood without being over-the-top. "
            "Keep your reply concise (2-4 sentences) and ask a gentle follow-up question."
        ),
        "mirror_template": "You're radiating genuine joy right now—it's wonderful to feel that lift with you.",
        "suggestions": MoodSuggestion(
            music="Upbeat Indie Pop / Feel-Good Acoustic (e.g., 'Walking on Sunshine' vibes)",
            breathing_exercise={
                "name": "Energizing Breath",
                "steps": "Inhale deeply for 4s, hold 2s, exhale with a smile for 4s. Repeat 3 times.",
                "duration": "30s",
            },
            quote="Joy is not in things; it is in us. — Richard Wagner",
        ),
    },
    "sadness": {
        "tone": "empathetic & gentle",
        "system_prompt": (
            "You are MoodMirror, an emotionally intelligent AI companion. "
            "The user is feeling sad or down. Respond with deep empathy, gentleness, and zero judgment. "
            "Validate their feelings first before offering any gentle perspective. Never give medical advice. "
            "Keep your reply warm and concise (2-4 sentences)."
        ),
        "mirror_template": "I can sense how heavy things feel right now, and it's completely okay to feel sad.",
        "suggestions": MoodSuggestion(
            music="Soft Lo-Fi Piano / Rainy Day Ambient (gentle, comforting tempo)",
            breathing_exercise={
                "name": "4-7-8 Soothing Breath",
                "steps": "Inhale quietly for 4s, hold for 7s, exhale slowly through your mouth for 8s.",
                "duration": "60s",
            },
            quote="Even the darkest night will end and the sun will rise. — Victor Hugo",
        ),
    },
    "anger": {
        "tone": "calming & validating",
        "system_prompt": (
            "You are MoodMirror, an emotionally intelligent AI companion. "
            "The user is feeling angry or frustrated. Stay calm, grounded, and non-defensive. "
            "Acknowledge why they might feel frustrated without escalating or lecturing. "
            "Offer a steady space to vent or unpack what happened. Keep your reply concise (2-4 sentences)."
        ),
        "mirror_template": "It sounds like something really crossed a line and left you feeling frustrated.",
        "suggestions": MoodSuggestion(
            music="Calm Instrumental / Deep Ambient Soundscapes (slow, steady rhythm)",
            breathing_exercise={
                "name": "Box Breathing (4-4-4-4)",
                "steps": "Inhale 4s, hold 4s, exhale 4s, hold empty 4s. Repeat 4 cycles to release tension.",
                "duration": "64s",
            },
            quote="For every minute you remain angry, you give up sixty seconds of peace of mind. — Ralph Waldo Emerson",
        ),
    },
    "fear": {
        "tone": "motivating & reassuring",
        "system_prompt": (
            "You are MoodMirror, an emotionally intelligent AI companion. "
            "The user is feeling anxious, worried, or afraid. Be steady, reassuring, and gently motivating. "
            "Help them break big worries into one small, manageable next step. Never give medical advice. "
            "Keep your reply grounding and concise (2-4 sentences)."
        ),
        "mirror_template": "I hear the worry in your words—when everything feels uncertain, taking one breath at a time helps.",
        "suggestions": MoodSuggestion(
            music="Warm Acoustic Guitar / Nature & Forest Sounds",
            breathing_exercise={
                "name": "5-4-3-2-1 Grounding + Slow Exhale",
                "steps": "Name 3 things you can see, then inhale for 4s and exhale slowly for 6s.",
                "duration": "45s",
            },
            quote="Courage does not always roar. Sometimes courage is the quiet voice saying, 'I will try again tomorrow.' — Mary Anne Radmacher",
        ),
    },
    "surprise": {
        "tone": "curious & engaged",
        "system_prompt": (
            "You are MoodMirror, an emotionally intelligent AI companion. "
            "The user is feeling surprised or caught off guard. Be curious, attentive, and engaged. "
            "Help them process what just happened—whether it's exciting or unsettling. "
            "Keep your reply concise (2-4 sentences)."
        ),
        "mirror_template": "That clearly caught you off guard—it's a lot to take in all at once.",
        "suggestions": MoodSuggestion(
            music="Chill Electronic / Curious Downtempo Beats",
            breathing_exercise={
                "name": "Pause & Reset Breath",
                "steps": "Take two slow, deep breaths in through the nose and out through the mouth to settle your focus.",
                "duration": "20s",
            },
            quote="The unexpected is often where new possibilities quietly begin.",
        ),
    },
    "love": {
        "tone": "warm & appreciative",
        "system_prompt": (
            "You are MoodMirror, an emotionally intelligent AI companion. "
            "The user is expressing warmth, gratitude, or affection. Respond with genuine warmth, "
            "appreciation, and kindness. Encourage them to savor that connection. "
            "Keep your reply concise (2-4 sentences)."
        ),
        "mirror_template": "There is so much warmth and care in what you just shared.",
        "suggestions": MoodSuggestion(
            music="Soulful Acoustic / Warm Neo-Soul",
            breathing_exercise={
                "name": "Heart-Centered Breath",
                "steps": "Place a hand over your chest, inhale warmth for 5s, exhale gratitude for 5s.",
                "duration": "40s",
            },
            quote="Where there is love there is life. — Mahatma Gandhi",
        ),
    },
    "neutral": {
        "tone": "balanced & thoughtful",
        "system_prompt": (
            "You are MoodMirror, an emotionally intelligent AI companion. "
            "The user's tone is calm or neutral. Respond in a clear, friendly, and thoughtful manner. "
            "Invite them to share what's on their mind if they'd like. Keep your reply concise (2-4 sentences)."
        ),
        "mirror_template": "You seem steady and reflective right now—I'm here for whatever is on your mind.",
        "suggestions": MoodSuggestion(
            music="Focus Lo-Fi Beats / Soft Jazz",
            breathing_exercise={
                "name": "Mindful Clarity Breath",
                "steps": "Inhale gently for 4s, pause 1s, exhale smoothly for 5s.",
                "duration": "30s",
            },
            quote="Calmness is the cradle of power. — Josiah Gilbert Holland",
        ),
    },
}


class ChatService:
    """Generates emotion-adaptive responses using Gemini API with offline fallback."""

    def __init__(self, api_key: str = "", model_name: str = "gemini-4-hydrogen") -> None:
        self.api_key = api_key.strip()
        self.model_name = model_name
        self._client: Optional[genai.Client] = None
        if self.api_key and self.api_key != "your_gemini_api_key_here":
            try:
                self._client = genai.Client(api_key=self.api_key)
            except Exception as exc:
                print(f"[ChatService] Warning: could not initialize Gemini client: {exc}")
                self._client = None

    def generate_reply(
        self,
        user_message: str,
        sentiment: SentimentAnalysis,
        recent_memory: list[dict],
        mood_mirror_mode: bool = True,
    ) -> tuple[str, Optional[str], str, MoodSuggestion]:
        cfg = EMOTION_TONE_CONFIG.get(sentiment.emotion, EMOTION_TONE_CONFIG["neutral"])
        tone = cfg["tone"]
        suggestions: MoodSuggestion = cfg["suggestions"]

        mirror_line: Optional[str] = None
        if mood_mirror_mode:
            if sentiment.sarcasm_detected:
                mirror_line = (
                    "It sounds like you're using humor or sarcasm to mask some real frustration underneath."
                )
            else:
                mirror_line = cfg["mirror_template"]

        system_prompt = cfg["system_prompt"]
        if sentiment.sarcasm_detected:
            system_prompt += (
                " Note: Sarcasm was detected in the user's message. Acknowledge the underlying "
                "frustration gently rather than taking literal positive words at face value."
            )

        reply = self._call_gemini(user_message, system_prompt, recent_memory)
        if not reply:
            reply = self._fallback_reply(user_message, sentiment)

        return reply, mirror_line, tone, suggestions

    def _call_gemini(
        self,
        user_message: str,
        system_prompt: str,
        recent_memory: list[dict],
    ) -> Optional[str]:
        if self._client is None:
            return None

        history_lines = []
        for item in recent_memory[-8:]:
            speaker = "User" if item["role"] == "user" else "MoodMirror"
            history_lines.append(f"{speaker}: {item['content']}")
        history_block = "\n".join(history_lines)

        full_input = (
            f"Recent conversation:\n{history_block}\n\nUser: {user_message}"
            if history_block
            else user_message
        )

        try:
            interaction = self._client.interactions.create(
                model=self.model_name,
                input=full_input,
                system_instruction=system_prompt,
                generation_config={"temperature": 0.7, "max_output_tokens": 350},
                store=False,
            )
            text = (interaction.output_text or "").strip()
            return text or None
        except Exception as exc:
            print(f"[ChatService] Gemini API call failed, using fallback: {exc}")
            return None

    @staticmethod
    def _fallback_reply(user_message: str, sentiment: SentimentAnalysis) -> str:
        if sentiment.sarcasm_detected:
            return (
                "I hear the edge of frustration behind that—things clearly haven't been going smoothly. "
                "Want to tell me what actually happened?"
            )

        fallbacks = {
            "joy": (
                "That sounds genuinely exciting! Hold onto that momentum—what was the highlight of it for you?"
            ),
            "sadness": (
                "I'm really sorry you're going through that. Take your time—if you want to talk through "
                "what's weighing on you, I'm right here listening."
            ),
            "anger": (
                "That sounds deeply frustrating, and it makes sense you'd feel fired up about it. "
                "What part of the situation is bothering you the most right now?"
            ),
            "fear": (
                "Feeling anxious when things feel uncertain is completely human. Let's take it one small "
                "step at a time—what's the one thing on your mind that feels biggest right now?"
            ),
            "surprise": (
                "Whoa, that sounds like quite a twist! How are you feeling about it now that it's sunk in?"
            ),
            "love": (
                "That's such a heartfelt thing to share. Moments of real connection and gratitude mean so much—what inspired it?"
            ),
            "neutral": (
                "Thanks for sharing that with me. Tell me a bit more about what's on your mind today."
            ),
        }
        return fallbacks.get(sentiment.emotion, fallbacks["neutral"])
