import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Bot,
  Music,
  Quote,
  Send,
  Sparkles,
  Trash2,
  User,
  Wind,
} from 'lucide-react';

const EMOTION_STYLES = {
  joy: 'bg-amber-100 text-amber-800 dark:bg-amber-900/40 dark:text-amber-300 border-amber-300/60',
  sadness: 'bg-blue-100 text-blue-800 dark:bg-blue-900/40 dark:text-blue-300 border-blue-300/60',
  anger: 'bg-rose-100 text-rose-800 dark:bg-rose-900/40 dark:text-rose-300 border-rose-300/60',
  fear: 'bg-purple-100 text-purple-800 dark:bg-purple-900/40 dark:text-purple-300 border-purple-300/60',
  surprise: 'bg-cyan-100 text-cyan-800 dark:bg-cyan-900/40 dark:text-cyan-300 border-cyan-300/60',
  love: 'bg-pink-100 text-pink-800 dark:bg-pink-900/40 dark:text-pink-300 border-pink-300/60',
  neutral: 'bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300 border-slate-300/60',
};

const QUICK_PROMPTS = [
  { label: 'Joyful', text: 'I finally finished my big project and got amazing feedback today!' },
  { label: 'Sad', text: 'I feel really down and lonely tonight, nothing seems to go right.' },
  { label: 'Frustrated', text: 'I am so angry that my code broke right before the deadline!' },
  { label: 'Anxious', text: 'I am really nervous and worried about my interview tomorrow.' },
  { label: 'Sarcastic', text: 'Oh great, another Monday morning system crash /s' },
];

export default function ChatPanel({
  messages,
  latestMeta,
  loading,
  moodMirrorMode,
  setMoodMirrorMode,
  modelBackend,
  setModelBackend,
  onSend,
  onClear,
}) {
  const [input, setInput] = useState('');
  const [breathingActive, setBreathingActive] = useState(false);
  const [breathSeconds, setBreathSeconds] = useState(30);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  useEffect(() => {
    if (!breathingActive) return;
    if (breathSeconds <= 0) {
      setBreathingActive(false);
      return;
    }
    const timer = setTimeout(() => setBreathSeconds((s) => s - 1), 1000);
    return () => clearTimeout(timer);
  }, [breathingActive, breathSeconds]);

  const handleSubmit = (e) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || loading) return;
    setInput('');
    onSend(trimmed);
  };

  const startBreathing = () => {
    setBreathSeconds(30);
    setBreathingActive(true);
  };

  const suggestions = latestMeta?.suggestions;
  const currentSentiment = latestMeta?.sentiment;
  const crisis = latestMeta?.crisis;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 h-[calc(100vh-8.5rem)] min-h-[560px]">
      {/* Main Chat Column */}
      <div className="lg:col-span-8 flex flex-col rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm overflow-hidden">
        {/* Chat Sub-header */}
        <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2 bg-slate-50/70 dark:bg-slate-900/80">
          <div className="flex items-center gap-3">
            <label className="inline-flex items-center gap-2 text-xs font-medium cursor-pointer select-none">
              <input
                type="checkbox"
                checked={moodMirrorMode}
                onChange={(e) => setMoodMirrorMode(e.target.checked)}
                className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
              />
              <span className="flex items-center gap-1 text-slate-700 dark:text-slate-300">
                <Sparkles className="w-3.5 h-3.5 text-indigo-500" />
                Mood Mirror Mode
              </span>
            </label>

            <select
              value={modelBackend}
              onChange={(e) => setModelBackend(e.target.value)}
              aria-label="Emotion detection model"
              className="text-xs rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 px-2.5 py-1.5 text-slate-700 dark:text-slate-200"
            >
              <option value="transformer">Model: DistilRoBERTa (HF)</option>
              <option value="baseline">Model: TF-IDF + Logistic Regression</option>
            </select>
          </div>

          <button
            type="button"
            onClick={onClear}
            className="inline-flex items-center gap-1.5 text-xs text-slate-500 hover:text-rose-600 dark:text-slate-400 dark:hover:text-rose-400 transition-colors"
          >
            <Trash2 className="w-3.5 h-3.5" />
            Clear Chat
          </button>
        </div>

        {/* Crisis Banner */}
        {crisis?.triggered && (
          <div className="mx-4 mt-3 p-3.5 rounded-xl bg-rose-50 dark:bg-rose-950/50 border border-rose-200 dark:border-rose-800 text-rose-900 dark:text-rose-100 text-xs space-y-1.5">
            <div className="flex items-center gap-2 font-semibold text-sm">
              <AlertTriangle className="w-4 h-4 text-rose-600 dark:text-rose-400 shrink-0" />
              Crisis Support Resources ({crisis.reason})
            </div>
            <div className="grid sm:grid-cols-3 gap-2 pt-1">
              {crisis.helplines?.map((h, idx) => (
                <div key={idx} className="p-2 rounded-lg bg-white/70 dark:bg-slate-900/60 border border-rose-200/70 dark:border-rose-800/60">
                  <div className="font-semibold">{h.name}</div>
                  <div className="text-rose-700 dark:text-rose-300">{h.contact}</div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Messages */}
        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {messages.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center text-center px-6 py-10">
              <div className="w-12 h-12 rounded-2xl bg-indigo-100 dark:bg-indigo-900/40 text-indigo-600 dark:text-indigo-400 flex items-center justify-center mb-3">
                <Sparkles className="w-6 h-6" />
              </div>
              <h2 className="text-lg font-semibold">Welcome to MoodMirror</h2>
              <p className="text-sm text-slate-500 dark:text-slate-400 max-w-md mt-1">
                Share how you&apos;re feeling. I detect your emotion, polarity, and sarcasm in real time,
                adapt my tone, and track your mood timeline.
              </p>
              <div className="flex flex-wrap justify-center gap-2 mt-5">
                {QUICK_PROMPTS.map((qp) => (
                  <button
                    key={qp.label}
                    type="button"
                    onClick={() => onSend(qp.text)}
                    className="text-xs px-3 py-1.5 rounded-full border border-slate-200 dark:border-slate-700 hover:border-indigo-400 hover:bg-indigo-50 dark:hover:bg-indigo-950/40 transition-colors"
                  >
                    Try: {qp.label}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((msg) => {
              const isUser = msg.role === 'user';
              const emotionClass = EMOTION_STYLES[msg.emotion] || EMOTION_STYLES.neutral;
              return (
                <div
                  key={msg.id}
                  className={`flex gap-3 ${isUser ? 'justify-end' : 'justify-start'}`}
                >
                  {!isUser && (
                    <div className="w-8 h-8 rounded-xl bg-indigo-600 text-white flex items-center justify-center shrink-0 mt-0.5">
                      <Bot className="w-4 h-4" />
                    </div>
                  )}

                  <div className={`max-w-[82%] space-y-1.5 ${isUser ? 'items-end flex flex-col' : ''}`}>
                    <div
                      className={`rounded-2xl px-4 py-2.5 text-sm leading-relaxed whitespace-pre-wrap ${
                        isUser
                          ? 'bg-indigo-600 text-white rounded-br-sm'
                          : 'bg-slate-100 dark:bg-slate-800 text-slate-800 dark:text-slate-100 rounded-bl-sm'
                      }`}
                    >
                      {!isUser && msg.mirror_line && (
                        <div className="mb-2 pl-2.5 border-l-2 border-indigo-400 dark:border-indigo-500 italic text-xs text-indigo-700 dark:text-indigo-300">
                          {msg.mirror_line}
                        </div>
                      )}
                      {msg.content}
                    </div>

                    {/* Metadata badges */}
                    {isUser && msg.emotion && (
                      <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                        <span className={`px-2 py-0.5 rounded-full border font-medium capitalize ${emotionClass}`}>
                          {msg.emotion}
                        </span>
                        <span className="px-2 py-0.5 rounded-full bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 capitalize">
                          {msg.polarity} ({Math.round((msg.confidence || 0) * 100)}%)
                        </span>
                        {msg.sarcasm_detected && (
                          <span className="px-2 py-0.5 rounded-full bg-amber-100 dark:bg-amber-900/50 text-amber-800 dark:text-amber-200 font-medium">
                            Sarcasm Flagged
                          </span>
                        )}
                      </div>
                    )}

                    {!isUser && msg.tone_used && (
                      <div className="text-[11px] text-slate-500 dark:text-slate-400 px-1">
                        Tone: <span className="font-medium capitalize">{msg.tone_used}</span>
                      </div>
                    )}
                  </div>

                  {isUser && (
                    <div className="w-8 h-8 rounded-xl bg-slate-200 dark:bg-slate-700 text-slate-700 dark:text-slate-200 flex items-center justify-center shrink-0 mt-0.5">
                      <User className="w-4 h-4" />
                    </div>
                  )}
                </div>
              );
            })
          )}

          {loading && (
            <div className="flex gap-3 items-center text-xs text-slate-500 dark:text-slate-400">
              <div className="w-8 h-8 rounded-xl bg-indigo-600/80 text-white flex items-center justify-center animate-pulse">
                <Bot className="w-4 h-4" />
              </div>
              <span>Analyzing emotion &amp; crafting adaptive response...</span>
            </div>
          )}
          <div ref={bottomRef} />
        </div>

        {/* Input Form */}
        <form
          onSubmit={handleSubmit}
          className="p-3 border-t border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900/80 flex gap-2"
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Share how you're feeling..."
            className="flex-1 rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 px-4 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
          />
          <button
            type="submit"
            disabled={loading || !input.trim()}
            className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-700 disabled:opacity-50 text-white text-sm font-medium transition-colors"
          >
            <Send className="w-4 h-4" />
            Send
          </button>
        </form>
      </div>

      {/* Right Companion Column */}
      <div className="lg:col-span-4 flex flex-col gap-4 overflow-y-auto">
        {/* Live Emotion Readout */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-3">
            Live Emotion Readout
          </h3>
          {currentSentiment ? (
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <span
                  className={`px-3 py-1 rounded-full text-sm font-semibold capitalize border ${
                    EMOTION_STYLES[currentSentiment.emotion] || EMOTION_STYLES.neutral
                  }`}
                >
                  {currentSentiment.emotion}
                </span>
                <span className="text-xs text-slate-500 dark:text-slate-400">
                  Confidence: <strong>{Math.round(currentSentiment.confidence * 100)}%</strong>
                </span>
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-500 dark:text-slate-400">Sentiment Score</span>
                  <span className="font-mono font-semibold">
                    {currentSentiment.sentiment_score >= 0 ? '+' : ''}
                    {currentSentiment.sentiment_score.toFixed(2)} ({currentSentiment.polarity})
                  </span>
                </div>
                <div className="h-2 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
                  <div
                    className={`h-full transition-all ${
                      currentSentiment.sentiment_score >= 0.15
                        ? 'bg-emerald-500'
                        : currentSentiment.sentiment_score <= -0.15
                        ? 'bg-rose-500'
                        : 'bg-slate-400'
                    }`}
                    style={{
                      width: `${Math.round(((currentSentiment.sentiment_score + 1) / 2) * 100)}%`,
                    }}
                  />
                </div>
              </div>

              {currentSentiment.sarcasm_detected && (
                <div className="text-xs px-2.5 py-1.5 rounded-lg bg-amber-50 dark:bg-amber-950/40 text-amber-800 dark:text-amber-300 border border-amber-200 dark:border-amber-800">
                  Sarcasm detected: {currentSentiment.sarcasm_reason}
                </div>
              )}
            </div>
          ) : (
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Send a message to see real-time emotion, polarity, and confidence scores.
            </p>
          )}
        </div>

        {/* Mood-Based Suggestions */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm space-y-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
            Mood-Based Suggestions
          </h3>

          {suggestions ? (
            <div className="space-y-3 text-xs">
              <div className="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/70 space-y-1">
                <div className="flex items-center gap-1.5 font-semibold text-indigo-600 dark:text-indigo-400">
                  <Music className="w-3.5 h-3.5" />
                  Music Vibe
                </div>
                <p className="text-slate-700 dark:text-slate-300">{suggestions.music}</p>
              </div>

              <div className="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/70 space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-1.5 font-semibold text-emerald-600 dark:text-emerald-400">
                    <Wind className="w-3.5 h-3.5" />
                    {suggestions.breathing_exercise?.name}
                  </span>
                  <button
                    type="button"
                    onClick={breathingActive ? () => setBreathingActive(false) : startBreathing}
                    className="px-2 py-0.5 rounded-md bg-emerald-600 text-white text-[11px] hover:bg-emerald-700"
                  >
                    {breathingActive ? `${breathSeconds}s (Stop)` : 'Start 30s'}
                  </button>
                </div>
                <p className="text-slate-700 dark:text-slate-300">
                  {suggestions.breathing_exercise?.steps}
                </p>
              </div>

              <div className="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/70 space-y-1">
                <div className="flex items-center gap-1.5 font-semibold text-amber-600 dark:text-amber-400">
                  <Quote className="w-3.5 h-3.5" />
                  Reflection Quote
                </div>
                <p className="italic text-slate-700 dark:text-slate-300">{suggestions.quote}</p>
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Music, breathing exercises, and quotes adapt to your detected mood.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
