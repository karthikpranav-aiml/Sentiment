import React, { useCallback, useEffect, useState } from 'react';
import { BarChart3, Download, MessageCircle, Moon, Sparkles, Sun } from 'lucide-react';
import {
  clearHistory,
  fetchHealth,
  fetchHistory,
  fetchModelEvaluation,
  fetchSummary,
  fetchTimeline,
  getPdfExportUrl,
  sendChatMessage,
} from './api';
import ChatPanel from './components/ChatPanel';
import DashboardPanel from './components/DashboardPanel';

export default function App() {
  const [darkMode, setDarkMode] = useState(true);
  const [activeTab, setActiveTab] = useState('chat');
  const [sessionId] = useState('default');
  const [messages, setMessages] = useState([]);
  const [latestMeta, setLatestMeta] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [moodMirrorMode, setMoodMirrorMode] = useState(true);
  const [modelBackend, setModelBackend] = useState('transformer');
  const [timelineData, setTimelineData] = useState(null);
  const [summaryData, setSummaryData] = useState(null);
  const [evaluationData, setEvaluationData] = useState(null);
  const [health, setHealth] = useState(null);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode);
  }, [darkMode]);

  const refreshAnalytics = useCallback(async () => {
    try {
      const [tl, sum] = await Promise.all([
        fetchTimeline(sessionId),
        fetchSummary(sessionId),
      ]);
      setTimelineData(tl);
      setSummaryData(sum);
    } catch (err) {
      console.error(err);
    }
  }, [sessionId]);

  useEffect(() => {
    (async () => {
      try {
        const [hist, h, evalRes] = await Promise.all([
          fetchHistory(sessionId),
          fetchHealth(),
          fetchModelEvaluation(),
        ]);
        setMessages(hist);
        setHealth(h);
        setEvaluationData(evalRes);
        await refreshAnalytics();
      } catch (err) {
        setError('Could not connect to MoodMirror backend. Make sure FastAPI is running on port 8000.');
      }
    })();
  }, [sessionId, refreshAnalytics]);

  const handleSend = async (text) => {
    setError(null);
    setLoading(true);
    try {
      const res = await sendChatMessage({
        sessionId,
        message: text,
        moodMirrorMode,
        modelBackend,
      });
      setLatestMeta(res);
      const updated = await fetchHistory(sessionId);
      setMessages(updated);
      await refreshAnalytics();
    } catch (err) {
      setError(err.message || 'Failed to send message');
    } finally {
      setLoading(false);
    }
  };

  const handleClear = async () => {
    await clearHistory(sessionId);
    setMessages([]);
    setLatestMeta(null);
    await refreshAnalytics();
  };

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 transition-colors">
      {/* Top Navbar */}
      <header className="border-b border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/80 backdrop-blur sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-indigo-500 to-purple-600 text-white flex items-center justify-center shadow-sm">
              <Sparkles className="w-5 h-5" />
            </div>
            <div>
              <h1 className="font-bold text-base leading-tight">MoodMirror</h1>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                Emotion-Aware AI Chatbot
                {health && !health.gemini_configured ? ' · Offline Adaptive Mode' : ''}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <nav className="flex rounded-xl bg-slate-100 dark:bg-slate-800 p-1">
              <button
                type="button"
                onClick={() => setActiveTab('chat')}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                  activeTab === 'chat'
                    ? 'bg-white dark:bg-slate-700 text-indigo-600 dark:text-indigo-300 shadow-sm'
                    : 'text-slate-600 dark:text-slate-300'
                }`}
              >
                <MessageCircle className="w-3.5 h-3.5" />
                Chat
              </button>
              <button
                type="button"
                onClick={() => {
                  setActiveTab('dashboard');
                  refreshAnalytics();
                }}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                  activeTab === 'dashboard'
                    ? 'bg-white dark:bg-slate-700 text-indigo-600 dark:text-indigo-300 shadow-sm'
                    : 'text-slate-600 dark:text-slate-300'
                }`}
              >
                <BarChart3 className="w-3.5 h-3.5" />
                Mood Dashboard
              </button>
            </nav>

            <a
              href={getPdfExportUrl(sessionId)}
              download
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 text-xs font-medium transition-colors"
            >
              <Download className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Export PDF</span>
            </a>

            <button
              type="button"
              onClick={() => setDarkMode((d) => !d)}
              aria-label="Toggle dark mode"
              className="p-2 rounded-xl border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
            >
              {darkMode ? <Sun className="w-4 h-4 text-amber-400" /> : <Moon className="w-4 h-4 text-slate-600" />}
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 py-5">
        {error && (
          <div className="mb-4 p-3 rounded-xl bg-rose-50 dark:bg-rose-950/50 border border-rose-200 dark:border-rose-800 text-rose-800 dark:text-rose-200 text-xs">
            {error}
          </div>
        )}

        {activeTab === 'chat' ? (
          <ChatPanel
            messages={messages}
            latestMeta={latestMeta}
            loading={loading}
            moodMirrorMode={moodMirrorMode}
            setMoodMirrorMode={setMoodMirrorMode}
            modelBackend={modelBackend}
            setModelBackend={setModelBackend}
            onSend={handleSend}
            onClear={handleClear}
          />
        ) : (
          <DashboardPanel
            timelineData={timelineData}
            summaryData={summaryData}
            evaluationData={evaluationData}
          />
        )}
      </main>
    </div>
  );
}
