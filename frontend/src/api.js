const API_BASE = '/api';

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error('Backend health check failed');
  return res.json();
}

export async function sendChatMessage({ sessionId, message, moodMirrorMode, modelBackend }) {
  const res = await fetch(`${API_BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      session_id: sessionId,
      message,
      mood_mirror_mode: moodMirrorMode,
      model_backend: modelBackend,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to send message');
  }
  return res.json();
}

export async function fetchHistory(sessionId) {
  const res = await fetch(`${API_BASE}/history/${encodeURIComponent(sessionId)}`);
  if (!res.ok) throw new Error('Failed to load chat history');
  return res.json();
}

export async function clearHistory(sessionId) {
  const res = await fetch(`${API_BASE}/history/${encodeURIComponent(sessionId)}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error('Failed to clear history');
  return res.json();
}

export async function fetchTimeline(sessionId) {
  const res = await fetch(`${API_BASE}/mood/timeline?session_id=${encodeURIComponent(sessionId)}`);
  if (!res.ok) throw new Error('Failed to load mood timeline');
  return res.json();
}

export async function fetchSummary(sessionId = 'all') {
  const res = await fetch(`${API_BASE}/mood/summary?session_id=${encodeURIComponent(sessionId)}`);
  if (!res.ok) throw new Error('Failed to load mood summary');
  return res.json();
}

export async function fetchModelEvaluation() {
  const res = await fetch(`${API_BASE}/models/evaluation`);
  if (!res.ok) return null;
  return res.json();
}

export function getPdfExportUrl(sessionId) {
  return `${API_BASE}/export/pdf?session_id=${encodeURIComponent(sessionId)}`;
}
