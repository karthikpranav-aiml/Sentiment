import React from 'react';
import {
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Activity, Award, Calendar, TrendingUp } from 'lucide-react';

const EMOTION_COLORS = {
  joy: '#f59e0b',
  sadness: '#3b82f6',
  anger: '#f43f5e',
  fear: '#a855f7',
  surprise: '#06b6d4',
  love: '#ec4899',
  neutral: '#64748b',
};

export default function DashboardPanel({ timelineData, summaryData, evaluationData }) {
  const timeline = (timelineData?.timeline || []).map((pt, idx) => ({
    index: `#${idx + 1}`,
    score: pt.sentiment_score,
    emotion: pt.emotion,
    snippet: pt.snippet,
    time: pt.timestamp?.slice(11, 16) || '',
  }));

  const distribution = timelineData?.emotion_distribution || [];
  const daily = summaryData?.daily;
  const weekly = summaryData?.weekly;

  const baseEval = evaluationData?.baseline_eval_sample;
  const transEval = evaluationData?.transformer_eval_sample;

  return (
    <div className="space-y-5">
      {/* Insight Banner */}
      <div className="rounded-2xl border border-indigo-200 dark:border-indigo-900/60 bg-indigo-50/70 dark:bg-indigo-950/30 p-4 flex items-start gap-3">
        <TrendingUp className="w-5 h-5 text-indigo-600 dark:text-indigo-400 shrink-0 mt-0.5" />
        <div>
          <div className="text-xs font-semibold uppercase tracking-wider text-indigo-600 dark:text-indigo-400">
            Mood Insight
          </div>
          <p className="text-sm text-slate-800 dark:text-slate-200 mt-0.5">
            {summaryData?.overall_insight || 'Send messages in the chat to see your mood insights.'}
          </p>
        </div>
      </div>

      {/* Daily & Weekly Summary Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {[
          { title: 'Daily Summary (Last 24h)', data: daily, icon: Activity },
          { title: 'Weekly Summary (Last 7d)', data: weekly, icon: Calendar },
        ].map(({ title, data, icon: Icon }) => (
          <div
            key={title}
            className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm"
          >
            <div className="flex items-center gap-2 text-sm font-semibold mb-3">
              <Icon className="w-4 h-4 text-indigo-500" />
              {title}
            </div>
            {data ? (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                <div className="p-2.5 rounded-xl bg-slate-50 dark:bg-slate-800/70">
                  <div className="text-slate-500 dark:text-slate-400">Messages</div>
                  <div className="text-lg font-bold mt-0.5">{data.message_count}</div>
                </div>
                <div className="p-2.5 rounded-xl bg-slate-50 dark:bg-slate-800/70">
                  <div className="text-slate-500 dark:text-slate-400">Avg Score</div>
                  <div className="text-lg font-bold mt-0.5 font-mono">
                    {data.avg_sentiment_score >= 0 ? '+' : ''}
                    {data.avg_sentiment_score.toFixed(2)}
                  </div>
                </div>
                <div className="p-2.5 rounded-xl bg-slate-50 dark:bg-slate-800/70">
                  <div className="text-slate-500 dark:text-slate-400">Top Emotion</div>
                  <div className="text-base font-bold mt-0.5 capitalize">{data.dominant_emotion}</div>
                </div>
                <div className="p-2.5 rounded-xl bg-slate-50 dark:bg-slate-800/70">
                  <div className="text-slate-500 dark:text-slate-400">Sarcasm</div>
                  <div className="text-lg font-bold mt-0.5">{data.sarcasm_count}</div>
                </div>
              </div>
            ) : (
              <p className="text-xs text-slate-500">Loading...</p>
            )}
          </div>
        ))}
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Line Chart */}
        <div className="lg:col-span-7 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm">
          <h3 className="text-sm font-semibold mb-3">Sentiment Score Timeline (-1.0 to +1.0)</h3>
          {timeline.length === 0 ? (
            <div className="h-64 flex items-center justify-center text-xs text-slate-500">
              No messages recorded yet in this session.
            </div>
          ) : (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={timeline}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.2} />
                  <XAxis dataKey="index" tick={{ fontSize: 12 }} />
                  <YAxis domain={[-1, 1]} tick={{ fontSize: 12 }} />
                  <Tooltip
                    formatter={(val) => [Number(val).toFixed(2), 'Sentiment']}
                    labelFormatter={(lbl, payload) => {
                      const pt = payload?.[0]?.payload;
                      return pt ? `${lbl} (${pt.emotion}) — ${pt.snippet}` : lbl;
                    }}
                  />
                  <Line
                    type="monotone"
                    dataKey="score"
                    stroke="#6366f1"
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                    activeDot={{ r: 6 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        {/* Pie Chart */}
        <div className="lg:col-span-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm">
          <h3 className="text-sm font-semibold mb-3">Emotion Distribution</h3>
          {distribution.length === 0 ? (
            <div className="h-64 flex items-center justify-center text-xs text-slate-500">
              No emotion data yet.
            </div>
          ) : (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={distribution}
                    dataKey="count"
                    nameKey="emotion"
                    cx="50%"
                    cy="50%"
                    innerRadius={50}
                    outerRadius={85}
                    paddingAngle={3}
                  >
                    {distribution.map((entry) => (
                      <Cell
                        key={entry.emotion}
                        fill={EMOTION_COLORS[entry.emotion] || '#64748b'}
                      />
                    ))}
                  </Pie>
                  <Tooltip formatter={(val, name) => [`${val} msgs`, name]} />
                  <Legend />
                </PieChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Model Evaluation Comparison */}
      {baseEval && transEval && (
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm">
          <div className="flex items-center gap-2 text-sm font-semibold mb-3">
            <Award className="w-4 h-4 text-amber-500" />
            GoEmotions Model Comparison ({evaluationData.dataset_sizes?.eval_sample} paired test samples)
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <th className="py-2 pr-4">Model</th>
                  <th className="py-2 px-3">Accuracy</th>
                  <th className="py-2 px-3">Precision (Macro)</th>
                  <th className="py-2 px-3">Recall (Macro)</th>
                  <th className="py-2 px-3">F1 (Macro)</th>
                  <th className="py-2 px-3">F1 (Weighted)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                <tr>
                  <td className="py-2 pr-4 font-medium">Baseline (TF-IDF + Logistic Regression)</td>
                  <td className="py-2 px-3 font-mono">{baseEval.accuracy.toFixed(4)}</td>
                  <td className="py-2 px-3 font-mono">{baseEval.precision_macro.toFixed(4)}</td>
                  <td className="py-2 px-3 font-mono">{baseEval.recall_macro.toFixed(4)}</td>
                  <td className="py-2 px-3 font-mono">{baseEval.f1_macro.toFixed(4)}</td>
                  <td className="py-2 px-3 font-mono">{baseEval.f1_weighted.toFixed(4)}</td>
                </tr>
                <tr>
                  <td className="py-2 pr-4 font-medium">Transformer (DistilRoBERTa)</td>
                  <td className="py-2 px-3 font-mono">{transEval.accuracy.toFixed(4)}</td>
                  <td className="py-2 px-3 font-mono">{transEval.precision_macro.toFixed(4)}</td>
                  <td className="py-2 px-3 font-mono">{transEval.recall_macro.toFixed(4)}</td>
                  <td className="py-2 px-3 font-mono">{transEval.f1_macro.toFixed(4)}</td>
                  <td className="py-2 px-3 font-mono">{transEval.f1_weighted.toFixed(4)}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
