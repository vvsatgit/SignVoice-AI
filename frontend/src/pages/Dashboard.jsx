import targets from '../targets.json';
import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  BookOpen,
  BrainCircuit,
  Camera,
  CameraOff,
  CheckCircle2,
  Hand,
  Loader2,
  MessageSquareText,
  RefreshCw,
  Sparkles,
  TrendingUp,
  Video,
} from 'lucide-react';
import PageHeader from '../components/PageHeader';
import TrainingPanel from '../components/TrainingPanel';
import { useApp } from '../context/AppContext';
import useCameraStatus from '../hooks/useCameraStatus';
import { api } from '../services/api';
import { formatLabel, formatPercent, formatTime } from '../utils/format';

function StatCard({ icon: Icon, tone, label, value, sub, footer }) {
  return (
    <article className="card stat-card">
      <div className={`icon-badge ${tone}`}>
        <Icon size={21} />
      </div>
      <div className="stat-body">
        <span className="stat-label">{label}</span>
        <strong className="stat-value">{value}</strong>
        {sub && <span className="stat-sub">{sub}</span>}
        {footer}
      </div>
    </article>
  );
}

export default function Dashboard() {
  const { modelStatus, refreshModelStatus, bootstrapping } = useApp();
  const [library, setLibrary] = useState(null);
  const [historyStats, setHistoryStats] = useState(null);
  const [recent, setRecent] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [cameraRefresh, setCameraRefresh] = useState(0);
  const camera = useCameraStatus(cameraRefresh);

  const loadDashboard = useCallback(async () => {
    setError('');
    const [libraryResult, statsResult, recentResult] = await Promise.allSettled([
      api.signs(),
      api.historyStats(),
      api.history({ limit: 5 }),
    ]);
    if (libraryResult.status === 'fulfilled') setLibrary(libraryResult.value);
    if (statsResult.status === 'fulfilled') setHistoryStats(statsResult.value);
    if (recentResult.status === 'fulfilled') setRecent(recentResult.value.items || []);
    if (
      libraryResult.status === 'rejected' &&
      statsResult.status === 'rejected' &&
      recentResult.status === 'rejected'
    ) {
      setError('Dashboard data could not be loaded. The backend may be offline.');
    }
    setLoading(false);
  }, []);

  useEffect(() => {
    loadDashboard();
  }, [loadDashboard, modelStatus?.trained_at]);

  const handleRefresh = async () => {
    setLoading(true);
    setCameraRefresh((value) => value + 1);
    await Promise.all([loadDashboard(), refreshModelStatus()]);
    setLoading(false);
  };

  const cameraTone =
    camera.status === 'available'
      ? 'good'
      : camera.status === 'blocked' || camera.status === 'unavailable'
        ? 'danger'
        : camera.status === 'unsupported'
          ? 'warning'
          : 'info';

  const topSigns = historyStats?.top_signs || [];
  const maxTopCount = topSigns.reduce((max, item) => Math.max(max, item.count), 0) || 1;
  const avgConfidence = Number(historyStats?.average_confidence || 0);

  return (
    <div className="page-stack">
      <PageHeader
        eyebrow="Overview"
        title="Dashboard"
        subtitle="Your local sign language workspace: collect real samples, train the temporal model, and turn signs into speech."
        actions={
          <button type="button" className="btn btn-secondary" onClick={handleRefresh} disabled={loading}>
            {loading ? <Loader2 size={17} className="spin" /> : <RefreshCw size={17} />}
            Refresh
          </button>
        }
      />

      {error && (
        <div className="alert alert-error" role="alert">
          {error}
        </div>
      )}

      <section className="hero-card" aria-labelledby="hero-title">
        <div className="hero-copy">
          <span className="hero-pill">
            <Sparkles size={14} /> INDIAN SIGN LANGUAGE  /  LOCAL INFERENCE
          </span>
          <h2 id="hero-title">
            Your signs. <span>Your voice.</span>
          </h2>
          <p>
            Sign a trained word, review the text and speak it aloud. Explore the vocabulary or add your own recordings.
          </p>
          <div className="hero-actions">
            <Link to="/translator" className="btn btn-primary btn-lg">
              <Video size={19} /> Start Translation <ArrowRight size={17} />
            </Link>
            <Link to="/training" className="btn btn-secondary btn-lg">
              <Hand size={18} /> Collect Training Data
            </Link>
          </div>
        </div>
        <div className="hero-visual" aria-hidden="true">
          <div className="hero-orbit orbit-one" />
          <div className="hero-orbit orbit-two" />
          <div className="hero-gesture">
            <Hand size={54} strokeWidth={1.6} />
          </div>
          <div className="hero-flow">
            <span>Webcam</span>
            <i />
            <span>Landmarks</span>
            <i />
            <span>LSTM</span>
            <i />
            <span>Sentence</span>
            <i />
            <span>Speech</span>
          </div>
        </div>
      </section>

      <Coverage library={library} model={modelStatus} />
      <div className="stats-grid">
        <StatCard
          icon={BrainCircuit}
          tone="cyan"
          label="Trained signs"
          value={library ? `${library.trained_count} / ${library.vocabulary_count}` : '—'}
          sub={library ? 'trained labels in the full library' : 'Loading sign library...'}
        />
        <StatCard
          icon={modelStatus?.trained ? CheckCircle2 : Sparkles}
          tone={modelStatus?.trained ? 'green' : 'violet'}
          label="Model status"
          value={modelStatus?.trained ? 'Ready' : bootstrapping ? 'Checking...' : 'Not trained'}
          sub={
            modelStatus?.trained
              ? `${modelStatus.model_type} · ${modelStatus.num_classes} classes${modelStatus.metrics?.accuracy != null ? ` · test acc ${formatPercent(modelStatus.metrics.accuracy, 1)}` : ''}`
              : 'Collect data, then train on this page'
          }
        />
        <StatCard
          icon={camera.status === 'unsupported' || camera.status === 'unavailable' || camera.status === 'blocked' ? CameraOff : Camera}
          tone={cameraTone}
          label="Camera status"
          value={camera.label}
          sub={camera.detail}
        />
        <StatCard
          icon={MessageSquareText}
          tone="pink"
          label="Translations"
          value={historyStats ? historyStats.total_translations : '—'}
          sub={historyStats ? `${historyStats.today_translations} today · history stored locally` : 'Loading history...'}
        />
      </div>

      <div className="dashboard-grid">
        <section className="card recent-card" aria-labelledby="recent-title">
          <div className="card-head">
            <div className="card-title-group">
              <div className="icon-badge cyan">
                <MessageSquareText size={20} />
              </div>
              <div>
                <h2 id="recent-title">Recent translations</h2>
                <p>Latest completed sentences from your local conversation history.</p>
              </div>
            </div>
            <Link to="/history" className="text-link">
              View all <ArrowRight size={14} />
            </Link>
          </div>

          {recent.length === 0 ? (
            <div className="empty-state compact">
              <div className="empty-icon">
                <MessageSquareText size={24} />
              </div>
              <strong>No translations yet</strong>
              <p>Open the Live Translator, sign a few words and lower your hands to finish a sentence.</p>
              <Link to="/translator" className="btn btn-secondary btn-sm">
                <Video size={15} /> Open Live Translator
              </Link>
            </div>
          ) : (
            <ul className="recent-list">
              {recent.map((item) => (
                <li key={item.id} className="recent-item">
                  <div className="recent-main">
                    <div className="recent-sentence">{item.final_sentence}</div>
                    <div className="recent-meta">
                      <span>{formatTime(item.timestamp)}</span>
                      <span className="meta-sep">·</span>
                      <span>{item.language === 'ta' ? 'Tamil' : 'English'}</span>
                      <span className="meta-sep">·</span>
                      <span>{formatPercent(item.confidence)} confidence</span>
                    </div>
                  </div>
                  <div className="recent-tokens" aria-label="Recognized signs">
                    {item.tokens.slice(0, 5).map((token, index) => (
                      <span className="token-pill small" key={`${item.id}-${index}`}>
                        {formatLabel(token)}
                      </span>
                    ))}
                    {item.tokens.length > 5 && <span className="token-more">+{item.tokens.length - 5}</span>}
                  </div>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="card stats-panel" aria-labelledby="recognition-stats-title">
          <div className="card-head">
            <div className="card-title-group">
              <div className="icon-badge violet">
                <TrendingUp size={20} />
              </div>
              <div>
                <h2 id="recognition-stats-title">Recognition statistics</h2>
                <p>Computed from saved conversation history.</p>
              </div>
            </div>
          </div>

          <div className="avg-confidence">
            <div>
              <span className="mini-label">Average confidence</span>
              <strong>{historyStats ? formatPercent(avgConfidence) : '—'}</strong>
            </div>
            <div className="confidence-track large">
              <div className="confidence-fill good" style={{ width: `${Math.round(avgConfidence * 100)}%` }} />
            </div>
          </div>

          {topSigns.length === 0 ? (
            <p className="muted small">Sign frequencies will appear after your first completed translation.</p>
          ) : (
            <div className="top-signs">
              <span className="mini-label">Most used signs</span>
              {topSigns.map((item) => (
                <div className="top-sign-row" key={item.label}>
                  <span className="top-sign-name">{formatLabel(item.label)}</span>
                  <div className="top-sign-track">
                    <div style={{ width: `${Math.max(8, (item.count / maxTopCount) * 100)}%` }} />
                  </div>
                  <span className="top-sign-count">{item.count}</span>
                </div>
              ))}
            </div>
          )}

          <div className="quick-links">
            <Link to="/library" className="quick-link">
              <BookOpen size={16} /> Browse Sign Library
            </Link>
            <Link to="/settings" className="quick-link">
              <Sparkles size={16} /> Voice & recognition settings
            </Link>
          </div>
        </section>
      </div>

      <TrainingPanel />
    </div>
  );
}

function Coverage({library,model}){
 const total=Object.keys(targets).length, covered=model?.labels?.filter(label=>targets[label]).length||0;
 return <section className="card coverage"><div><small>Target coverage</small><strong>{model ? covered+" / "+total:"…"}</strong><progress aria-label="Target coverage" value={covered} max={total}/></div>
 <div><small>Real recordings</small><strong>{library?.items.reduce((n,i)=>n+i.sample_count,0).toLocaleString() ?? "…"}</strong></div>
 <div><small>Held-out accuracy</small><strong>{model?.metrics?.accuracy!=null?formatPercent(model.metrics.accuracy,2):"Not evaluated"}</strong></div>
 <Link className="btn btn-secondary" to="/model">Training & evaluation</Link></section>
}