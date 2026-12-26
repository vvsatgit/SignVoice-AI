import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  BrainCircuit,
  CheckCircle2,
  Clock,
  Database,
  Loader2,
  RefreshCw,
  Square,
  XCircle,
} from 'lucide-react';
import { api } from '../services/api';
import { useApp } from '../context/AppContext';
import useTrainingJob from '../hooks/useTrainingJob';
import { formatClock, formatPercent, formatTime } from '../utils/format';

function Badge({ tone = 'neutral', children }) {
  return <span className={`badge badge-${tone}`}>{children}</span>;
}

export default function TrainingPanel() {
  const { modelStatus, refreshModelStatus } = useApp();
  const { job, loading, startTraining, cancelTraining } = useTrainingJob();
  const [collection,setCollection]=useState('include');
  const [epochs, setEpochs] = useState(40);
  const [batchSize, setBatchSize] = useState(32);
  const [stats, setStats] = useState(null);
  const [actionError, setActionError] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const lastFinishedKey = useRef(null);

  const loadStats = async () => {
    try {
      setStats(await api.datasetStats(collection));
    } catch {
      // The Train button stays enabled and the backend validates the dataset.
    }
  };

  useEffect(() => {
    loadStats();
  }, [collection]);

  useEffect(() => {
    if (!job) return;
    if (job.status === 'running' || job.status === 'queued') {
      setActionError('');
    }
    if (job.status === 'succeeded') {
      const key = `${job.job_id}:${job.finished_at}`;
      if (lastFinishedKey.current !== key) {
        lastFinishedKey.current = key;
        refreshModelStatus();
        loadStats();
      }
    }
    if (job.status === 'failed' || job.status === 'cancelled') {
      loadStats();
    }
  }, [job?.status, job?.job_id, job?.finished_at, refreshModelStatus]);

  const running = job?.status === 'running' || submitting;
  const perLabel = stats?.per_label || {};
  const insufficient = Object.entries(perLabel).filter(([, count]) => count < 3);
  const datasetReady = stats ? stats.num_labels >= 2 && insufficient.length === 0 : true;
  const statsKnown = stats !== null;

  const handleTrain = async () => {
    setActionError('');
    setSubmitting(true);
    try {
      await startTraining({
        epochs: Math.min(200, Math.max(1, Number(epochs) || 40)),
        batch_size: Math.min(256, Math.max(1, Number(batchSize) || 32)),
        seq_len: 30,
        collection,
        augment: false,
        augment_copies: 1,
      });
    } catch (error) {
      setActionError(error.message || 'Training could not be started.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancel = async () => {
    setCancelling(true);
    try {
      await cancelTraining();
    } catch (error) {
      setActionError(error.message || 'Cancel request failed.');
    } finally {
      setCancelling(false);
    }
  };

  const status = job?.status || 'idle';
  const progress = Math.max(0, Math.min(100, Number(job?.progress) || 0));
  const currentMetrics = job?.metrics;
  const result = job?.result;

  const badge = (() => {
    if (status === 'running') return <Badge tone="info"><Loader2 size={13} className="spin" /> Training</Badge>;
    if (status === 'succeeded') return <Badge tone="good"><CheckCircle2 size={13} /> Completed</Badge>;
    if (status === 'failed') return <Badge tone="danger"><XCircle size={13} /> Failed</Badge>;
    if (status === 'cancelled') return <Badge tone="warning"><Square size={13} /> Cancelled</Badge>;
    if (modelStatus?.trained) return <Badge tone="good"><CheckCircle2 size={13} /> Model ready</Badge>;
    return <Badge tone="neutral">Model not trained</Badge>;
  })();

  return (
    <section className="card training-panel" aria-labelledby="training-panel-title">
      <div className="card-head">
        <div className="card-title-group">
          <div className="icon-badge violet">
            <BrainCircuit size={21} />
          </div>
          <div>
            <h2 id="training-panel-title">Model training</h2>
            <p>Train the LSTM classifier on your collected ISL landmark samples. Runs on CPU.</p>
          </div>
        </div>
        <div className="training-head-right">
          {badge}
          <button type="button" className="icon-btn" onClick={loadStats} aria-label="Refresh dataset status" title="Refresh dataset status">
            <RefreshCw size={17} />
          </button>
        </div>
      </div>

      <div className="training-grid">
        <div className="training-ready">
          <label>Training source <select disabled={running} value={collection} onChange={e=>{setStats(null);setCollection(e.target.value)}}><option value="include">INCLUDE</option><option value="local">Local recordings</option><option value="all">Combined · verify labels first</option></select></label>
          {statsKnown ? (
            <>
              <div className="training-ready-count">
                <strong>{stats.total_samples}</strong> samples · <strong>{stats.num_labels}</strong> signs ·{' '}
                <strong>{stats.num_signers}</strong> identified signers
              </div>
              {!datasetReady && (
                <div className="inline-warning">
                  <AlertTriangle size={15} />
                  <span>
                    {stats.num_labels < 2
                      ? 'Collect samples for at least two signs. '
                      : ''}
                    {insufficient.length > 0
                      ? `Each sign needs 3 samples. Still short: ${insufficient
                          .map(([label, count]) => `${label} (${count}/3)`)
                          .join(', ')}.`
                      : ''}
                  </span>
                </div>
              )}
            </>
          ) : (
            <div className="training-ready-count muted">Reading dataset...</div>
          )}
          <div className="training-links">
            <Link to="/training" className="text-link">
              <Database size={14} /> Collect training data
            </Link>
            <span className="dot-sep">·</span>
            <span className="muted small">A successful run backs up and replaces the active model.</span>
          </div>
        </div>

        <div className="training-controls">
          <label className="field field-inline">
            <span>Epochs</span>
            <input
              type="number"
              min="1"
              max="200"
              value={epochs}
              onChange={(event) => setEpochs(event.target.value)}
              disabled={running}
              aria-label="Training epochs"
            />
          </label>
          <label className="field field-inline">
            <span>Batch size</span>
            <input
              type="number"
              min="1"
              max="256"
              value={batchSize}
              onChange={(event) => setBatchSize(event.target.value)}
              disabled={running}
              aria-label="Training batch size"
            />
          </label>
          <button
            type="button"
            className="btn btn-primary"
            onClick={handleTrain}
            disabled={running || !datasetReady || (statsKnown === false)}
            title={!datasetReady ? 'Collect at least 3 samples for each of at least 2 signs first.' : undefined}
          >
            {running ? <Loader2 size={17} className="spin" /> : <BrainCircuit size={17} />}
            {running ? 'Training...' : modelStatus?.trained ? 'Retrain model' : 'Train model'}
          </button>
          {status === 'running' && (
            <button type="button" className="btn btn-danger-soft" onClick={handleCancel} disabled={cancelling}>
              <Square size={15} /> {cancelling ? 'Stopping...' : 'Cancel'}
            </button>
          )}
        </div>
      </div>

      {(actionError || job?.status === 'failed') && (
        <div className="alert alert-error" role="alert">
          <AlertTriangle size={18} />
          <span>{actionError || job?.error || 'Training failed.'}</span>
        </div>
      )}

      {!statsKnown && !loading && !actionError && status !== 'running' && (
        <div className="alert alert-warning">
          <AlertTriangle size={18} />
          <span>Dataset statistics could not be loaded. The backend may be offline.</span>
        </div>
      )}

      {status === 'running' && (
        <div className="training-progress" aria-live="polite">
          <div className="progress-head">
            <span className="progress-stage">
              {job.epoch > 0 ? `Epoch ${job.epoch} / ${job.total_epochs}` : job.stage}
            </span>
            <span className="progress-value">{progress.toFixed(0)}%</span>
          </div>
          <div
            className="progress-track"
            role="progressbar"
            aria-valuemin="0"
            aria-valuemax="100"
            aria-valuenow={Math.round(progress)}
            aria-label="Training progress"
          >
            <div className="progress-fill" style={{ width: `${progress}%` }} />
          </div>
          <p className="progress-message">{job.message}</p>
        </div>
      )}

      {status === 'running' && currentMetrics && (
        <div className="metrics-grid compact">
          <div className="metric">
            <span>Train loss</span>
            <strong>{Number(currentMetrics.loss ?? 0).toFixed(4)}</strong>
          </div>
          <div className="metric">
            <span>Train accuracy</span>
            <strong>{formatPercent(currentMetrics.accuracy, 1)}</strong>
          </div>
          <div className="metric">
            <span>Validation loss</span>
            <strong>{Number(currentMetrics.val_loss ?? 0).toFixed(4)}</strong>
          </div>
          <div className="metric">
            <span>Validation accuracy</span>
            <strong>{formatPercent(currentMetrics.val_accuracy, 1)}</strong>
          </div>
        </div>
      )}

      {status === 'succeeded' && result && (
        <div className="training-result" aria-live="polite">
          <div className="metrics-grid compact">
            <div className="metric">
              <span>Held-out test accuracy</span>
              <strong>{formatPercent(result.accuracy, 1)}</strong>
            </div>
            <div className="metric">
              <span>Macro F1 score</span>
              <strong>{formatPercent(result.macro_f1, 1)}</strong>
            </div>
            <div className="metric">
              <span>Epochs completed</span>
              <strong>{result.epochs_completed}</strong>
            </div>
            <div className="metric">
              <span>Trained signs</span>
              <strong>{result.labels?.length ?? 0}</strong>
            </div>
          </div>
          <p className="result-note">
            <CheckCircle2 size={15} /> Saved model loaded for live recognition. These are test-set results, not
            training accuracy.
          </p>
        </div>
      )}

      {status === 'idle' && modelStatus?.trained && (
        <div className="training-result subtle">
          <div className="result-line">
            <strong>Saved model:</strong> {modelStatus.labels?.length || 0} signs
            {modelStatus.trained_at ? ` · trained ${formatTime(modelStatus.trained_at)}` : ''}
            {modelStatus.metrics?.accuracy != null ? ` · test accuracy ${formatPercent(modelStatus.metrics.accuracy, 1)}` : ''}
            {modelStatus.metrics?.macro_f1 != null ? ` · macro F1 ${formatPercent(modelStatus.metrics.macro_f1, 1)}` : ''}
          </div>
        </div>
      )}

      {status === 'idle' && !modelStatus?.trained && modelStatus && (
        <div className="alert alert-info">
          <BrainCircuit size={18} />
          <span>
            <strong>Model not trained.</strong> Collect at least 3 samples for each of two or more signs on the{' '}
            <Link to="/training" className="text-link">Sign Training</Link> page, then press <strong>Train model</strong>.
            Live recognition stays disabled until a real model exists.
          </span>
        </div>
      )}

      {Array.isArray(job?.logs) && job.logs.length > 0 && (
        <details className="training-logs" open={status === 'running' || status === 'failed'}>
          <summary>
            <Clock size={15} /> Training log ({job.logs.length})
          </summary>
          <div className="log-box" role="log" aria-label="Training log">
            {job.logs.slice(-12).map((entry, index) => (
              <div className="log-line" key={`${entry.time}-${index}`}>
                <span className="log-time">{formatClock(entry.time)}</span>
                <span>{entry.message}</span>
              </div>
            ))}
          </div>
        </details>
      )}
    </section>
  );
}
