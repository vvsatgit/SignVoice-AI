import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  CameraOff,
  CheckCircle2,
  Circle,
  Database,
  Hand,
  Info,
  Loader2,
  RefreshCw,
  Square,
  Trash2,
  UserRound,
} from 'lucide-react';
import Preview from '../components/Preview';
import PageHeader from '../components/PageHeader';
import CameraStage from '../components/CameraStage';
import { useApp } from '../context/AppContext';
import useLandmarkPipeline from '../hooks/useLandmarkPipeline';
import { api } from '../services/api';
import { formatLabel, formatPercent, formatTime, wait } from '../utils/format';

const LABEL_PREVIEW = /^(?:[A-Z][A-Z0-9 ]{0,29}|[0-9]{1,6})$/;
const SIGNER_PATTERN = /^[A-Za-z0-9_.-]{1,64}$/;
const FPS = 12;

function previewCanonical(raw) {
  return String(raw || '')
    .trim()
    .toUpperCase()
    .replace(/[_-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function loadSignerId() {
  try {
    const cached = window.localStorage.getItem('signvoice-signer-id');
    if (cached && SIGNER_PATTERN.test(cached)) return cached;
  } catch {
    // ignore
  }
  const generated = `signer-${Math.random().toString(36).slice(2, 8)}`;
  try {
    window.localStorage.setItem('signvoice-signer-id', generated);
  } catch {
    // ignore
  }
  return generated;
}

export default function SignTraining() {
  const { settings, modelStatus, notify } = useApp();
  const videoRef = useRef(null);
  const canvasRef = useRef(null);

  const [stats, setStats] = useState(null);
  const [library, setLibrary] = useState(null);
  const [samples, setSamples] = useState([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState('');

  const [label, setLabel] = useState(() => {
    try {
      return window.localStorage.getItem('signvoice-training-label') || 'HELLO';
    } catch {
      return 'HELLO';
    }
  });
  const [signerId, setSignerId] = useState(loadSignerId);
  const [framesPerSample, setFramesPerSample] = useState(30);
  const [samplesThisSession, setSamplesThisSession] = useState(3);
  const [targetSamples, setTargetSamples] = useState(15);

  const [sessionActive, setSessionActive] = useState(false);
  const [phase, setPhase] = useState('idle'); // idle | countdown | recording | rest
  const [countdown, setCountdown] = useState(null);
  const [statusText, setStatusText] = useState('Press Start Recording. The camera starts automatically if it is off.');
  const [preview,setPreview]=useState(null);
  const [quality,setQuality]=useState("");
  const [capturedCount, setCapturedCount] = useState(0);
  const [sessionSaved, setSessionSaved] = useState(0);
  const [sessionTotal, setSessionTotal] = useState(0);
  const [recordError, setRecordError] = useState('');
  const [notice, setNotice] = useState('');
  const [deletingId, setDeletingId] = useState(null);

  const sessionActiveRef = useRef(false);
  const stopRequestedRef = useRef(false);
  const recordingRef = useRef(false);
  const framesRef = useRef([]);
  const requiredFramesRef = useRef(30);
  const captureResolveRef = useRef(null);

  const canonicalLabel = useMemo(() => previewCanonical(label), [label]);
  const labelValid = LABEL_PREVIEW.test(canonicalLabel);
  const signerValid = SIGNER_PATTERN.test(signerId.trim());
  const clampedFrames = Math.min(90, Math.max(12, Number(framesPerSample) || 30));
  const clampedBatch = Math.min(20, Math.max(1, Number(samplesThisSession) || 1));
  const clampedTarget = Math.min(50, Math.max(3, Number(targetSamples) || 15));

  const overlay = useMemo(
    () => ({ hands: settings.show_hands, pose: settings.show_pose, face: settings.show_face }),
    [settings.show_hands, settings.show_pose, settings.show_face],
  );

  const handleSample = useCallback((frame) => {
    if (!recordingRef.current) return;
    framesRef.current.push(frame);
    setCapturedCount(framesRef.current.length);
    if (framesRef.current.length >= requiredFramesRef.current) {
      recordingRef.current = false;
      const resolve = captureResolveRef.current;
      captureResolveRef.current = null;
      if (resolve) resolve(framesRef.current);
    }
  }, []);

  const pipeline = useLandmarkPipeline({
    videoRef,
    canvasRef,
    onSample: handleSample,
    overlay,
  });

  const refreshStats = useCallback(async () => {
    try {
      const [statsData, libraryData] = await Promise.all([api.datasetStats(), api.signs()]);
      setStats(statsData);
      setLibrary(libraryData);
      setLoadError('');
    } catch (error) {
      setLoadError(error?.message || 'Dataset statistics could not be loaded.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refreshStats();
  }, [refreshStats]);

  // Samples for the sign currently typed in the label field.
  const statsTotal = stats?.total_samples;
  useEffect(() => {
    if (!labelValid) {
      setSamples([]);
      return undefined;
    }
    let cancelled = false;
    const timer = setTimeout(async () => {
      try {
        const result = await api.datasetSamples(canonicalLabel);
        if (!cancelled) setSamples(result.items || []);
      } catch {
        if (!cancelled) setSamples([]);
      }
    }, 280);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [canonicalLabel, labelValid, statsTotal]);

  useEffect(() => {
    try {
      window.localStorage.setItem('signvoice-signer-id', signerId.trim());
    } catch {
      // ignore
    }
  }, [signerId]);

  useEffect(
    () => () => {
      stopRequestedRef.current = true;
      recordingRef.current = false;
      if (captureResolveRef.current) {
        const resolve = captureResolveRef.current;
        captureResolveRef.current = null;
        resolve(framesRef.current);
      }
    },
    [],
  );

  const waitForFrames = (required) =>
    new Promise((resolve) => {
      requiredFramesRef.current = required;
      framesRef.current = [];
      recordingRef.current = true;
      const timeout = setTimeout(() => {
        if (recordingRef.current) {
          recordingRef.current = false;
          captureResolveRef.current = null;
          resolve(framesRef.current);
        }
      }, Math.max(6000, required * 130 + 3000));
      captureResolveRef.current = (frames) => {
        clearTimeout(timeout);
        resolve([...frames]);
      };
    });

  const handleStartSession = async () => {
    setRecordError('');
    setNotice('');
    if (sessionActiveRef.current) return;
    if (!labelValid) {
      setRecordError('Enter a valid sign label: start with a letter, use letters, digits and spaces, maximum 30 characters.');
      return;
    }
    if (!signerValid) {
      setRecordError('Signer ID must use 1-64 letters, digits, dot, dash or underscore.');
      return;
    }
    try {
      window.localStorage.setItem('signvoice-training-label', canonicalLabel);
    } catch {
      // ignore
    }

    if (!pipeline.isStreaming) {
      const started = await pipeline.startCamera(settings.camera_device_id || undefined);
      if (!started) {
        setRecordError('The camera could not be started. Fix the camera issue below and try again.');
        return;
      }
    }
    if (sessionActiveRef.current) return;

    const requiredFrames = clampedFrames;
    const batchCount = clampedBatch;
    sessionActiveRef.current = true;
    stopRequestedRef.current = false;
    setSessionActive(true);
    setSessionTotal(batchCount);
    setSessionSaved(0);
    let savedNow = 0;
    let failed = false;
    let cancelled = false;

    for (let index = 0; index < batchCount; index += 1) {
      if (stopRequestedRef.current) {
        cancelled = true;
        break;
      }
      setPhase('countdown');
      setStatusText(`Sample ${index + 1} of ${batchCount}: get ready...`);
      setCapturedCount(0);
      for (let count = 3; count >= 1; count -= 1) {
        if (stopRequestedRef.current) {
          cancelled = true;
          break;
        }
        setCountdown(count);
        // eslint-disable-next-line no-await-in-loop
        await wait(1000);
      }
      setCountdown(null);
      if (cancelled || stopRequestedRef.current) {
        cancelled = true;
        break;
      }
      setPhase('recording');
      setStatusText(`Recording sample ${index + 1} of ${batchCount}. Perform the full sign with both hands in view.`);
      const startedAt = performance.now();
      // eslint-disable-next-line no-await-in-loop
      const frames = await waitForFrames(requiredFrames);
      const visible = frames.filter(f=>f.hands?.length).length;
      setQuality("Hand visibility: "+visible+"/"+frames.length+" frames"+(visible < frames.length*.7 ? " · Low visibility. Review and retake." : ""));
      const durationMs = Math.max(1, performance.now() - startedAt);
      recordingRef.current = false;
      setPhase('idle');
      if (stopRequestedRef.current) {
        cancelled = true;
        break;
      }
      if (frames.length < requiredFrames) {
        failed = true;
        setRecordError(
          `Only ${frames.length} of ${requiredFrames} frames were captured. Keep the camera active and try again.`,
        );
        break;
      }
      try {
        // eslint-disable-next-line no-await-in-loop
        const response = await api.addSample({
          label: canonicalLabel,
          signer_id: signerId.trim(),
          frames,
          frames_per_second: Math.min(60, frames.length * 1000 / durationMs),
          duration_ms: Math.round(durationMs),
        });
        savedNow += 1;
        setSessionSaved(savedNow);
        setStats(response.stats);
        setStatusText(`Saved sample ${savedNow} of ${batchCount} for ${formatLabel(canonicalLabel)}.`);
        setNotice(`Sample ${savedNow} of ${batchCount} saved. It contains ${frames.length} frames of landmarks, not raw video.`);
      } catch (error) {
        failed = true;
        setRecordError(error?.message || 'The sample was rejected by the backend.');
        break;
      }
      if (index < batchCount - 1 && !stopRequestedRef.current) {
        setPhase('rest');
        setStatusText('Saved. Short rest before the next repetition...');
        // eslint-disable-next-line no-await-in-loop
        await wait(900);
        setPhase('idle');
      }
    }

    recordingRef.current = false;
    captureResolveRef.current = null;
    setPhase('idle');
    setCountdown(null);
    setSessionActive(false);
    sessionActiveRef.current = false;
    if (cancelled) {
      setStatusText(`Recording stopped. ${savedNow} sample${savedNow === 1 ? '' : 's'} saved this session.`);
    } else if (!failed) {
      setStatusText(`Session complete. ${savedNow} sample${savedNow === 1 ? '' : 's'} saved for ${formatLabel(canonicalLabel)}.`);
    } else {
      setStatusText(`Session stopped early. ${savedNow} sample${savedNow === 1 ? '' : 's'} saved.`);
    }
    refreshStats();
  };

  const handleStopSession = () => {
    stopRequestedRef.current = true;
    setStatusText('Stopping recording...');
    if (captureResolveRef.current) {
      recordingRef.current = false;
      const resolve = captureResolveRef.current;
      captureResolveRef.current = null;
      resolve(framesRef.current);
    }
  };

  const handleDeleteSample = async (sampleId) => {
    setDeletingId(sampleId);
    setRecordError('');
    try {
      const response = await api.deleteSample(sampleId);
      setStats(response.stats);
      setSamples((previous) => previous.filter((item) => item.sample_id !== sampleId));
      setNotice('Sample deleted from the dataset.');
      notify('Sample deleted.', 'info');
    } catch (error) {
      setRecordError(error?.message || 'The sample could not be deleted.');
    } finally {
      setDeletingId(null);
    }
  };

  const counts = stats?.per_label || {};
  const libraryItems = library?.items || [];
  const modelLabels = new Set(modelStatus?.labels || []);

  const progressRows = useMemo(() => {
    const rows = libraryItems.map((item) => ({
      key: item.label,
      label: item.label,
      name: item.name,
      count: counts[item.label] ?? item.sample_count ?? 0,
    }));
    if (canonicalLabel && labelValid && !rows.some((row) => row.label === canonicalLabel)) {
      rows.push({
        key: canonicalLabel,
        label: canonicalLabel,
        name: formatLabel(canonicalLabel),
        count: counts[canonicalLabel] ?? 0,
      });
    }
    return rows.sort((a, b) => b.count - a.count || a.name.localeCompare(b.name));
  }, [libraryItems, counts, canonicalLabel, labelValid]);

  const totalForTarget = Math.max(1, clampedTarget);
  const datalistId = 'sign-label-suggestions';
  const readyForTraining = stats ? stats.num_labels >= 2 && Object.values(counts).every((count) => count >= 3) : false;

  return (
    <div className="page-stack">
      <PageHeader
        eyebrow="Data collection"
        title="Sign Training"
        subtitle="Record real landmark sequences for each sign. These samples are the only source of model knowledge — nothing is hardcoded or simulated."
        actions={
          <button type="button" className="btn btn-secondary" onClick={refreshStats} disabled={loading}>
            {loading ? <Loader2 size={17} className="spin" /> : <RefreshCw size={17} />}
            Refresh dataset
          </button>
        }
      />

      {loadError && (
        <div className="alert alert-error" role="alert">
          <AlertTriangle size={18} /> {loadError}
        </div>
      )}

      <div className="alert alert-info">
        <Info size={18} />
        <span>
          Only extracted landmarks are stored locally — no webcam video or audio is saved. Use an anonymous signer ID
          and record several repetitions. For the best model, collect samples from at least three different signers or
          sessions per sign.
        </span>
      </div>

      {quality && <div className="inline-note" role="status">{quality}</div>}
      <section className="card capture-setup" aria-labelledby="capture-setup-title">
        <div className="card-head">
          <div className="card-title-group">
            <div className="icon-badge cyan">
              <Database size={20} />
            </div>
            <div>
              <h2 id="capture-setup-title">Capture setup</h2>
              <p>Choose the sign, signer and recording length. Labels become custom signs automatically.</p>
            </div>
          </div>
        </div>
        <div className="setup-grid">
          <label className="field">
            <span>Sign label</span>
            <input
              type="text"
              list={datalistId}
              value={label}
              onChange={(event) => setLabel(event.target.value)}
              placeholder="e.g. Hello, Thank you"
              maxLength={30}
              disabled={sessionActive}
              aria-describedby="label-help"
            />
            <datalist id={datalistId}>
              {libraryItems.map((item) => (
                <option key={item.label} value={item.label}>
                  {item.name}
                </option>
              ))}
            </datalist>
            <small id="label-help" className={labelValid ? 'field-help' : 'field-help error-text'}>
              {labelValid ? `Saved as: ${canonicalLabel}` : 'Use a word label or a number.'}
            </small>
          </label>

          <label className="field">
            <span>
              <UserRound size={14} /> Anonymous signer ID
            </span>
            <input
              type="text"
              value={signerId}
              onChange={(event) => setSignerId(event.target.value)}
              placeholder="signer-1"
              maxLength={64}
              disabled={sessionActive}
              aria-describedby="signer-help"
            />
            <small id="signer-help" className={!signerValid ? 'field-help error-text' : 'field-help'}>
              {signerValid ? 'Used only to split train/test data by signer.' : 'Use letters, digits, dot, dash or underscore.'}
            </small>
          </label>

          <label className="field">
            <span>Frames per sample</span>
            <input
              type="number"
              min="12"
              max="90"
              step="1"
              value={framesPerSample}
              onChange={(event) => setFramesPerSample(event.target.value)}
              disabled={sessionActive}
              aria-describedby="frames-help"
            />
            <small id="frames-help" className="field-help">
              Target {(clampedFrames / FPS).toFixed(1)} s at {FPS} fps · actual speed varies by device.
            </small>
          </label>

          <label className="field">
            <span>Samples this session</span>
            <input
              type="number"
              min="1"
              max="20"
              step="1"
              value={samplesThisSession}
              onChange={(event) => setSamplesThisSession(event.target.value)}
              disabled={sessionActive}
              aria-describedby="batch-help"
            />
            <small id="batch-help" className="field-help">
              Repeats recorded one after another ({clampedBatch} now).
            </small>
          </label>

          <label className="field">
            <span>Target samples per sign</span>
            <input
              type="number"
              min="3"
              max="50"
              step="1"
              value={targetSamples}
              onChange={(event) => setTargetSamples(event.target.value)}
              disabled={sessionActive}
              aria-describedby="target-help"
            />
            <small id="target-help" className="field-help">
              Progress goal shown below. Minimum to train is 3.
            </small>
          </label>
        </div>
      </section>

      <div className="training-layout">
        <section className="card camera-card" aria-labelledby="training-camera-title">
          <div className="card-head">
            <div className="card-title-group">
              <div className="icon-badge violet">
                <Hand size={20} />
              </div>
              <div>
                <h2 id="training-camera-title">Recording studio</h2>
                <p>Sign inside the frame during the countdown. Unusable samples are rejected by validation.</p>
              </div>
            </div>
            <span className={`badge ${pipeline.isStreaming ? 'badge-good' : 'badge-neutral'}`}>
              <span className="status-dot" /> {pipeline.isStreaming ? 'Camera live' : 'Camera off'}
            </span>
          </div>

          <CameraStage
            videoRef={videoRef}
            canvasRef={canvasRef}
            isStreaming={pipeline.isStreaming}
            isStarting={pipeline.isStarting}
            placeholderTitle="Camera is off"
            placeholderText="Press Start Camera or Start Recording. The browser asks for camera permission once."
            loadingText="Allow camera permission and loading hand, pose and face models..."
          >
            <div className="stage-top-row">
              <span className={`stage-chip ${pipeline.isStreaming ? 'live' : ''}`}>
                <span className="status-dot" /> {pipeline.isStreaming ? 'Live' : 'Off'}
              </span>
              {phase === 'recording' && (
                <span className="stage-chip recording">
                  <span className="rec-dot" /> REC {capturedCount}/{clampedFrames}
                </span>
              )}
              {phase === 'rest' && <span className="stage-chip">Rest</span>}
            </div>

            {countdown !== null && (
              <div className="countdown-overlay" aria-live="assertive">
                <span>{countdown}</span>
                <small>Get ready to sign</small>
              </div>
            )}

            {phase === 'recording' && (
              <div className="record-overlay" aria-live="polite">
                <span className="rec-dot large" />
                <div>
                  <strong>Recording</strong>
                  <small>
                    {capturedCount} / {clampedFrames} frames
                  </small>
                </div>
              </div>
            )}

            <div className="stage-bottom-row">
              {phase === 'rest' && <span className="stage-hint">Saved. Relax before the next repetition.</span>}
              {phase === 'idle' && pipeline.isStreaming && (
                <span className="stage-hint">
                  Sign: <strong>{labelValid ? formatLabel(canonicalLabel) : '—'}</strong>
                </span>
              )}
            </div>
          </CameraStage>

          {pipeline.error && (
            <div className="alert alert-error" role="alert">
              <AlertTriangle size={18} /> {pipeline.error}
            </div>
          )}
          {recordError && (
            <div className="alert alert-error" role="alert">
              <AlertTriangle size={18} /> {recordError}
            </div>
          )}

          <div className="camera-controls">
            {!pipeline.isStreaming ? (
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => pipeline.startCamera(settings.camera_device_id || undefined)}
                disabled={pipeline.isStarting || sessionActive}
              >
                {pipeline.isStarting ? <Loader2 size={17} className="spin" /> : <Camera size={17} />}
                {pipeline.isStarting ? 'Starting...' : 'Start Camera'}
              </button>
            ) : (
              <button
                type="button"
                className="btn btn-danger-soft"
                onClick={pipeline.stopCamera}
                disabled={sessionActive}
              >
                <CameraOff size={17} /> Stop Camera
              </button>
            )}

            {!sessionActive ? (
              <button
                type="button"
                className="btn btn-primary"
                onClick={handleStartSession}
                disabled={pipeline.isStarting || !labelValid || !signerValid}
              >
                <Circle size={15} fill="currentColor" /> Start Recording
              </button>
            ) : (
              <button type="button" className="btn btn-danger" onClick={handleStopSession}>
                <Square size={15} fill="currentColor" /> Stop Recording
              </button>
            )}
          </div>

          <div className="session-status" role="status" aria-live="polite">
            <div className="session-progress-row">
              <span className="mini-label">Session progress</span>
              <span>
                {sessionSaved} / {sessionTotal || clampedBatch} samples saved
              </span>
            </div>
            <div className="progress-track thin">
              <div
                className="progress-fill"
                style={{ width: `${Math.min(100, ((sessionTotal ? sessionSaved / sessionTotal : 0) * 100) || 0)}%` }}
              />
            </div>
            <p className="session-status-text">{statusText}</p>
            {notice && (
              <div className="inline-note">
                <CheckCircle2 size={15} /> {notice}
              </div>
            )}
          </div>
        </section>

        <section className="card dataset-progress-card" aria-labelledby="dataset-progress-title">
          <div className="card-head">
            <div className="card-title-group">
              <div className="icon-badge green">
                <Database size={20} />
              </div>
              <div>
                <h2 id="dataset-progress-title">Dataset progress</h2>
                <p>Counts come from saved .npz landmark files on the backend.</p>
              </div>
            </div>
          </div>

          <div className="mini-stats">
            <div className="mini-stat">
              <strong>{stats?.total_samples ?? '—'}</strong>
              <span>Total samples</span>
            </div>
            <div className="mini-stat">
              <strong>{stats?.num_labels ?? '—'}</strong>
              <span>Signs with data</span>
            </div>
            <div className="mini-stat">
              <strong>{stats?.num_signers ?? '—'}</strong>
              <span>Signers</span>
            </div>
            <div className="mini-stat">
              <strong>{stats ? readyForTraining ? 'Ready' : 'Not yet' : '—'}</strong>
              <span>Trainable now</span>
            </div>
          </div>

          {stats?.issues?.length > 0 && (
            <div className="inline-warning">
              <AlertTriangle size={15} />
              <span>{stats.issues.length} file(s) were skipped during validation. See backend logs or run inspect_dataset.</span>
            </div>
          )}

          <div className="class-progress-list" aria-label="Samples per sign">
            {progressRows.length === 0 && <p className="muted small">Sign library is loading...</p>}
            {progressRows.map((row) => {
              const percent = Math.min(100, Math.round((row.count / totalForTarget) * 100));
              const inModel = modelLabels.has(row.label);
              return (
                <div className={`class-progress-row ${row.label === canonicalLabel ? 'selected' : ''}`} key={row.key}>
                  <div className="class-progress-top">
                    <span className="class-progress-name">{row.name}</span>
                    <span className="class-progress-count">
                      {row.count} / {totalForTarget}
                    </span>
                    {inModel ? (
                      <span className="badge badge-good tiny">In model</span>
                    ) : row.count >= 3 ? (
                      <span className="badge badge-info tiny">Ready</span>
                    ) : (
                      <span className="badge badge-warning tiny">Need {Math.max(0, 3 - row.count)}</span>
                    )}
                  </div>
                  <div className="class-progress-track">
                    <div
                      className={`class-progress-fill ${row.count >= 3 ? 'ready' : ''}`}
                      style={{ width: `${percent}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <p className="muted small">
            Minimum to train: 2 signs with at least 3 samples each. With 3+ signers or sessions, the split is grouped to
            prevent data leakage.
          </p>
        </section>
      </div>

      <section className="card samples-card" aria-labelledby="samples-title">
        <div className="card-head">
          <div className="card-title-group">
            <div className="icon-badge pink">
              <Trash2 size={19} />
            </div>
            <div>
              <h2 id="samples-title">
                Saved samples {labelValid ? `for ${formatLabel(canonicalLabel)}` : ''}
              </h2>
              <p>Delete incorrect recordings. Each sample stores landmarks, duration, signer ID, timestamp and format version.</p>
            </div>
          </div>
          <span className="badge badge-neutral">{samples.length} listed</span>
        </div>

        {!labelValid ? (
          <div className="empty-state compact">
            <strong>Enter a valid sign label</strong>
            <p>Saved samples for that sign will be listed here.</p>
          </div>
        ) : samples.length === 0 ? (
          <div className="empty-state compact">
            <div className="empty-icon">
              <Hand size={24} />
            </div>
            <strong>No samples yet for {formatLabel(canonicalLabel)}</strong>
            <p>Press Start Recording above to capture the first sequence.</p>
          </div>
        ) : (
          <div className="table-wrap">
            {preview && <Preview key={preview.id} data={preview} close={()=>setPreview(null)}/>}
            <table className="data-table">
              <thead>
                <tr>
                  <th>Recorded</th>
                  <th>Signer</th>
                  <th>Frames</th>
                  <th>Duration</th>
                  <th>Format</th>
                  <th className="align-right">Action</th>
                </tr>
              </thead>
              <tbody>
                {samples.map((sample) => (
                  <tr key={sample.sample_id}>
                    <td>{formatTime(sample.timestamp)}</td>
                    <td>
                      <span className="table-user">
                        <UserRound size={14} /> {sample.signer_id}
                      </span>
                    </td>
                    <td>{sample.frames ?? sample.frame_count}</td>
                    <td>{((Number(sample.duration_ms) || 0) / 1000).toFixed(1)} s</td>
                    <td>
                      <span className="mono small">{sample.feature_version}</span>
                    </td>
                    <td className="align-right"><button className="btn btn-secondary btn-sm" onClick={()=>api.preview(sample.sample_id).then(d=>setPreview({...d,id:sample.sample_id})).catch(e=>setRecordError(e.message))}>Preview</button>
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm danger-text"
                        onClick={() => handleDeleteSample(sample.sample_id)}
                        disabled={deletingId === sample.sample_id || sessionActive}
                        aria-label={`Delete sample recorded ${formatTime(sample.timestamp)} by ${sample.signer_id}`}
                      >
                        {deletingId === sample.sample_id ? (
                          <Loader2 size={15} className="spin" />
                        ) : (
                          <Trash2 size={15} />
                        )}
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
