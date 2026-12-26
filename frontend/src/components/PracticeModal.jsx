import { useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, Camera, CheckCircle2, Loader2, Target } from 'lucide-react';
import Modal from './Modal';
import CameraStage from './CameraStage';
import { useApp } from '../context/AppContext';
import useLandmarkPipeline from '../hooks/useLandmarkPipeline';
import useRecognitionSocket from '../hooks/useRecognitionSocket';
import { formatLabel, formatPercent } from '../utils/format';

function PracticeSession({ sign }) {
  const { settings, ttsNotice } = useApp();
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [prediction, setPrediction] = useState(null);
  const [streamError, setStreamError] = useState('');

  const ws = useRecognitionSocket({
    onPrediction: (update) => setPrediction(update),
  });

  const pipeline = useLandmarkPipeline({
    videoRef,
    canvasRef,
    onSample: (frame) => {
      ws.sendFrame(frame);
    },
    overlay: { hands: settings.show_hands, pose: settings.show_pose, face: settings.show_face },
  });

  useEffect(() => {
    pipeline.startCamera(settings.camera_device_id || undefined);
    return () => pipeline.stopCamera();
    // Start once when the practice dialog opens; camera switching is done from Settings.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (ws.connectionState !== 'open') return;
    ws.sendConfig({
      confidence_threshold: settings.confidence_threshold,
      sentence_pause_seconds: settings.sentence_pause_seconds,
      min_stable_seconds: settings.min_stable_seconds,
      release_seconds: settings.release_seconds,
      smoothing_window: settings.smoothing_window,
    });
  }, [
    ws.connectionState,
    ws.sendConfig,
    settings.confidence_threshold,
    settings.sentence_pause_seconds,
    settings.min_stable_seconds,
    settings.release_seconds,
    settings.smoothing_window,
  ]);

  const confidence = prediction?.confidence || 0;
  const predictedLabel = prediction?.prediction || null;
  const warmup = prediction ? prediction.buffer_fill < prediction.buffer_size : true;

  const feedback = useMemo(() => {
    if (ws.connectionState !== 'open') {
      return { tone: 'neutral', text: 'Connecting to the recognition service...' };
    }
    if (pipeline.error) return { tone: 'error', text: pipeline.error };
    if (!prediction) return { tone: 'neutral', text: 'Show your hand inside the frame to begin.' };
    if (!prediction.hands_detected) {
      return { tone: 'neutral', text: 'No hands detected. Keep your hands visible in the frame.' };
    }
    if (warmup) {
      return {
        tone: 'neutral',
        text: `Warming up the prediction window (${prediction.buffer_fill}/${prediction.buffer_size} frames). Hold your sign steady.`,
      };
    }
    if (prediction.unknown || !predictedLabel) {
      return { tone: 'warning', text: 'Not sure yet. Make the sign clearer and hold it steady.' };
    }
    if (predictedLabel === sign.label) {
      return {
        tone: 'good',
        text:
          prediction.active_sign === sign.label
            ? 'Recognized! The model committed this sign as a stable match.'
            : 'Match! Hold the sign steady for a stable recognition.',
      };
    }
    return {
      tone: 'warning',
      text: `Detected ${formatLabel(predictedLabel)}. Keep adjusting toward "${sign.name}".`,
    };
  }, [ws.connectionState, pipeline.error, prediction, predictedLabel, warmup, sign.label, sign.name]);

  return (
    <div className="practice-session">
      <CameraStage
        videoRef={videoRef}
        canvasRef={canvasRef}
        isStreaming={pipeline.isStreaming}
        isStarting={pipeline.isStarting}
        placeholderTitle="Camera is off"
        placeholderText="Allow camera access to practice this sign."
        loadingText="Starting camera and loading landmark models..."
        ariaLabel={`Practice camera preview for ${sign.name}`}
      >
        <div className="stage-top-row">
          <span className={`stage-chip ${pipeline.isStreaming ? 'live' : ''}`}>
            <span className="status-dot" /> {pipeline.isStreaming ? 'Camera live' : 'Camera off'}
          </span>
          <span className="stage-chip">
            <Target size={14} /> Target: {sign.name}
          </span>
        </div>
      </CameraStage>

      {pipeline.error && (
        <div className="alert alert-error" role="alert">
          <AlertTriangle size={18} />
          <span>{pipeline.error}</span>
        </div>
      )}

      <div className="practice-status-grid">
        <div className="practice-prediction">
          <span className="mini-label">Model prediction</span>
          <strong>{predictedLabel ? formatLabel(predictedLabel) : prediction?.buffer_fill < prediction?.buffer_size ? 'Warming up' : '—'}</strong>
          <div className="confidence-row">
            <div className="confidence-track">
              <div
                className={`confidence-fill ${confidence >= settings.confidence_threshold ? 'good' : 'low'}`}
                style={{ width: `${Math.max(0, Math.min(100, confidence * 100))}%` }}
              />
            </div>
            <span>{formatPercent(confidence)}</span>
          </div>
        </div>
        <div className={`practice-feedback ${feedback.tone}`} role="status" aria-live="polite">
          {feedback.tone === 'good' ? <CheckCircle2 size={19} /> : null}
          {feedback.tone === 'neutral' && (ws.connectionState !== 'open' || pipeline.isStarting) ? (
            <Loader2 size={19} className="spin" />
          ) : null}
          {feedback.tone === 'warning' || feedback.tone === 'error' ? <AlertTriangle size={19} /> : null}
          <span>{feedback.text}</span>
        </div>
      </div>

      {ws.error && ws.connectionState !== 'open' && (
        <div className="inline-warning">
          <AlertTriangle size={15} /> {ws.error}
        </div>
      )}
      {ttsNotice && (
        <div className="inline-warning">
          <AlertTriangle size={15} /> {ttsNotice}
        </div>
      )}
      <p className="muted small">
        Practice compares live predictions from the local model with the selected sign. Nothing from this session is
        saved to history.
      </p>
    </div>
  );
}

export default function PracticeModal({ sign, onClose }) {
  const { modelStatus } = useApp();
  const trained = Boolean(modelStatus?.trained && modelStatus.labels?.includes(sign?.label));

  return (
    <Modal
      open={Boolean(sign)}
      title={sign ? `Practice: ${sign.name}` : 'Practice'}
      subtitle="Sign in front of the camera and compare the model's real-time prediction with the target sign."
      onClose={onClose}
      size="lg"
    >
      {!sign ? null : trained ? (
        <PracticeSession sign={sign} />
      ) : (
        <div className="empty-state">
          <div className="empty-icon">
            <Camera size={26} />
          </div>
          <strong>This sign is not trained yet</strong>
          <p>
            {modelStatus?.trained
              ? `The current model does not include "${sign.name}". Collect samples for it on the Sign Training page and retrain the model.`
              : 'The model has not been trained yet. Collect landmark samples and train the model first, then come back to practice.'}
          </p>
        </div>
      )}
    </Modal>
  );
}
