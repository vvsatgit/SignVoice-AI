import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  AlertTriangle,
  BrainCircuit,
  Camera,
  CameraOff,
  CheckCircle2,
  Hand,
  Languages,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  Smile,
  Square,
  Trash2,
  Undo2,
  Video,
  Volume2,
  VolumeX,
  WifiOff,
} from 'lucide-react';
import PageHeader from '../components/PageHeader';
import CameraStage from '../components/CameraStage';
import { useApp } from '../context/AppContext';
import useLandmarkPipeline from '../hooks/useLandmarkPipeline';
import useRecognitionSocket from '../hooks/useRecognitionSocket';
import { api } from '../services/api';
import { formatLabel, formatPercent, languageName } from '../utils/format';

const LANGUAGE_OPTIONS = [
  { value: 'en', label: 'English' },
  { value: 'ta', label: 'தமிழ் (Tamil)' },
];

export default function LiveTranslator() {
  const {
    settings,
    updateSettings,
    modelStatus,
    refreshModelStatus,
    bootstrapping,
    ttsSupported,
    speaking,
    speak,
    stopSpeaking,
    ttsNotice,
    setTtsNotice,
    notify,
  } = useApp();

  const videoRef = useRef(null);
  const canvasRef = useRef(null);

  const [isTranslating, setIsTranslating] = useState(false);
  const [isPaused, setIsPaused] = useState(false);
  const [prediction, setPrediction] = useState(null);
  const [tokens, setTokens] = useState([]);
  const [sentenceTokens, setSentenceTokens] = useState([]);
  const [generatedSentence, setGeneratedSentence] = useState('');
  const sentenceConfidence = useRef(0);
  const [previousEdit,setPreviousEdit]=useState("");
  const [editedSentence, setEditedSentence] = useState('');
  const [sentenceRule, setSentenceRule] = useState('');
  const [currentHistoryId, setCurrentHistoryId] = useState(null);
  const [busyAction, setBusyAction] = useState('');
  const [actionError, setActionError] = useState('');
  const [notice, setNotice] = useState('');

  const settingsRef = useRef(settings);
  const isTranslatingRef = useRef(false);
  const isPausedRef = useRef(false);
  const tokensRef = useRef([]);
  const confidencesRef = useRef([]);
  const currentHistoryIdRef = useRef(null);
  const sentenceTokensRef = useRef([]);
  const finalizingRef = useRef(false);
  const [lastSpeech, setLastSpeech] = useState(null);
  const speakSentence = useCallback((text, options) => {
    if (speak(text, options)) setLastSpeech({ text, options });
  }, [speak]);

  useEffect(() => {
    settingsRef.current = settings;
  }, [settings]);

  useEffect(() => {
    isTranslatingRef.current = isTranslating;
  }, [isTranslating]);

  useEffect(() => {
    isPausedRef.current = isPaused;
  }, [isPaused]);

  // ----------------------------------------------------------- sentence output
  const generateAndStore = useCallback(
    async (sequenceTokens, confidence, { speakNow = false } = {}) => {
      const cleanTokens = [...sequenceTokens];
      if (cleanTokens.length === 0) return;
      const language = settingsRef.current.language || 'en';
      const result = await api.sentence(cleanTokens, language);

      sentenceConfidence.current = confidence;
      sentenceTokensRef.current = cleanTokens;
      setSentenceTokens(cleanTokens);
      setPreviousEdit("");
      setGeneratedSentence(result.sentence);
      setEditedSentence(result.sentence);
      setSentenceRule(result.rule);
      currentHistoryIdRef.current = null;
      setCurrentHistoryId(null);

      let savedId = null;
      if (settingsRef.current.save_history && result.sentence) {
        try {
          const saved = await api.addHistory({
            tokens: cleanTokens,
            generated_sentence: result.sentence,
            final_sentence: result.sentence,
            confidence: Math.max(0, Math.min(1, Number(confidence) || 0)),
            language,
          });
          savedId = saved.item.id;
          currentHistoryIdRef.current = savedId;
          setCurrentHistoryId(savedId);
        } catch (saveError) {
          setActionError(`Sentence generated, but history could not be saved: ${saveError.message}`);
        }
      }
      setNotice(
        savedId ? 'Sentence ready and saved to history.' : 'Sentence ready. Review it, then press Speak.',
      );
      if (speakNow) {
        speakSentence(result.sentence, { language });
      }
    },
    [speakSentence],
  );

  const handleCompletedSentence = useCallback(
    (completedTokens) => {
      if (finalizingRef.current) return;
      const sequence = Array.isArray(completedTokens) ? [...completedTokens] : [];
      if (sequence.length === 0) return;
      const confidences = confidencesRef.current.slice(0, sequence.length);
      const average = confidences.length
        ? confidences.reduce((sum, value) => sum + value, 0) / confidences.length
        : 0;
      tokensRef.current = [];
      confidencesRef.current = [];
      setTokens([]);
      setPrediction(null);
      generateAndStore(sequence, average, {
        speakNow: Boolean(settingsRef.current.auto_speak),
      }).catch((error) => {
        setActionError(error?.message || 'The sentence could not be generated.');
      });
    },
    [generateAndStore],
  );

  // -------------------------------------------------------------- WebSocket
  const handlePrediction = useCallback(
    (update) => {
      setPrediction(update);
      if (update.committed_token) {
        const serverTokens = Array.isArray(update.tokens)
          ? update.tokens
          : [...tokensRef.current, update.committed_token];
        confidencesRef.current = [...confidencesRef.current, Number(update.confidence) || 0].slice(
          0,
          Math.max(serverTokens.length, 0),
        );
        tokensRef.current = serverTokens;
        setTokens(serverTokens);
      } else if (!update.sentence_complete) {
        const serverTokens = Array.isArray(update.tokens) ? update.tokens : [];
        if (serverTokens.length !== tokensRef.current.length) {
          confidencesRef.current = confidencesRef.current.slice(0, serverTokens.length);
        }
        tokensRef.current = serverTokens;
        setTokens(serverTokens);
      }
      if (update.sentence_complete && Array.isArray(update.completed_tokens)) {
        handleCompletedSentence(update.completed_tokens);
      }
      if (update.model_error) {
        setActionError(update.model_error);
      }
    },
    [handleCompletedSentence],
  );

  const handleWsStatus = useCallback(
    (status) => {
      if (tokensRef.current.length > 0) {
        tokensRef.current = [];
        confidencesRef.current = [];
        setTokens([]);
        setPrediction(null);
        setNotice('Recognition connection ready. The live sign sequence starts fresh.');
      }
      if (status?.model_loaded) refreshModelStatus();
    },
    [refreshModelStatus],
  );

  const handleWsError = useCallback((message) => {
    if (message?.message) setActionError(message.message);
  }, []);

  const ws = useRecognitionSocket({
    onPrediction: handlePrediction,
    onStatus: handleWsStatus,
    onError: handleWsError,
  });

  const overlay = useMemo(
    () => ({ hands: settings.show_hands, pose: settings.show_pose, face: settings.show_face }),
    [settings.show_hands, settings.show_pose, settings.show_face],
  );

  const pipeline = useLandmarkPipeline({
    videoRef,
    canvasRef,
    overlay,
    onSample: (frame) => {
      if (isTranslatingRef.current && !isPausedRef.current) {
        ws.sendFrame(frame);
      }
    },
  });

  // Push recognition settings to the active session.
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

  // If the camera stops for any reason while translating, stop translation.
  useEffect(() => {
    if (!pipeline.isStreaming && !pipeline.isStarting && isTranslating) {
      isTranslatingRef.current = false;
      isPausedRef.current = false;
      setIsTranslating(false);
      setIsPaused(false);
      ws.reset();
      tokensRef.current = [];
      confidencesRef.current = [];
      setTokens([]);
      setPrediction(null);
      setNotice('Translation stopped because the camera is not active.');
    }
  }, [pipeline.isStreaming, pipeline.isStarting, isTranslating, ws.reset]);

  const modelReady = Boolean(modelStatus?.trained || ws.modelLoaded);

  // ---------------------------------------------------------------- controls
  const resetLiveSequence = useCallback(() => {
    ws.reset();
    tokensRef.current = [];
    confidencesRef.current = [];
    setTokens([]);
    setPrediction(null);
  }, [ws.reset]);

  const handleStartCamera = async () => {
    setActionError('');
    setNotice('');
    const ok = await pipeline.startCamera(settingsRef.current.camera_device_id || undefined);
    if (!ok) setNotice('');
  };

  const handleStopCamera = () => {
    pipeline.stopCamera();
    isTranslatingRef.current = false;
    isPausedRef.current = false;
    setIsTranslating(false);
    setIsPaused(false);
    resetLiveSequence();
    setNotice('Camera stopped. Start it again when you are ready.');
  };

  const handleStartTranslation = async () => {
    setActionError('');
    if (!modelReady) {
      setActionError('Model not trained. Collect landmarks and train the model on the Dashboard first.');
      return;
    }
    if (ws.connectionState !== 'open') {
      setActionError('The recognition backend is not connected yet. Wait for the connection and try again.');
      return;
    }
    if (!pipeline.isStreaming) {
      const ok = await pipeline.startCamera(settingsRef.current.camera_device_id || undefined);
      if (!ok) return;
    }
    isTranslatingRef.current = true;
    isPausedRef.current = false;
    setIsTranslating(true);
    setIsPaused(false);
    ws.sendConfig({
      confidence_threshold: settingsRef.current.confidence_threshold,
      sentence_pause_seconds: settingsRef.current.sentence_pause_seconds,
      min_stable_seconds: settingsRef.current.min_stable_seconds,
      release_seconds: settingsRef.current.release_seconds,
      smoothing_window: settingsRef.current.smoothing_window,
    });
    setNotice('Translation started. Sign each word, hold it briefly, then lower your hands to complete a sentence.');
  };

  const handleTogglePause = () => {
    const next = !isPausedRef.current;
    isPausedRef.current = next;
    setIsPaused(next);
    setPrediction(null);
    setNotice(next ? 'Translation paused. Press Resume Translation to continue.' : 'Translation resumed.');
  };

  const handleClear = () => {
    resetLiveSequence();
    sentenceTokensRef.current = [];
    currentHistoryIdRef.current = null;
    setSentenceTokens([]);
    setGeneratedSentence('');
    setEditedSentence('');
    setSentenceRule('');
    setCurrentHistoryId(null);
    setActionError('');
    setNotice('Cleared. Start signing for a new sentence.');
    setLastSpeech(null);
    setPreviousEdit("");
    if (ttsSupported) stopSpeaking();
    setTtsNotice('');
  };

  const handleUndo = () => {
    if (tokensRef.current.length === 0) return;
    ws.undo();
    const nextTokens = tokensRef.current.slice(0, -1);
    confidencesRef.current = confidencesRef.current.slice(0, nextTokens.length);
    tokensRef.current = nextTokens;
    setTokens(nextTokens);
    setNotice(
      nextTokens.length ? `Removed the last sign. ${nextTokens.length} sign(s) remain.` : 'Removed the last sign. Sequence is empty.',
    );
  };

  const finalizeLive = async (forceSpeak) => {
    const liveTokens = [...tokensRef.current];
    if (liveTokens.length === 0) return;
    finalizingRef.current = true;
    setBusyAction(forceSpeak ? 'confirm' : 'finish');
    setActionError('');
    ws.reset();
    const confidences = confidencesRef.current.slice(0, liveTokens.length);
    const average = confidences.length
      ? confidences.reduce((sum, value) => sum + value, 0) / confidences.length
      : 0;
    tokensRef.current = [];
    confidencesRef.current = [];
    setTokens([]);
    setPrediction(null);
    try {
      await generateAndStore(liveTokens, average, {
        speakNow: Boolean(forceSpeak || settingsRef.current.auto_speak),
      });
    } catch (error) {
      setActionError(error?.message || 'The sentence could not be generated.');
    } finally {
      finalizingRef.current = false;
      setBusyAction('');
    }
  };

  const handleSpeakEdited = async () => {
    const sentence = editedSentence.trim();
    if (!sentence) return;
    setActionError('');
    setBusyAction('speak');
    try {
      const id = currentHistoryIdRef.current;
      if (id && settingsRef.current.save_history) {
        try {
          const updated = await api.updateHistory(id, {
            final_sentence: sentence,
            language: settingsRef.current.language || 'en',
          });
          if (updated?.item) setCurrentHistoryId(updated.item.id);
        } catch (updateError) {
          setActionError(`The sentence is spoken, but history could not be updated: ${updateError.message}`);
        }
      }
      speakSentence(sentence, { language: settingsRef.current.language || 'en' });
    } finally {
      setBusyAction('');
    }
  };

  const handleConfirmAndSpeak = async () => {
    if (tokensRef.current.length > 0) {
      await finalizeLive(true);
    } else {
      await handleSpeakEdited();
    }
  };

  const handleLanguageChange = async (event) => {
    const language = event.target.value;
    settingsRef.current = { ...settingsRef.current, language };
    updateSettings({ language });
    setActionError('');
    if (sentenceTokensRef.current.length > 0 && tokensRef.current.length === 0) {
      try {
        const result = await api.sentence(sentenceTokensRef.current, language);
        setGeneratedSentence(result.sentence);
        setEditedSentence(result.sentence);
        setSentenceRule(result.rule);
        setNotice(`Finished sentence switched to ${languageName(language)}.`);
        const id = currentHistoryIdRef.current;
        if (id && settingsRef.current.save_history) {
          await api.updateHistory(id, { final_sentence: result.sentence, language });
        }
      } catch (error) {
        setActionError(error?.message || 'The sentence language could not be changed.');
      }
    } else if (tokensRef.current.length > 0) {
      setNotice(`Output language set to ${languageName(language)}. The sentence uses it when finished.`);
    }
  };

  const handleCameraChange = async (event) => {
    const deviceId = event.target.value;
    settingsRef.current = { ...settingsRef.current, camera_device_id: deviceId };
    updateSettings({ camera_device_id: deviceId });
    setActionError('');
    if (pipeline.isStreaming || isTranslatingRef.current) {
      isTranslatingRef.current = false;
      isPausedRef.current = false;
      setIsTranslating(false);
      setIsPaused(false);
      resetLiveSequence();
      const ok = await pipeline.startCamera(deviceId || undefined);
      if (ok) setNotice('Camera switched. Press Start Translation when ready.');
    }
  };

  // --------------------------------------------------------------- derived UI
  const liveCount = tokens.length;
  const displayTokens = liveCount > 0 ? tokens : sentenceTokens;
  const displayIsLive = liveCount > 0;
  const currentConfidence = prediction?.confidence || 0;
  const confidentLabel = prediction?.prediction || null;
  const warmup = prediction ? prediction.buffer_fill < prediction.buffer_size : false;
  const handsDetected = prediction?.hands_detected;

  let currentSignText = '—';
  let currentSignHint = 'Start the camera and translation to see live signs.';
  if (isTranslating && isPaused) {
    currentSignText = 'Paused';
    currentSignHint = 'Frames are not being analyzed while paused.';
  } else if (isTranslating) {
    if (!prediction) {
      currentSignText = 'Listening...';
      currentSignHint = 'Show your hands inside the frame.';
    } else if (!handsDetected) {
      currentSignText = 'No hands';
      currentSignHint = 'Keep your hands visible and well lit.';
    } else if (warmup) {
      currentSignText = 'Capturing motion';
      currentSignHint = `Finish your sign, then lower both hands (${prediction.buffer_fill}/${prediction.buffer_size} frames).`;
    } else if (confidentLabel) {
      currentSignText = formatLabel(confidentLabel);
      currentSignHint =
        prediction.active_sign === confidentLabel
          ? 'Stable sign recognized. Holding it will not add it twice.'
          : 'Complete the sign and lower your hands for a short pause.';
    } else if (prediction.unknown) {
      currentSignText = 'Unknown gesture';
      currentSignHint = 'Low confidence. Adjust your hand shape or position.';
    } else {
      currentSignText = 'Listening...';
      currentSignHint = 'Waiting for a stable sign.';
    }
  }

  const hasLiveTokens = tokens.length > 0;
  const hasSentence = editedSentence.trim().length > 0;
  const cameraValue = settings.camera_device_id || '';
  const savedCameraUnavailable =
    cameraValue && !pipeline.devices.some((device) => device.deviceId === cameraValue);

  return (
    <div className="page-stack">
      <PageHeader
        eyebrow="Real-time translation"
        title="Live Translator"
        subtitle="Sign naturally in front of the webcam. Each stable sign becomes a token; a short pause finishes the sentence."
        actions={
          <div className="header-controls">
            <label className="select-with-icon" aria-label="Output language">
              <Languages size={17} />
              <select value={settings.language} onChange={handleLanguageChange}>
                {LANGUAGE_OPTIONS.map((option) => (
                  <option key={option.value} value={option.value}>
                    {option.label}
                  </option>
                ))}
              </select>
            </label>
            <label className="switch-label">
              <span>Auto-speak</span>
              <button
                type="button"
                role="switch"
                aria-checked={settings.auto_speak}
                className={`switch ${settings.auto_speak ? 'on' : ''}`}
                onClick={() => updateSettings({ auto_speak: !settings.auto_speak })}
                aria-label="Toggle automatic speech output"
              >
                <span className="switch-thumb" />
              </button>
            </label>
          </div>
        }
      />

      {bootstrapping && !modelStatus && (
        <div className="alert alert-info">
          <Loader2 size={18} className="spin" /> Checking the local model and backend...
        </div>
      )}

      {modelStatus && !modelStatus.trained && (
        <div className="alert alert-warning" role="status">
          <AlertTriangle size={18} />
          <span>
            <strong>Model not trained.</strong> Live recognition needs a trained model. Collect samples on the{' '}
            <Link to="/training" className="text-link">Sign Training</Link> page and press <strong>Train model</strong> on
            the <Link to="/" className="text-link">Dashboard</Link>.
          </span>
        </div>
      )}

      {ws.connectionState !== 'open' && (
        <div className="alert alert-info" role="status">
          {ws.connectionState === 'connecting' ? <Loader2 size={18} className="spin" /> : <WifiOff size={18} />}
          <span>
            {ws.connectionState === 'connecting'
              ? 'Connecting to the recognition service...'
              : 'Recognition service disconnected. Reconnecting automatically...'}
          </span>
        </div>
      )}

      {pipeline.error && (
        <div className="alert alert-error" role="alert">
          <AlertTriangle size={18} />
          <span>{pipeline.error}</span>
        </div>
      )}

      {actionError && (
        <div className="alert alert-error" role="alert">
          <AlertTriangle size={18} />
          <span>{actionError}</span>
        </div>
      )}

      {ttsNotice && (
        <div className="alert alert-warning" role="status">
          <AlertTriangle size={18} />
          <span>{ttsNotice}</span>
        </div>
      )}

      <div className="translator-layout">
        <section className="card camera-card" aria-labelledby="camera-title">
          <div className="card-head">
            <div className="card-title-group">
              <div className="icon-badge cyan">
                <Camera size={20} />
              </div>
              <div>
                <h2 id="camera-title">Webcam & landmarks</h2>
                <p>Hands (21 points each), upper-body pose and optional face landmarks.</p>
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
            placeholderText="Press Start Camera to grant access and load the landmark models."
            loadingText="Allow camera permission and loading hand, pose and face models..."
          >
            <div className="stage-top-row">
              <div className="stage-chip-row">
                <span className={`stage-chip ${pipeline.isStreaming ? 'live' : ''}`}>
                  <span className="status-dot" /> {pipeline.isStreaming ? 'Live' : 'Off'}
                </span>
                {isTranslating && (
                  <span className={`stage-chip ${isPaused ? 'paused' : 'translating'}`}>
                    {isPaused ? <Pause size={13} /> : <span className="rec-dot" />}
                    {isPaused ? 'Paused' : 'Translating'}
                  </span>
                )}
              </div>
              <div className="stage-chip-row">
                <span className={`stage-chip ${modelReady ? 'model-ok' : ''}`}>
                  <BrainCircuit size={14} /> {modelReady ? 'AI ready' : 'Model not trained'}
                </span>
                {prediction && (
                  <span className="stage-chip">
                    <Hand size={14} /> {prediction.hand_count || 0}/2 hands
                  </span>
                )}
              </div>
            </div>
            <div className="stage-bottom-row">
              {isTranslating && !isPaused && !prediction && (
                <span className="stage-hint">Show your hands and hold each sign inside the frame.</span>
              )}
              {isPaused && <span className="stage-hint">Translation paused — resume when ready.</span>}
              {!isTranslating && pipeline.isStreaming && (
                <span className="stage-hint">Camera ready. Press Start Translation.</span>
              )}
            </div>
          </CameraStage>

          <div className="camera-controls">
            {!pipeline.isStreaming ? (
              <button
                type="button"
                className="btn btn-secondary"
                onClick={handleStartCamera}
                disabled={pipeline.isStarting}
              >
                {pipeline.isStarting ? <Loader2 size={17} className="spin" /> : <Camera size={17} />}
                {pipeline.isStarting ? 'Starting...' : 'Start Camera'}
              </button>
            ) : (
              <button type="button" className="btn btn-danger-soft" onClick={handleStopCamera}>
                <CameraOff size={17} /> Stop Camera
              </button>
            )}
            {!isTranslating ? (
              <button
                type="button"
                className="btn btn-primary"
                onClick={handleStartTranslation}
                disabled={pipeline.isStarting || !modelReady || ws.connectionState !== 'open'}
                title={!modelReady ? 'Train a model first' : undefined}
              >
                <Play size={17} /> Start Translation
              </button>
            ) : (
              <button
                type="button"
                className={`btn ${isPaused ? 'btn-primary' : 'btn-secondary'}`}
                onClick={handleTogglePause}
              >
                {isPaused ? <Play size={17} /> : <Pause size={17} />}
                {isPaused ? 'Resume Translation' : 'Pause Translation'}
              </button>
            )}
          </div>

          <div className="camera-options">
            <label className="field">
              <span>Camera</span>
              <select value={cameraValue} onChange={handleCameraChange} aria-label="Select camera">
                <option value="">Default camera</option>
                {savedCameraUnavailable && (
                  <option value={cameraValue}>Saved camera (currently unavailable)</option>
                )}
                {pipeline.devices.map((device) => (
                  <option key={device.deviceId} value={device.deviceId}>
                    {device.label}
                  </option>
                ))}
              </select>
            </label>
            <div className="overlay-toggles" role="group" aria-label="Landmark overlay layers">
              <span className="mini-label">Overlay</span>
              <button
                type="button"
                className={`overlay-chip ${settings.show_hands ? 'active' : ''}`}
                aria-pressed={settings.show_hands}
                onClick={() => updateSettings({ show_hands: !settings.show_hands })}
              >
                <Hand size={15} /> Hands
              </button>
              <button
                type="button"
                className={`overlay-chip ${settings.show_pose ? 'active' : ''}`}
                aria-pressed={settings.show_pose}
                onClick={() => updateSettings({ show_pose: !settings.show_pose })}
              >
                <Activity size={15} /> Body
              </button>
              <button
                type="button"
                className={`overlay-chip ${settings.show_face ? 'active' : ''}`}
                aria-pressed={settings.show_face}
                onClick={() => updateSettings({ show_face: !settings.show_face })}
              >
                <Smile size={15} /> Face
              </button>
            </div>
          </div>
        </section>

        <div className="translator-side">
          <section className="card current-sign-card" aria-labelledby="current-sign-title">
            <div className="card-head slim">
              <div className="card-title-group">
                <div className="icon-badge violet">
                  <BrainCircuit size={19} />
                </div>
                <div>
                  <h2 id="current-sign-title">Current recognized sign</h2>
                  <p>Live prediction from the local LSTM model.</p>
                </div>
              </div>
            </div>

            <div className="current-sign-body">
              <div
                className={`confidence-ring ${currentConfidence >= settings.confidence_threshold ? 'good' : currentConfidence > 0 ? 'low' : ''}`}
                style={{ '--value': Math.round(currentConfidence * 100) }}
                role="img"
                aria-label={`Prediction confidence ${formatPercent(currentConfidence)}`}
              >
                <div className="confidence-ring-inner">
                  <strong>{Math.round(currentConfidence * 100)}%</strong>
                  <span>confidence</span>
                </div>
              </div>
              <div className="current-sign-copy" aria-live="polite">
                <strong className="current-sign-name">{currentSignText}</strong>
                <span className="current-sign-hint">{currentSignHint}</span>
                {prediction?.top_label && !prediction?.confident && (
                  <span className="uncertain-note">Uncertain — not added to the sequence.</span>
                )}
              </div>
            </div>
          </section>

          <section className="card sequence-card" aria-labelledby="sequence-title">
            <div className="card-head slim">
              <div className="card-title-group">
                <div className="icon-badge cyan">
                  <Hand size={19} />
                </div>
                <div>
                  <h2 id="sequence-title">Recognized sign sequence</h2>
                  <p>{displayIsLive ? 'Current sentence being signed.' : 'Last finished or current sequence.'}</p>
                </div>
              </div>
              <span className={`badge ${displayIsLive ? 'badge-info' : 'badge-neutral'}`}>
                {displayTokens.length} sign{displayTokens.length === 1 ? '' : 's'}
              </span>
            </div>

            {displayTokens.length === 0 ? (
              <p className="sequence-empty">
                No signs yet. Recognized words appear here in order — for example <strong>I → Water → Need</strong>.
              </p>
            ) : (
              <div className="token-sequence" aria-label="Recognized sign tokens in order">
                {displayTokens.map((token, index) => (
                  <span className="token-pill" key={`${token}-${index}`}>
                    <span className="token-index">{index + 1}</span>
                    {formatLabel(token)}
                  </span>
                ))}
              </div>
            )}

            <div className="sequence-actions">
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={handleUndo}
                disabled={!hasLiveTokens || busyAction !== ''}
              >
                <Undo2 size={15} /> Undo last sign
              </button>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={handleClear}
                disabled={!hasLiveTokens && !hasSentence && !generatedSentence}
              >
                <Trash2 size={15} /> Clear
              </button>
            </div>
          </section>
        </div>
      </div>

      <section className="card sentence-card" aria-labelledby="sentence-title">
        <div className="card-head">
          <div className="card-title-group">
            <div className="icon-badge pink">
              <Languages size={20} />
            </div>
            <div>
              <h2 id="sentence-title">Generated sentence</h2>
              <p>
                Built by local grammar rules from your signs. Review or edit it before speaking.
                {sentenceRule ? ` Rule: ${sentenceRule.replaceAll('_', ' ')}.` : ''}
              </p>
            </div>
          </div>
          <span className={`badge ${settings.auto_speak ? 'badge-info' : 'badge-neutral'}`}>
            {settings.auto_speak ? 'Auto-speak on' : 'Auto-speak off'}
          </span>
        </div>

        <label className="sr-only" htmlFor="sentence-editor">
          Generated sentence (editable)
        </label>
        <textarea
          id="sentence-editor"
          className="sentence-editor"
          value={editedSentence}
          onChange={(event) => {setPreviousEdit(editedSentence);setEditedSentence(event.target.value)}}
          placeholder="Type to add words or edit a completed sentence."
          rows={3}
          maxLength={1000}
          
          aria-describedby="sentence-help"
        />
        <div className="sentence-meta" id="sentence-help">
          <span>
            {generatedSentence && editedSentence !== generatedSentence
              ? 'Edited — the edited sentence will be spoken and saved.'
              : 'You can edit the sentence above. Nothing is spoken for individual signs.'}
          </span>
          <span className="char-count">{editedSentence.length}/1000</span>
        </div>

        {notice && (
          <div className="inline-note" role="status" aria-live="polite">
            <CheckCircle2 size={15} /> {notice}
          </div>
        )}

        {sentenceTokens.length>0 && <p>Original signs · {sentenceTokens.join(" → ")}</p>}
{settings.language==="ta" && <small>Only mapped words are translated into Tamil. Review any untranslated labels.</small>}
<div className="sentence-actions">
          <button className="btn btn-secondary" onClick={()=>{const el=document.getElementById("sentence-editor");el.focus();el.setSelectionRange(el.value.length,el.value.length)}}>Add word</button>
<button className="btn btn-secondary" disabled={!hasSentence} onClick={()=>{setPreviousEdit(editedSentence);setEditedSentence(editedSentence.trim().split(/\s+/).slice(0,-1).join(" "));}}>Remove word</button>
<button className="btn btn-secondary" disabled={!previousEdit && !generatedSentence} onClick={()=>setEditedSentence(previousEdit||generatedSentence)}>Undo edit</button>
<button className="btn btn-secondary" disabled={!hasSentence} onClick={()=>navigator.clipboard.writeText(editedSentence).then(()=>setNotice("Copied.")).catch(()=>setActionError("Clipboard unavailable."))}>Copy</button>
<button className="btn btn-secondary" disabled={!hasSentence || !sentenceTokens.length} onClick={async()=>{try{const body={final_sentence:editedSentence,language:settings.language};const res=currentHistoryIdRef.current?await api.updateHistory(currentHistoryIdRef.current,body):await api.addHistory({...body,tokens:sentenceTokens,generated_sentence:generatedSentence,confidence:sentenceConfidence.current});currentHistoryIdRef.current=res.item.id;setCurrentHistoryId(res.item.id);setNotice("Saved to history.");}catch(e){setActionError(e.message)}}}>Save sentence</button>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => finalizeLive(false)}
            disabled={!hasLiveTokens || busyAction !== ''}
          >
            {busyAction === 'finish' ? <Loader2 size={17} className="spin" /> : <CheckCircle2 size={17} />}
            Finish Sentence
          </button>
          <button
            type="button"
            className="btn btn-primary"
            onClick={handleConfirmAndSpeak}
            disabled={(!hasLiveTokens && !hasSentence) || busyAction !== '' || !ttsSupported}
            title={!ttsSupported ? 'Speech synthesis is not supported in this browser.' : undefined}
          >
            {busyAction === 'confirm' || busyAction === 'speak' ? (
              <Loader2 size={17} className="spin" />
            ) : (
              <Volume2 size={17} />
            )}
            Confirm & Speak
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={handleSpeakEdited}
            disabled={!hasSentence || busyAction !== '' || !ttsSupported}
          >
            <Volume2 size={17} /> Speak
          </button>
          <button type="button" className="btn btn-secondary" disabled={!lastSpeech || !ttsSupported}
            onClick={() => speak(lastSpeech.text, lastSpeech.options)}>
            <RotateCcw size={16} /> Repeat
          </button>
          <button type="button" className="btn btn-danger-soft" disabled={!speaking} onClick={stopSpeaking}>
            <Square size={15} /> Stop Speaking
          </button>
          {!ttsSupported && (
            <span className="muted small">
              <VolumeX size={15} /> Speech synthesis is not supported by this browser.
            </span>
          )}
        </div>

        {hasSentence && currentHistoryId && (
          <p className="muted small sentence-saved-note">
            <CheckCircle2 size={14} /> Saved to conversation history as record #{currentHistoryId}.
            {!settings.save_history ? ' Saving history is now disabled; this record will not be changed further.' : ''}
          </p>
        )}
      </section>

      <section className="card howto-card" aria-labelledby="howto-title">
        <div className="card-title-group">
          <div className="icon-badge green">
            <Video size={19} />
          </div>
          <div>
            <h2 id="howto-title">How continuous recognition works</h2>
            <p>Isolated signs are recognized over a rolling window and joined into sentence-like sequences.</p>
          </div>
        </div>
        <div className="howto-steps">
          <div>
            <span>1</span>
            <strong>Start camera & translation</strong>
            <p>Keep your hands, shoulders and face in view. The overlay shows what MediaPipe detects.</p>
          </div>
          <div>
            <span>2</span>
            <strong>Sign each word and hold</strong>
            <p>A sign is added once when it stays confident for the minimum stable time. Holding it does not repeat it.</p>
          </div>
          <div>
            <span>3</span>
            <strong>Pause or switch signs</strong>
            <p>Move to the next sign directly, or lower your hands briefly before repeating the same sign.</p>
          </div>
          <div>
            <span>4</span>
            <strong>Finish the sentence</strong>
            <p>Stay idle for the sentence pause. The sentence is built, saved (if enabled) and spoken when auto-speak is on.</p>
          </div>
        </div>
      </section>
    </div>
  );
}
