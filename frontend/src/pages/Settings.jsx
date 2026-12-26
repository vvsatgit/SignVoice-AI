import { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  Eye,
  Info,
  Languages,
  Loader2,
  Mic,
  Moon,
  Palette,
  RefreshCw,
  ShieldCheck,
  SlidersHorizontal,
  Square,
  Sun,
  Volume2,
} from 'lucide-react';
import PageHeader from '../components/PageHeader';
import { useApp } from '../context/AppContext';
import { listCameraDevices } from '../services/mediapipe';
import { languageName } from '../utils/format';

function Toggle({ checked, onChange, label, description, disabled = false }) {
  return (
    <div className="setting-row">
      <div className="setting-row-text">
        <strong>{label}</strong>
        {description && <p>{description}</p>}
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        aria-label={label}
        className={`switch ${checked ? 'on' : ''}`}
        onClick={() => onChange(!checked)}
        disabled={disabled}
      >
        <span className="switch-thumb" />
      </button>
    </div>
  );
}

function RangeField({ id, label, value, display, min, max, step, onChange, help, disabled = false }) {
  return (
    <div className="range-field">
      <div className="range-head">
        <label htmlFor={id}>{label}</label>
        <strong>{display}</strong>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        disabled={disabled}
        aria-describedby={help ? `${id}-help` : undefined}
      />
      {help && (
        <small id={`${id}-help`} className="field-help">
          {help}
        </small>
      )}
    </div>
  );
}

export default function Settings() {
  const {
    settings,
    updateSettings,
    voices,
    ttsSupported,
    tamilVoiceAvailable,
    speaking,
    speak,
    stopSpeaking,
    ttsNotice,
  } = useApp();
  const [cameras, setCameras] = useState([]);
  const [loadingCameras, setLoadingCameras] = useState(false);

  const refreshCameras = async () => {
    setLoadingCameras(true);
    const list = await listCameraDevices();
    setCameras(list);
    setLoadingCameras(false);
  };

  useEffect(() => {
    refreshCameras();
  }, []);

  const languageVoices = useMemo(() => {
    return voices.filter((voice) =>
      String(voice.lang || '').toLowerCase().replace('_', '-').startsWith(settings.language),
    );
  }, [voices, settings.language]);

  const selectedVoiceValue = languageVoices.some((voice) => voice.name === settings.voice)
    ? settings.voice
    : '';

  const sampleText =
    settings.language === 'ta'
      ? 'வணக்கம். இது சிக்ன்வாய்ஸ் குரல் சோதனை.'
      : 'Hello. This is a SignVoice AI voice test.';

  const handleLanguageChange = (event) => {
    const language = event.target.value;
    updateSettings({ language, voice: '' });
  };

  const cameraValue = settings.camera_device_id || '';
  const savedCameraUnavailable = cameraValue && !cameras.some((camera) => camera.deviceId === cameraValue);

  return (
    <div className="page-stack">
      <PageHeader
        eyebrow="Preferences"
        title="Settings"
        subtitle="Tune voice output, recognition sensitivity, camera and privacy. Changes are saved automatically and stored in the local SQLite database."
        actions={
          <span className="badge badge-good">
            <ShieldCheck size={14} /> Local settings
          </span>
        }
      />

      {!ttsSupported && (
        <div className="alert alert-warning" role="status">
          <AlertTriangle size={18} />
          <span>This browser does not support the Web Speech Synthesis API. Text output still works, but voice output is unavailable.</span>
        </div>
      )}
      {ttsNotice && (
        <div className="alert alert-warning" role="status">
          <AlertTriangle size={18} /> {ttsNotice}
        </div>
      )}

      <div className="settings-grid">
        <section className="card settings-card" aria-labelledby="settings-voice-title">
          <div className="card-head slim">
            <div className="card-title-group">
              <div className="icon-badge cyan">
                <Volume2 size={20} />
              </div>
              <div>
                <h2 id="settings-voice-title">Voice & speech</h2>
                <p>Uses your browser's built-in speech synthesis — no paid service.</p>
              </div>
            </div>
          </div>

          <div className="settings-body">
            <label className="field">
              <span>Voice for {languageName(settings.language)}</span>
              <select
                value={selectedVoiceValue}
                onChange={(event) => updateSettings({ voice: event.target.value })}
                disabled={!ttsSupported || voices.length === 0}
              >
                <option value="">Auto — best available {languageName(settings.language)} voice</option>
                {languageVoices.map((voice) => (
                  <option key={`${voice.name}-${voice.lang}`} value={voice.name}>
                    {voice.name} ({voice.lang})
                  </option>
                ))}
                {settings.voice && selectedVoiceValue === '' && (
                  <option value={settings.voice}>Saved voice (unavailable for this language)</option>
                )}
              </select>
              <small className="field-help">
                {voices.length === 0
                  ? 'No voices are loaded yet. Some browsers load them after the first interaction.'
                  : languageVoices.length > 0
                    ? `${languageVoices.length} ${languageName(settings.language)} voice${languageVoices.length === 1 ? '' : 's'} found on this device.`
                    : `No ${languageName(settings.language)} voice is installed on this device.`}
              </small>
            </label>

            <RangeField
              id="speech-rate"
              label="Speech rate"
              value={settings.speech_rate}
              display={`${Number(settings.speech_rate).toFixed(2)}×`}
              min={0.5}
              max={2}
              step={0.05}
              onChange={(value) => updateSettings({ speech_rate: value })}
              disabled={!ttsSupported}
              help="0.5× is slower, 1.0× is normal, 2.0× is fast."
            />

            <RangeField
              id="speech-volume"
              label="Volume"
              value={settings.volume}
              display={`${Math.round(Number(settings.volume) * 100)}%`}
              min={0}
              max={1}
              step={0.05}
              onChange={(value) => updateSettings({ volume: value })}
              disabled={!ttsSupported}
            />

            <Toggle
              checked={settings.auto_speak}
              onChange={(value) => updateSettings({ auto_speak: value })}
              label="Auto-speak completed sentences"
              description="When on, the finished sentence is spoken once. Individual signs are never spoken."
              disabled={!ttsSupported}
            />

            <div className="voice-test-row">
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => speak(sampleText, { language: settings.language })}
                disabled={!ttsSupported}
              >
                <Mic size={15} /> Test voice
              </button>
              {speaking && (
                <button type="button" className="btn btn-danger-soft btn-sm" onClick={stopSpeaking}>
                  <Square size={14} /> Stop speaking
                </button>
              )}
              <span className="muted small">Test text: “{sampleText}”</span>
            </div>

            {settings.language === 'ta' && !tamilVoiceAvailable && (
              <div className="inline-warning">
                <AlertTriangle size={15} />
                <span>
                  Tamil text is available. Install a Tamil voice in your operating system or browser to enable speech.
                </span>
              </div>
            )}
          </div>
        </section>

        <section className="card settings-card" aria-labelledby="settings-recognition-title">
          <div className="card-head slim">
            <div className="card-title-group">
              <div className="icon-badge violet">
                <SlidersHorizontal size={20} />
              </div>
              <div>
                <h2 id="settings-recognition-title">Recognition sensitivity</h2>
                <p>Applied live to the continuous sign recognizer.</p>
              </div>
            </div>
          </div>

          <div className="settings-body">
            <RangeField
              id="confidence-threshold"
              label="Confidence threshold"
              value={settings.confidence_threshold}
              display={`${Math.round(Number(settings.confidence_threshold) * 100)}%`}
              min={0.4}
              max={0.95}
              step={0.01}
              onChange={(value) => updateSettings({ confidence_threshold: value })}
              help="Predictions below this confidence are rejected as uncertain and never added to the sequence."
            />

            <RangeField
              id="sentence-pause"
              label="Sentence pause"
              value={settings.sentence_pause_seconds}
              display={`${Number(settings.sentence_pause_seconds).toFixed(2)} s`}
              min={1}
              max={6}
              step={0.25}
              onChange={(value) => updateSettings({ sentence_pause_seconds: value })}
              help="Idle time after the last sign before the sentence is completed automatically."
            />

            <RangeField
              id="min-stable"
              label="Minimum stable sign time"
              value={settings.min_stable_seconds}
              display={`${Number(settings.min_stable_seconds).toFixed(2)} s`}
              min={0.2}
              max={1.5}
              step={0.05}
              onChange={(value) => updateSettings({ min_stable_seconds: value })}
              help="How long a prediction must stay consistent before the sign is committed. Lower is faster but less stable."
            />

            <RangeField
              id="smoothing-window"
              label="Prediction smoothing window"
              value={settings.smoothing_window}
              display={`${settings.smoothing_window} predictions`}
              min={1}
              max={15}
              step={1}
              onChange={(value) => updateSettings({ smoothing_window: value })}
              help="Averages recent predictions to reduce flicker. Larger values react more slowly."
            />

            <div className="inline-note subtle">
              <Info size={15} />
              <span>
                A sign is added once when it is stable. Hold it without duplicates; repeat it after lowering your hands
                for about {Number(settings.release_seconds || 0.45).toFixed(2)} s or after signing another word.
              </span>
            </div>
          </div>
        </section>

        <section className="card settings-card" aria-labelledby="settings-camera-title">
          <div className="card-head slim">
            <div className="card-title-group">
              <div className="icon-badge green">
                <Camera size={20} />
              </div>
              <div>
                <h2 id="settings-camera-title">Camera & landmark overlay</h2>
                <p>One webcam stream is used at a time. The camera only starts when you press a start button.</p>
              </div>
            </div>
          </div>

          <div className="settings-body">
            <div className="field">
              <span>Preferred camera</span>
              <div className="inline-control-row">
                <select
                  value={cameraValue}
                  onChange={(event) => updateSettings({ camera_device_id: event.target.value })}
                  aria-label="Preferred camera"
                >
                  <option value="">Default camera</option>
                  {savedCameraUnavailable && (
                    <option value={cameraValue}>Saved camera (currently unavailable)</option>
                  )}
                  {cameras.map((camera) => (
                    <option key={camera.deviceId} value={camera.deviceId}>
                      {camera.label}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={refreshCameras}
                  disabled={loadingCameras}
                >
                  {loadingCameras ? <Loader2 size={15} className="spin" /> : <RefreshCw size={15} />}
                  Refresh
                </button>
              </div>
              <small className="field-help">
                {cameras.length === 0
                  ? 'No camera names are visible yet. Allow camera access on the Live Translator page, then refresh.'
                  : `${cameras.length} camera${cameras.length === 1 ? '' : 's'} detected.`}
              </small>
            </div>

            <div className="overlay-settings">
              <div className="mini-label">
                <Eye size={14} /> Show on the live preview
              </div>
              <Toggle
                checked={settings.show_hands}
                onChange={(value) => updateSettings({ show_hands: value })}
                label="Hand landmarks"
                description="Both hands, 21 points each, with finger connections."
              />
              <Toggle
                checked={settings.show_pose}
                onChange={(value) => updateSettings({ show_pose: value })}
                label="Body pose landmarks"
                description="Shoulders, elbows, wrists, hips and nose for upper-body posture."
              />
              <Toggle
                checked={settings.show_face}
                onChange={(value) => updateSettings({ show_face: value })}
                label="Facial landmarks"
                description="Selected forehead, eye, nose and mouth points. Expressions are not identified by name."
              />
            </div>
            <p className="muted small">
              Landmarks are always extracted for the model where supported. These switches only change what is drawn on
              the overlay.
            </p>
          </div>
        </section>

        <section className="card settings-card" aria-labelledby="settings-language-title">
          <div className="card-head slim">
            <div className="card-title-group">
              <div className="icon-badge pink">
                <Languages size={20} />
              </div>
              <div>
                <h2 id="settings-language-title">Language & appearance</h2>
                <p>Output language for sentences, saved history and speech.</p>
              </div>
            </div>
          </div>

          <div className="settings-body">
            <label className="field">
              <span>Output language</span>
              <select value={settings.language} onChange={handleLanguageChange}>
                <option value="en">English</option>
                <option value="ta">தமிழ் (Tamil)</option>
              </select>
              <small className="field-help">
                English uses the full rule set. Tamil uses deterministic templates for the starter vocabulary and falls
                back to literal word mapping. Validate grammar with fluent signers before real-world use.
              </small>
            </label>

            <div className="field">
              <span>
                <Palette size={14} /> Theme
              </span>
              <div className="theme-options" role="group" aria-label="Theme preference">
                <button
                  type="button"
                  className={`theme-option ${settings.theme !== 'light' ? 'active' : ''}`}
                  aria-pressed={settings.theme !== 'light'}
                  onClick={() => updateSettings({ theme: 'dark' })}
                >
                  <Moon size={17} />
                  <div>
                    <strong>Dark navy</strong>
                    <span>Default · cyan & violet accents</span>
                  </div>
                </button>
                <button
                  type="button"
                  className={`theme-option ${settings.theme === 'light' ? 'active' : ''}`}
                  aria-pressed={settings.theme === 'light'}
                  onClick={() => updateSettings({ theme: 'light' })}
                >
                  <Sun size={17} />
                  <div>
                    <strong>Light</strong>
                    <span>High-contrast daylight palette</span>
                  </div>
                </button>
              </div>
            </div>
          </div>
        </section>

        <section className="card settings-card settings-privacy" aria-labelledby="settings-privacy-title">
          <div className="card-head slim">
            <div className="card-title-group">
              <div className="icon-badge green">
                <ShieldCheck size={20} />
              </div>
              <div>
                <h2 id="settings-privacy-title">Privacy & data</h2>
                <p>What SignVoice AI stores, and what it never does.</p>
              </div>
            </div>
          </div>

          <div className="settings-body">
            <Toggle
              checked={settings.save_history}
              onChange={(value) => updateSettings({ save_history: value })}
              label="Save conversation history"
              description="Completed translations are saved to the local SQLite database. Turn this off to stop saving new sentences."
            />
            <ul className="privacy-list">
              <li>
                <strong>Camera:</strong> the webcam is opened only in your browser when you press Start Camera or Start
                Recording. Raw video is never uploaded or stored.
              </li>
              <li>
                <strong>Training data:</strong> only extracted landmark sequences (numbers), sign labels, anonymous signer
                IDs, durations and timestamps are saved under <code>backend/data/datasets</code>.
              </li>
              <li>
                <strong>History & settings:</strong> stored locally in <code>backend/data/signvoice.db</code>. You can
                delete individual records, clear all history, or export CSV from the Conversation History page.
              </li>
              <li>
                <strong>No identity recognition:</strong> the app does not identify people or faces. Face landmarks are
                used only as geometric features and for the optional overlay.
              </li>
              <li>
                <strong>No paid APIs:</strong> recognition, sentence generation and speech run locally with open-source
                libraries and your browser.
              </li>
            </ul>
          </div>
        </section>
      </div>
    </div>
  );
}
