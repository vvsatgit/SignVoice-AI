import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { api } from '../services/api';

export const DEFAULT_SETTINGS = {
  voice: '',
  speech_rate: 1.0,
  volume: 1.0,
  auto_speak: false,
  confidence_threshold: 0.7,
  camera_device_id: '',
  show_hands: true,
  show_pose: true,
  show_face: false,
  language: 'en',
  theme: 'dark',
  save_history: true,
  sentence_pause_seconds: 2.0,
  min_stable_seconds: 0.45,
  release_seconds: 0.45,
  smoothing_window: 5,
};

const STORAGE_KEY = 'signvoice-settings-v1';
const AppContext = createContext(null);

function readCachedSettings() {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_SETTINGS };
    return { ...DEFAULT_SETTINGS, ...JSON.parse(raw) };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

export function AppProvider({ children }) {
  const [settings, setSettings] = useState(readCachedSettings);
  const [settingsLoaded, setSettingsLoaded] = useState(false);
  const [modelStatus, setModelStatus] = useState(null);
  const [health, setHealth] = useState(null);
  const [backendOnline, setBackendOnline] = useState(null);
  const [backendError, setBackendError] = useState('');
  const [bootstrapping, setBootstrapping] = useState(true);
  const [voices, setVoices] = useState([]);
  const [speaking, setSpeaking] = useState(false);
  const [ttsNotice, setTtsNotice] = useState('');
  const [toast, setToast] = useState(null);

  const settingsRef = useRef(settings);
  const pendingSettingsRef = useRef({});
  const saveTimerRef = useRef(null);
  const toastTimerRef = useRef(null);

  const ttsSupported =
    typeof window !== 'undefined' &&
    'speechSynthesis' in window &&
    typeof window.SpeechSynthesisUtterance !== 'undefined';

  useEffect(() => {
    settingsRef.current = settings;
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
    } catch {
      // Local cache is optional.
    }
  }, [settings]);

  useEffect(() => {
    document.documentElement.dataset.theme = settings.theme === 'light' ? 'light' : 'dark';
  }, [settings.theme]);

  // ------------------------------------------------------------- voices / TTS
  useEffect(() => {
    if (!ttsSupported) return undefined;
    const synth = window.speechSynthesis;
    const loadVoices = () => setVoices(synth.getVoices() || []);
    loadVoices();
    synth.addEventListener?.('voiceschanged', loadVoices);
    const retry = setTimeout(loadVoices, 600);
    return () => {
      clearTimeout(retry);
      synth.removeEventListener?.('voiceschanged', loadVoices);
    };
  }, [ttsSupported]);

  const notify = useCallback((message, type = 'info') => {
    setToast({ id: Date.now(), message, type });
    clearTimeout(toastTimerRef.current);
    toastTimerRef.current = setTimeout(() => setToast(null), 4500);
  }, []);

  const dismissToast = useCallback(() => setToast(null), []);

  const refreshModelStatus = useCallback(async () => {
    try {
      const status = await api.modelStatus();
      setModelStatus(status);
      return status;
    } catch {
      return null;
    }
  }, []);

  const bootstrap = useCallback(async () => {
    setBootstrapping(true);
    setBackendError('');
    try {
      const [healthData, statusData, serverSettings] = await Promise.all([
        api.health(),
        api.modelStatus(),
        api.settings(),
      ]);
      setHealth(healthData);
      setModelStatus(statusData);
      setSettings((previous) => ({ ...DEFAULT_SETTINGS, ...previous, ...serverSettings }));
      setBackendOnline(true);
      setBackendError('');
    } catch (error) {
      setBackendOnline(false);
      setBackendError(error?.message || 'Cannot reach the backend.');
    } finally {
      setSettingsLoaded(true);
      setBootstrapping(false);
    }
  }, []);

  useEffect(() => {
    bootstrap();
  }, [bootstrap]);

  // Periodic health/model refresh so a model trained in another tab appears here.
  useEffect(() => {
    let cancelled = false;
    const timer = setInterval(async () => {
      try {
        const [healthData, statusData] = await Promise.all([api.health(), api.modelStatus()]);
        if (cancelled) return;
        setHealth(healthData);
        setModelStatus(statusData);
        setBackendOnline(true);
        setBackendError('');
      } catch (error) {
        if (cancelled) return;
        setBackendOnline(false);
        setBackendError(error?.message || 'Cannot reach the backend.');
      }
    }, 15000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, []);

  const updateSettings = useCallback(
    (patch) => {
      setSettings((previous) => ({ ...previous, ...patch }));
      pendingSettingsRef.current = { ...pendingSettingsRef.current, ...patch };
      clearTimeout(saveTimerRef.current);
      saveTimerRef.current = setTimeout(async () => {
        const payload = pendingSettingsRef.current;
        pendingSettingsRef.current = {};
        if (Object.keys(payload).length === 0) return;
        try {
          await api.updateSettings(payload);
        } catch (error) {
          notify(`Settings were kept on this device, but could not be saved to the backend: ${error.message}`, 'warning');
        }
      }, 300);
    },
    [notify],
  );

  useEffect(
    () => () => {
      clearTimeout(saveTimerRef.current);
      clearTimeout(toastTimerRef.current);
    },
    [],
  );

  const speak = useCallback(
    (text, overrides = {}) => {
      const clean = (text || '').trim();
      if (!clean) {
        notify('There is no sentence to speak.', 'info');
        return false;
      }
      if (!ttsSupported) {
        setTtsNotice('Speech output is not supported by this browser.');
        return false;
      }
      const synth = window.speechSynthesis;
      const current = settingsRef.current;
      const language = overrides.language || current.language || 'en';
      const liveVoices = synth.getVoices?.() || [];
      if (liveVoices.length) {
        const latest = liveVoices;
        if (latest.length !== voices.length) setVoices(latest);
      }
      const allVoices = liveVoices.length ? liveVoices : voices;
      const locale = language === 'ta' ? 'ta-IN' : 'en-IN';
      const matchesLanguage = (voice) => String(voice.lang || '').toLowerCase().replace('_', '-').startsWith(language);
      const languageVoices = allVoices.filter(matchesLanguage);
      let selected = null;
      if (overrides.voiceName) {
        selected = languageVoices.find((voice) => voice.name === overrides.voiceName) || null;
      }
      if (!selected && current.voice) {
        selected = languageVoices.find((voice) => voice.name === current.voice) || null;
      }
      if (!selected) {
        selected =
          languageVoices.find((voice) => String(voice.lang || '').toLowerCase() === locale.toLowerCase()) ||
          languageVoices[0] ||
          null;
      }
      if (language === 'ta' && languageVoices.length === 0) {
        setTtsNotice(
          'No Tamil voice detected. Tamil text is available. Install a Tamil voice to enable speech.',
        );
        return false;
      } else {
        setTtsNotice('');
      }
      const utterance = new SpeechSynthesisUtterance(clean);
      utterance.lang = locale;
      if (selected) utterance.voice = selected;
      utterance.rate = Number(current.speech_rate) || 1.0;
      utterance.volume = Number(current.volume ?? 1.0);
      utterance.onstart = () => setSpeaking(true);
      utterance.onend = () => setSpeaking(false);
      utterance.onerror = (event) => {
        setSpeaking(false);
        if (event?.error && !['canceled', 'interrupted'].includes(event.error)) {
          setTtsNotice('Speech could not start. Press Speak again or check browser audio permissions.');
        }
      };
      try {
        synth.cancel();
        synth.speak(utterance);
        return true;
      } catch (error) {
        setSpeaking(false);
        setTtsNotice(`Speech output failed: ${error.message}`);
        return false;
      }
    },
    [notify, ttsSupported, voices],
  );

  const stopSpeaking = useCallback(() => {
    if (!ttsSupported) return;
    try {
      window.speechSynthesis.cancel();
    } catch {
      // ignore
    }
    setSpeaking(false);
  }, [ttsSupported]);

  const tamilVoiceAvailable = useMemo(
    () => voices.some((voice) => String(voice.lang || '').toLowerCase().replace('_', '-').startsWith('ta')),
    [voices],
  );

  const value = useMemo(
    () => ({
      settings,
      settingsLoaded,
      updateSettings,
      modelStatus,
      refreshModelStatus,
      health,
      backendOnline,
      backendError,
      bootstrapping,
      bootstrap,
      voices,
      ttsSupported,
      tamilVoiceAvailable,
      speaking,
      speak,
      stopSpeaking,
      ttsNotice,
      setTtsNotice,
      toast,
      notify,
      dismissToast,
    }),
    [
      settings,
      settingsLoaded,
      updateSettings,
      modelStatus,
      refreshModelStatus,
      health,
      backendOnline,
      backendError,
      bootstrapping,
      bootstrap,
      voices,
      ttsSupported,
      tamilVoiceAvailable,
      speaking,
      speak,
      stopSpeaking,
      ttsNotice,
      toast,
      notify,
      dismissToast,
    ],
  );

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useApp() {
  const context = useContext(AppContext);
  if (!context) throw new Error('useApp must be used inside AppProvider');
  return context;
}
