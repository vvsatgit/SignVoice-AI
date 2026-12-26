import { useCallback, useEffect, useRef, useState } from 'react';
import {
  buildRawFrame,
  describeCameraError,
  drawOverlay,
  getLandmarkers,
  listCameraDevices,
} from '../services/mediapipe';

const DETECTION_INTERVAL_MS = 48;
const DEFAULT_SAMPLE_INTERVAL_MS = 1000 / 12;

/**
 * Owns one webcam stream and one MediaPipe landmark loop.
 * Never open two instances on the same page: browsers and CPU dislike competing webcam access.
 */
export function useLandmarkPipeline({
  videoRef,
  canvasRef,
  onSample,
  overlay = { hands: true, pose: true, face: false },
  sampleIntervalMs = DEFAULT_SAMPLE_INTERVAL_MS,
}) {
  const [isStreaming, setIsStreaming] = useState(false);
  const [isStarting, setIsStarting] = useState(false);
  const [error, setError] = useState(null);
  const [modelState, setModelState] = useState('idle'); // idle | loading | ready | error
  const [devices, setDevices] = useState([]);
  const [activeDeviceId, setActiveDeviceId] = useState('');

  const onSampleRef = useRef(onSample);
  const overlayRef = useRef(overlay);
  const sampleIntervalRef = useRef(sampleIntervalMs);
  const streamRef = useRef(null);
  const rafRef = useRef(null);
  const runningRef = useRef(false);
  const startingRef = useRef(false);
  const sessionTokenRef = useRef(0);
  const lastTimestampRef = useRef(0);
  const latestFrameRef = useRef(null);
  const detectionErrorLoggedRef = useRef(false);

  useEffect(() => {
    onSampleRef.current = onSample;
  }, [onSample]);

  useEffect(() => {
    overlayRef.current = overlay;
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (runningRef.current && video && canvas) {
      drawOverlay(canvas, video, latestFrameRef.current, overlay);
    }
  }, [overlay, videoRef, canvasRef]);

  useEffect(() => {
    sampleIntervalRef.current = sampleIntervalMs;
  }, [sampleIntervalMs]);

  const clearCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
  }, [canvasRef]);

  const refreshDevices = useCallback(async () => {
    const list = await listCameraDevices();
    setDevices(list);
    return list;
  }, []);

  useEffect(() => {
    refreshDevices();
    const mediaDevices = navigator.mediaDevices;
    const onChange = () => refreshDevices();
    mediaDevices?.addEventListener?.('devicechange', onChange);
    return () => mediaDevices?.removeEventListener?.('devicechange', onChange);
  }, [refreshDevices]);

  const stopCamera = useCallback(() => {
    sessionTokenRef.current += 1;
    startingRef.current = false;
    runningRef.current = false;
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    const stream = streamRef.current;
    streamRef.current = null;
    if (stream) {
      stream.getTracks().forEach((track) => {
        track.onended = null;
        track.stop();
      });
    }
    const video = videoRef.current;
    if (video) {
      try {
        video.pause();
      } catch {
        // ignore
      }
      video.srcObject = null;
    }
    latestFrameRef.current = null;
    clearCanvas();
    setIsStreaming(false);
    setIsStarting(false);
    setError(null);
  }, [videoRef, clearCanvas]);

  const startCamera = useCallback(
    async (deviceId) => {
      if (startingRef.current) return false;
      if (!navigator.mediaDevices?.getUserMedia) {
        setError('Camera access is not supported in this browser. Use a recent version of Chrome, Edge or Firefox.');
        return false;
      }

      // Stop any previous stream first so only one webcam is ever active.
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      runningRef.current = false;
      const previousStream = streamRef.current;
      if (previousStream) {
        previousStream.getTracks().forEach((track) => {
          track.onended = null;
          track.stop();
        });
        streamRef.current = null;
      }
      const token = ++sessionTokenRef.current;
      startingRef.current = true;
      setIsStarting(true);
      setIsStreaming(false);
      setError(null);
      setModelState('loading');
      const video = videoRef.current;
      if (!video) {
        startingRef.current = false;
        setIsStarting(false);
        setError('Video preview is not ready yet. Wait a moment and try again.');
        return false;
      }
      video.srcObject = null;
      clearCanvas();

      const requestedId = deviceId || '';
      let stream = null;
      try {
        const baseConstraints = {
          width: { ideal: 1280 },
          height: { ideal: 720 },
        };
        const videoConstraints = requestedId
          ? { ...baseConstraints, deviceId: { exact: requestedId } }
          : { ...baseConstraints, facingMode: 'user' };
        // Finish model initialization before opening a device. A rejected
        // model load must never orphan a pending getUserMedia stream.
        const landmarkers = await getLandmarkers().catch((cause) => {
          const error = new Error('Unable to load the hand, pose and face models. Check local model and WASM files.', { cause });
          error.isLandmarkError = true;
          throw error;
        });
        if (token !== sessionTokenRef.current) return false;
        stream = await navigator.mediaDevices
          .getUserMedia({ video: videoConstraints, audio: false })
          .catch(async (mediaError) => {
            // A remembered camera may be unplugged: fall back to the default camera.
            if (
              requestedId &&
              ['OverconstrainedError', 'ConstraintNotSatisfiedError', 'NotFoundError'].includes(mediaError?.name)
            ) {
              return navigator.mediaDevices.getUserMedia({ video: true, audio: false });
            }
            throw mediaError;
          });
        if (token !== sessionTokenRef.current) {
          stream.getTracks().forEach((track) => track.stop());
          return false;
        }
        streamRef.current = stream;
        video.srcObject = stream;
        video.muted = true;
        video.playsInline = true;
        try {
          await video.play();
        } catch (playError) {
          if (playError?.name !== 'AbortError') throw playError;
        }
        if (token !== sessionTokenRef.current) return false;

        // Give the decoder a moment to report dimensions.
        if (!video.videoWidth) {
          await new Promise((resolve) => {
            let done = false;
            const finish = () => {
              if (done) return;
              done = true;
              video.removeEventListener('loadeddata', finish);
              resolve();
            };
            video.addEventListener('loadeddata', finish, { once: true });
            setTimeout(finish, 1800);
          });
        }
        if (token !== sessionTokenRef.current) return false;

        const track = stream.getVideoTracks()[0];
        const trackSettings = track?.getSettings?.() || {};
        if (track) {
          track.onended = () => {
            if (streamRef.current !== stream) return;
            runningRef.current = false;
            if (rafRef.current) cancelAnimationFrame(rafRef.current);
            streamRef.current = null;
            latestFrameRef.current = null;
            if (videoRef.current) videoRef.current.srcObject = null;
            clearCanvas();
            setIsStreaming(false);
            setIsStarting(false);
            startingRef.current = false;
            setError('Camera disconnected. Reconnect it and press Start Camera.');
            refreshDevices();
          };
        }
        setActiveDeviceId(trackSettings.deviceId || requestedId || '');
        detectionErrorLoggedRef.current = false;
        runningRef.current = true;
        startingRef.current = false;
        setIsStreaming(true);
        setIsStarting(false);
        setModelState('ready');
        setError(null);
        refreshDevices();

        let lastDetection = 0;
        let lastVideoTime = -1;
        let failures = 0;
        let lastSample = 0;
        const loop = (now) => {
          if (!runningRef.current) return;
          rafRef.current = requestAnimationFrame(loop);
          if (now - lastDetection < DETECTION_INTERVAL_MS) return;
          const currentVideo = videoRef.current;
          if (!currentVideo || currentVideo.readyState < 2 || !currentVideo.videoWidth) return;
          if (currentVideo.currentTime === lastVideoTime) return;
          lastVideoTime = currentVideo.currentTime;
          lastDetection = now;
          let timestamp = Math.floor(performance.now());
          if (timestamp <= lastTimestampRef.current) timestamp = lastTimestampRef.current + 1;
          lastTimestampRef.current = timestamp;
          try {
            const handResult = landmarkers.hand.detectForVideo(currentVideo, timestamp);
            const poseResult = landmarkers.pose.detectForVideo(currentVideo, timestamp);
            const faceResult = landmarkers.face.detectForVideo(currentVideo, timestamp);
            const frame = buildRawFrame(handResult, poseResult, faceResult);
            latestFrameRef.current = frame;
            drawOverlay(canvasRef.current, currentVideo, frame, overlayRef.current);
            failures = 0;
            const interval = sampleIntervalRef.current || DEFAULT_SAMPLE_INTERVAL_MS;
            if (now - lastSample >= interval) {
              lastSample = now;
              if (onSampleRef.current) {
                try {
                  onSampleRef.current(frame, now);
                } catch (handlerError) {
                  console.error('Landmark sample handler failed:', handlerError);
                }
              }
            }
          } catch (detectionError) {
            if (++failures >= 5) {
              stopCamera();
              setModelState('error');
              setError('Landmark tracking failed repeatedly. Camera stopped. Reload the page and try again.');
            }
            if (!detectionErrorLoggedRef.current) {
              detectionErrorLoggedRef.current = true;
              console.error('Landmark detection failed:', detectionError);
            }
          }
        };
        rafRef.current = requestAnimationFrame(loop);
        return true;
      } catch (startError) {
        if (stream) {
          stream.getTracks().forEach((track) => {
            track.onended = null;
            track.stop();
          });
        }
        if (token !== sessionTokenRef.current) return false;
        if (streamRef.current === stream) streamRef.current = null;
        runningRef.current = false;
        startingRef.current = false;
        try {
          video.srcObject = null;
        } catch {
          // ignore
        }
        setIsStreaming(false);
        setIsStarting(false);
        if (startError?.isLandmarkError) {
          setModelState('error');
          setError(startError.message);
        } else {
          setModelState('idle');
          setError(describeCameraError(startError));
        }
        return false;
      }
    },
    [videoRef, canvasRef, clearCanvas, refreshDevices, stopCamera],
  );

  // Cleanup on unmount without touching React state.
  useEffect(
    () => () => {
      sessionTokenRef.current += 1;
      runningRef.current = false;
      startingRef.current = false;
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      const stream = streamRef.current;
      streamRef.current = null;
      if (stream) {
        stream.getTracks().forEach((track) => {
          track.onended = null;
          track.stop();
        });
      }
    },
    [],
  );

  return {
    isStreaming,
    isStarting,
    error,
    setError,
    modelState,
    devices,
    activeDeviceId,
    startCamera,
    stopCamera,
    refreshDevices,
  };
}

export default useLandmarkPipeline;
