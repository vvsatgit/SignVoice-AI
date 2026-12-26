import { useCallback, useEffect, useRef, useState } from 'react';
import { wsUrl } from '../services/api';

/**
 * WebSocket client for /ws/recognition with automatic reconnection.
 * Callbacks are kept in refs so changing handlers never reconnect the socket.
 */
export function useRecognitionSocket({ onPrediction, onStatus, onError } = {}) {
  const [connectionState, setConnectionState] = useState('connecting'); // connecting | open | reconnecting
  const [modelLoaded, setModelLoaded] = useState(false);
  const [modelMessage, setModelMessage] = useState('');
  const [error, setError] = useState(null);

  const socketRef = useRef(null);
  const onPredictionRef = useRef(onPrediction);
  const onStatusRef = useRef(onStatus);
  const onErrorRef = useRef(onError);

  useEffect(() => {
    onPredictionRef.current = onPrediction;
  }, [onPrediction]);
  useEffect(() => {
    onStatusRef.current = onStatus;
  }, [onStatus]);
  useEffect(() => {
    onErrorRef.current = onError;
  }, [onError]);

  useEffect(() => {
    let stopped = false;
    let socket = null;
    let retryCount = 0;
    let retryTimer = null;
    let pingTimer = null;

    const connect = () => {
      if (stopped) return;
      setConnectionState(retryCount === 0 ? 'connecting' : 'reconnecting');
      try {
        socket = new WebSocket(wsUrl('/ws/recognition'));
      } catch (socketError) {
        setError(`Could not open the recognition connection: ${socketError.message}`);
        scheduleReconnect();
        return;
      }
      socketRef.current = socket;

      socket.onopen = () => {
        if (stopped) {
          socket.close();
          return;
        }
        retryCount = 0;
        setConnectionState('open');
        setError(null);
        clearInterval(pingTimer);
        pingTimer = setInterval(() => {
          if (socket?.readyState === WebSocket.OPEN) {
            socket.send(JSON.stringify({ type: 'ping' }));
          }
        }, 20000);
      };

      socket.onmessage = (event) => {
        let message;
        try {
          message = JSON.parse(event.data);
        } catch {
          return;
        }
        if (!message || typeof message !== 'object') return;
        if (message.type === 'status') {
          setModelLoaded(Boolean(message.model_loaded));
          setModelMessage(message.model_message || '');
          setError(null);
          onStatusRef.current?.(message);
        } else if (message.type === 'prediction') {
          if (message.model_loaded !== undefined) setModelLoaded(Boolean(message.model_loaded));
          if (message.model_message !== undefined) setModelMessage(message.model_message || '');
          onPredictionRef.current?.(message);
        } else if (message.type === 'error') {
          setError(message.message || 'Recognition error.');
          onErrorRef.current?.(message);
        }
      };

      socket.onerror = () => {
        // The close event that follows handles reconnection and UI state.
      };

      socket.onclose = () => {
        clearInterval(pingTimer);
        if (stopped) return;
        setConnectionState('reconnecting');
        setError('Connection to the recognition backend was lost. Reconnecting...');
        scheduleReconnect();
      };
    };

    const scheduleReconnect = () => {
      if (stopped) return;
      const delay = Math.min(10000, 800 * 2 ** Math.min(retryCount, 4));
      retryCount += 1;
      clearTimeout(retryTimer);
      retryTimer = setTimeout(connect, delay);
    };

    connect();

    return () => {
      stopped = true;
      clearTimeout(retryTimer);
      clearInterval(pingTimer);
      const current = socketRef.current;
      socketRef.current = null;
      if (current) {
        current.onopen = null;
        current.onmessage = null;
        current.onerror = null;
        current.onclose = null;
        try {
          current.close();
        } catch {
          // ignore
        }
      }
    };
  }, []);

  const send = useCallback((payload) => {
    const socket = socketRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN) return false;
    try {
      socket.send(JSON.stringify(payload));
      return true;
    } catch {
      return false;
    }
  }, []);

  const sendFrame = useCallback(
    (frame) => {
      const socket = socketRef.current;
      if (!socket || socket.readyState !== WebSocket.OPEN) return false;
      // Drop frames instead of building an unbounded outgoing queue.
      if (socket.bufferedAmount > 512 * 1024) return false;
      try {
        socket.send(JSON.stringify({ type: 'frame', frame }));
        return true;
      } catch {
        return false;
      }
    },
    [],
  );

  const sendConfig = useCallback((patch) => send({ type: 'config', ...patch }), [send]);
  const reset = useCallback(() => send({ type: 'reset' }), [send]);
  const undo = useCallback(() => send({ type: 'undo' }), [send]);

  return {
    connectionState,
    modelLoaded,
    modelMessage,
    error,
    sendFrame,
    sendConfig,
    reset,
    undo,
  };
}

export default useRecognitionSocket;
