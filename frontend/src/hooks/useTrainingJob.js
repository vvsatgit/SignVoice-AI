import { useCallback, useEffect, useRef, useState } from 'react';
import { api, wsUrl } from '../services/api';

/**
 * Training job state from /ws/training, with REST polling as a fallback when the socket is unavailable.
 */
export function useTrainingJob() {
  const [job, setJob] = useState(null);
  const [loading, setLoading] = useState(true);
  const [connection, setConnection] = useState('connecting'); // connecting | open | polling
  const mountedRef = useRef(true);

  const refresh = useCallback(async () => {
    try {
      const state = await api.trainingStatus();
      if (mountedRef.current) {
        setJob(state);
        setLoading(false);
      }
      return state;
    } catch {
      if (mountedRef.current) setLoading(false);
      return null;
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    let stopped = false;
    let socket = null;
    let retryTimer = null;
    let pollTimer = null;

    const startPolling = () => {
      if (pollTimer || stopped) return;
      pollTimer = setInterval(async () => {
        if (stopped) return;
        try {
          const state = await api.trainingStatus();
          if (!stopped) {
            setJob(state);
            setLoading(false);
          }
        } catch {
          // Backend offline: next poll retries.
        }
      }, 1000);
    };

    const stopPolling = () => {
      if (pollTimer) {
        clearInterval(pollTimer);
        pollTimer = null;
      }
    };

    const connect = () => {
      if (stopped) return;
      try {
        socket = new WebSocket(wsUrl('/ws/training'));
      } catch {
        setConnection('polling');
        startPolling();
        return;
      }
      socket.onopen = () => {
        if (stopped) {
          socket.close();
          return;
        }
        setConnection('open');
        stopPolling();
      };
      socket.onmessage = (event) => {
        let message;
        try {
          message = JSON.parse(event.data);
        } catch {
          return;
        }
        if (message?.type === 'training_update') {
          const { type, ...state } = message;
          setJob(state);
          setLoading(false);
        }
      };
      socket.onerror = () => {
        // onclose performs the fallback.
      };
      socket.onclose = () => {
        if (stopped) return;
        setConnection('polling');
        startPolling();
        clearTimeout(retryTimer);
        retryTimer = setTimeout(connect, 4000);
      };
    };

    refresh();
    connect();

    return () => {
      stopped = true;
      mountedRef.current = false;
      stopPolling();
      clearTimeout(retryTimer);
      if (socket) {
        socket.onopen = null;
        socket.onmessage = null;
        socket.onerror = null;
        socket.onclose = null;
        try {
          socket.close();
        } catch {
          // ignore
        }
      }
    };
  }, [refresh]);

  const startTraining = useCallback(async (params) => {
    const state = await api.startTraining(params);
    if (mountedRef.current) setJob(state);
    return state;
  }, []);

  const cancelTraining = useCallback(async () => {
    const state = await api.cancelTraining();
    if (mountedRef.current) setJob(state);
    return state;
  }, []);

  return { job, loading, connection, refresh, startTraining, cancelTraining };
}

export default useTrainingJob;
