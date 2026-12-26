import { useEffect, useState } from 'react';
import { listCameraDevices } from '../services/mediapipe';

const INITIAL = {
  status: 'checking',
  label: 'Checking camera...',
  detail: 'Reading browser camera permission.',
};

/**
 * Read-only camera readiness for the dashboard. It does not open the camera.
 */
export function useCameraStatus(refreshKey = 0) {
  const [state, setState] = useState(INITIAL);

  useEffect(() => {
    let cancelled = false;
    let permissionStatus = null;

    const check = async () => {
      if (!navigator.mediaDevices?.getUserMedia) {
        if (!cancelled) {
          setState({
            status: 'unsupported',
            label: 'Not supported',
            detail: 'This browser does not support webcam access.',
          });
        }
        return;
      }
      let permission = 'prompt';
      try {
        if (navigator.permissions?.query) {
          permissionStatus = await navigator.permissions.query({ name: 'camera' });
          permission = permissionStatus.state;
          permissionStatus.onchange = () => check();
        }
      } catch {
        // Some browsers do not allow querying the camera permission.
      }
      const cameras = await listCameraDevices();
      if (cancelled) return;
      if (permission === 'denied') {
        setState({
          status: 'blocked',
          label: 'Permission blocked',
          detail: 'Allow camera access for this site in browser settings.',
        });
      } else if (permission === 'granted') {
        if (cameras.length > 0) {
          setState({
            status: 'available',
            label: 'Camera ready',
            detail: `${cameras.length} camera${cameras.length > 1 ? 's' : ''} available.`,
          });
        } else {
          setState({
            status: 'unavailable',
            label: 'Not detected',
            detail: 'Permission is allowed, but no camera is connected.',
          });
        }
      } else {
        setState({
          status: 'permission',
          label: 'Permission needed',
          detail: 'The browser will ask when you start the camera.',
        });
      }
    };

    check();
    const attached = navigator.mediaDevices;
    attached?.addEventListener?.('devicechange', check);
    return () => {
      cancelled = true;
      attached?.removeEventListener?.('devicechange', check);
      if (permissionStatus) permissionStatus.onchange = null;
    };
  }, [refreshKey]);

  return state;
}

export default useCameraStatus;
