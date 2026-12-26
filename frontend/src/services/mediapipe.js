// Browser-side MediaPipe Tasks setup, landmark extraction and overlay drawing.

const ASSET_BASE = (import.meta.env?.BASE_URL || '/').replace(/\/?$/, '/');
export const MEDIAPIPE_WASM_PATH = `${ASSET_BASE}mediapipe/wasm`;
export const MODEL_PATHS = {
  hand: `${ASSET_BASE}models/hand_landmarker.task`,
  pose: `${ASSET_BASE}models/pose_landmarker_lite.task`,
  face: `${ASSET_BASE}models/face_landmarker.task`,
};

// Keep in sync with backend/ml/landmarks.py.
export const FACE_INDICES = [10, 152, 33, 133, 1, 362, 263, 13, 14];
export const TRAINING_FPS = 12;

export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

export const POSE_BODY_CONNECTIONS = [
  [0, 11], [0, 12], [11, 12],
  [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
];
export const POSE_POINT_INDICES = [0, 11, 12, 13, 14, 23, 24];

let landmarkersPromise = null;

export function getLandmarkers() {
  if (!landmarkersPromise) {
    landmarkersPromise = (async () => {
      const { FilesetResolver, HandLandmarker, PoseLandmarker, FaceLandmarker } = await import(
        '@mediapipe/tasks-vision'
      );
      const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_PATH);
      const base = (modelAssetPath) => ({ modelAssetPath, delegate: 'CPU' });
      const [hand, pose, face] = await Promise.all([
        HandLandmarker.createFromOptions(vision, {
          baseOptions: base(MODEL_PATHS.hand),
          runningMode: 'VIDEO',
          numHands: 2,
          minHandDetectionConfidence: 0.5,
          minHandPresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        }),
        PoseLandmarker.createFromOptions(vision, {
          baseOptions: base(MODEL_PATHS.pose),
          runningMode: 'VIDEO',
          numPoses: 1,
          minPoseDetectionConfidence: 0.5,
          minPosePresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        }),
        FaceLandmarker.createFromOptions(vision, {
          baseOptions: base(MODEL_PATHS.face),
          runningMode: 'VIDEO',
          numFaces: 1,
          minFaceDetectionConfidence: 0.5,
          minFacePresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
          outputFaceBlendshapes: false,
          outputFacialTransformationMatrixes: false,
        }),
      ]);
      return { hand, pose, face };
    })().catch((error) => {
      landmarkersPromise = null;
      throw error;
    });
  }
  return landmarkersPromise;
}

function toPoints(landmarks) {
  return (landmarks || []).map((point) => [point.x, point.y, point.z || 0]);
}

/**
 * Convert MediaPipe VIDEO results to the raw frame format expected by the backend:
 * { hands: [{label, landmarks: [[x,y,z]...]}], pose: [[x,y,z]...], face: [[x,y,z]...] }
 */
export function buildRawFrame(handResult, poseResult, faceResult) {
  const handLandmarks = handResult?.landmarks || [];
  const handednessRaw = handResult?.handedness || handResult?.handednesses || [];
  let hands = handLandmarks.slice(0, 2).map((landmarks, index) => {
    const category = handednessRaw?.[index]?.[0];
    const name = category?.categoryName || category?.displayName || category?.category_name;
    const label = name === 'Left' || name === 'Right' ? name : index === 0 ? 'Left' : 'Right';
    return { label, landmarks: toPoints(landmarks) };
  });
  // Fixed, unique left/right slots: if the model reports both hands with the same
  // label, fall back to slot order so the two hands never overwrite each other.
  if (hands.length === 2 && hands[0].label === hands[1].label) {
    hands = [
      { ...hands[0], label: 'Left' },
      { ...hands[1], label: 'Right' },
    ];
  }

  const pose = toPoints(poseResult?.landmarks?.[0]);
  // Align unmirrored camera hands to anatomical pose wrists, like the Holistic archive.
  if (pose.length > 16 && hands.length && hands.every(h=>h.landmarks.length)) {
    const cost=(hand,k)=>Math.hypot(hand.landmarks[0][0]-pose[k][0],hand.landmarks[0][1]-pose[k][1]);
    const forward=cost(hands[0],15)+(hands[1]?cost(hands[1],16):0);
    const reverse=cost(hands[0],16)+(hands[1]?cost(hands[1],15):0);
    if(Math.abs(forward-reverse)>.025 && Math.min(forward,reverse)<.18*hands.length){
      hands[0].label=forward<reverse?"Left":"Right";
      if(hands[1]) hands[1].label=forward<reverse?"Right":"Left";
    }
  }
  const allFace = faceResult?.faceLandmarks?.[0] || faceResult?.landmarks?.[0] || null;
  const face = allFace
    ? FACE_INDICES.filter((index) => allFace[index]).map((index) => [
        allFace[index].x,
        allFace[index].y,
        allFace[index].z || 0,
      ])
    : [];

  return { hands, pose, face };
}

function tracePath(ctx, points, connections, color, lineWidth) {
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  connections.forEach(([a, b]) => {
    if (!points[a] || !points[b]) return;
    ctx.moveTo(points[a][0], points[a][1]);
    ctx.lineTo(points[b][0], points[b][1]);
  });
  ctx.stroke();
}

function drawDots(ctx, points, color, radius) {
  ctx.fillStyle = color;
  points.forEach(([x, y]) => {
    if (!Number.isFinite(x) || !Number.isFinite(y)) return;
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fill();
  });
}

/**
 * Draw hand, pose and face landmarks on the overlay canvas.
 * Coordinates are normalised to the video frame; CSS mirrors video and canvas together.
 */
export function drawOverlay(canvas, video, frame, overlay) {
  if (!canvas) return;
  const width = video?.videoWidth || 0;
  const height = video?.videoHeight || 0;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width || 1280;
    canvas.height = height || 720;
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!frame || !width || !height) return;
  const showHands = overlay?.hands !== false;
  const showPose = overlay?.pose !== false;
  const showFace = Boolean(overlay?.face);
  if (!showHands && !showPose && !showFace) return;

  const scale = Math.min(canvas.width, canvas.height) / 720;
  const unit = Math.max(1.4, 2.2 * scale);
  const toPixels = (points) => points.map(([x, y]) => [x * canvas.width, y * canvas.height]);

  ctx.save();
  ctx.shadowColor = 'rgba(34, 211, 238, 0.35)';
  ctx.shadowBlur = 8;

  if (showPose && Array.isArray(frame.pose) && frame.pose.length > 24) {
    const posePoints = toPixels(frame.pose);
    tracePath(ctx, posePoints, POSE_BODY_CONNECTIONS, 'rgba(139, 92, 246, 0.78)', unit);
    drawDots(
      ctx,
      POSE_POINT_INDICES.map((index) => posePoints[index]).filter(Boolean),
      '#c4b5fd',
      unit * 2.2,
    );
  }

  if (showFace && Array.isArray(frame.face) && frame.face.length === FACE_INDICES.length) {
    const facePoints = toPixels(frame.face);
    ctx.shadowColor = 'rgba(217, 70, 239, 0.45)';
    drawDots(ctx, facePoints, '#f0abfc', unit * 1.8);
  }

  if (showHands && Array.isArray(frame.hands)) {
    frame.hands.forEach((hand) => {
      const points = toPixels(hand.landmarks || []);
      if (!points.length) return;
      const isRight = hand.label === 'Right';
      const color = isRight ? '#c084fc' : '#f5d0fe';
      ctx.shadowColor = isRight ? 'rgba(192, 132, 252, 0.55)' : 'rgba(34, 211, 238, 0.55)';
      tracePath(ctx, points, HAND_CONNECTIONS, color, unit * 1.15);
      drawDots(ctx, points, '#f8fafc', unit * 2.0);
    });
  }

  ctx.restore();
}

export async function listCameraDevices() {
  if (!navigator.mediaDevices?.enumerateDevices) return [];
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices
      .filter((device) => device.kind === 'videoinput')
      .map((device, index) => ({
        deviceId: device.deviceId,
        label: device.label || `Camera ${index + 1}`,
      }));
  } catch {
    return [];
  }
}

export function describeCameraError(error) {
  const name = error?.name || '';
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError' || name === 'SecurityError') {
    return 'Camera permission was denied. Allow camera access in your browser settings and try again.';
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return 'No camera was found. Connect a webcam and try again.';
  }
  if (name === 'NotReadableError' || name === 'TrackStartError' || name === 'AbortError') {
    return 'The camera is busy or could not be started. Close other apps that use the camera and try again.';
  }
  if (name === 'OverconstrainedError' || name === 'ConstraintNotSatisfiedError') {
    return 'The selected camera is not available. Choose another camera and try again.';
  }
  return `Camera could not be started: ${error?.message || 'unknown error'}`;
}
