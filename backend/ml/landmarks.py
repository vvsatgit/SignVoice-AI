"""Landmark normalisation shared by training, collection and live inference.

A frame contains up to two hands (21 landmarks each), one pose (33 MediaPipe
pose landmarks) and a face (either 9 pre-selected landmarks or the full 478).

The feature vector is always 178 floats:
  [0:64]    left hand   : [presence, 21 * (x, y, z)] normalised around wrist
  [64:128]  right hand  : same, separate fixed slot
  [128:150] pose        : [presence, 7 * (x, y, z)] in shoulder coordinates
  [150:178] face        : [presence, 9 * (x, y, z)] in shoulder or face coords

Left and right hands use fixed slots so the network sees a consistent layout
for one-handed and two-handed signs. Normalisation removes camera distance and
body position from hand shape features. Missing landmarks are represented by a
zero block with presence = 0, which the model's Masking layer can ignore when
a whole frame is missing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

FEATURE_VERSION = "signvoice-landmarks-v1"
FEATURE_DIM = 178
SEQ_LEN = 30
TARGET_FPS = 12
HAND_LANDMARKS = 21
POSE_INDICES = (0, 11, 12, 13, 14, 23, 24)
FACE_INDICES = (10, 152, 33, 133, 1, 362, 263, 13, 14)

LEFT_SLICE = slice(0, 64)
RIGHT_SLICE = slice(64, 128)
POSE_SLICE = slice(128, 150)
FACE_SLICE = slice(150, 178)
PRESENCE_INDICES = (0, 64, 128, 150)
# Coordinates (not presence flags) grouped by their block presence index.
BLOCK_COORD_INDICES = (
    (0, np.arange(1, 64)),
    (64, np.arange(65, 128)),
    (128, np.arange(129, 150)),
    (150, np.arange(151, 178)),
)


def _as_points(value: Any) -> np.ndarray | None:
    """Convert a landmark list to a finite float32 (N, 3) array or None."""
    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if arr.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 3:
        return None
    arr = arr[:, :3]
    if not np.isfinite(arr).all():
        return None
    return arr


def _normalise_hand(points: np.ndarray) -> np.ndarray:
    """Return a 64-value hand block (presence + wrist-centred xyz)."""
    out = np.zeros(64, dtype=np.float32)
    if points.shape[0] != HAND_LANDMARKS:
        return out
    wrist = points[0]
    relative = points - wrist
    radius = float(np.linalg.norm(relative[:, :2], axis=1).max())
    if radius < 1e-4:
        radius = 1.0
    normalised = np.clip(relative / radius, -4.0, 4.0)
    out[0] = 1.0
    out[1:] = normalised.reshape(-1)
    return out


def _extract_hand(raw: Any) -> tuple[str | None, Any]:
    if isinstance(raw, Mapping):
        label = raw.get("label", raw.get("handedness"))
        points = raw.get("landmarks", raw.get("points"))
        return (str(label) if label is not None else None), points
    label = getattr(raw, "label", getattr(raw, "handedness", None))
    points = getattr(raw, "landmarks", getattr(raw, "points", None))
    return (str(label) if label is not None else None), points


def _hand_side(label: str | None) -> str | None:
    if label is None:
        return None
    low = label.strip().lower()
    if low.startswith("l"):
        return "left"
    if low.startswith("r"):
        return "right"
    return None


def normalise_frame(frame: Mapping[str, Any]) -> np.ndarray:
    """Convert one raw landmark frame into the 178-value feature vector."""
    out = np.zeros(FEATURE_DIM, dtype=np.float32)
    if not isinstance(frame, Mapping):
        return out

    # ----- Hands: fixed left/right slots -----
    left_points: np.ndarray | None = None
    right_points: np.ndarray | None = None
    unassigned: list[np.ndarray] = []
    raw_hands = frame.get("hands") or []
    if not isinstance(raw_hands, (list, tuple)):
        raw_hands = []
    for raw_hand in raw_hands[:4]:
        label, raw_points = _extract_hand(raw_hand)
        points = _as_points(raw_points)
        if points is None or points.shape[0] != HAND_LANDMARKS:
            continue
        side = _hand_side(label)
        if side == "left" and left_points is None:
            left_points = points
        elif side == "right" and right_points is None:
            right_points = points
        elif side is None:
            unassigned.append(points)
    for points in unassigned:
        if left_points is None:
            left_points = points
        elif right_points is None:
            right_points = points
        else:
            break
    if left_points is not None:
        out[LEFT_SLICE] = _normalise_hand(left_points)
    if right_points is not None:
        out[RIGHT_SLICE] = _normalise_hand(right_points)

    # ----- Pose: shoulder-centred upper body -----
    pose = _as_points(frame.get("pose"))
    pose_available = False
    origin: np.ndarray | None = None
    scale = 1.0
    if pose is not None and pose.shape[0] > 24:
        left_shoulder, right_shoulder = pose[11], pose[12]
        width = float(np.linalg.norm((left_shoulder - right_shoulder)[:2]))
        if width > 1e-3:
            origin = (left_shoulder + right_shoulder) / 2.0
            scale = width
            pose_available = True
            out[128] = 1.0
            for block_index, pose_index in enumerate(POSE_INDICES):
                value = (pose[pose_index] - origin) / scale
                start = 129 + block_index * 3
                out[start : start + 3] = np.clip(value, -5.0, 5.0)

    # ----- Face: selected points in pose frame, else face-centred -----
    face = _as_points(frame.get("face"))
    if face is not None and face.shape[0] > 0:
        if face.shape[0] == len(FACE_INDICES):
            selected = face
        elif face.shape[0] > max(FACE_INDICES):
            selected = face[list(FACE_INDICES)]
        else:
            selected = None
        if selected is not None:
            if pose_available and origin is not None:
                face_origin, face_scale = origin, scale
            else:
                face_origin = selected[4]  # nose tip
                top_to_chin = float(np.linalg.norm((selected[0] - selected[1])[:2]))
                face_scale = max(top_to_chin, 1e-3)
            out[150] = 1.0
            values = np.clip((selected - face_origin) / face_scale, -5.0, 5.0)
            out[151:178] = values.reshape(-1)

    if not np.isfinite(out).all():
        return np.zeros(FEATURE_DIM, dtype=np.float32)
    return out


def hands_present(features: np.ndarray) -> np.ndarray:
    """Boolean mask of frames that contain at least one detected hand."""
    arr = np.asarray(features)
    if arr.ndim == 1:
        arr = arr[None, :]
    return (arr[:, 0] > 0.5) | (arr[:, 64] > 0.5)


def hand_count(features: np.ndarray) -> int:
    """Number of hands present in a single feature frame."""
    row = np.asarray(features).reshape(-1)
    if row.shape[0] < FEATURE_DIM:
        return 0
    return int(row[0] > 0.5) + int(row[64] > 0.5)


def pose_present(features: np.ndarray) -> bool:
    row = np.asarray(features).reshape(-1)
    return bool(row.shape[0] >= FEATURE_DIM and row[128] > 0.5)


def face_present(features: np.ndarray) -> bool:
    row = np.asarray(features).reshape(-1)
    return bool(row.shape[0] >= FEATURE_DIM and row[150] > 0.5)


def normalise_frames(frames: list[Mapping[str, Any]]) -> np.ndarray:
    """Normalise a list of raw frames to shape (T, 178)."""
    if not frames:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)
    return np.stack([normalise_frame(frame) for frame in frames]).astype(np.float32)


# Backwards-friendly US spelling alias.
normalize_frame = normalise_frame
normalize_frames = normalise_frames
