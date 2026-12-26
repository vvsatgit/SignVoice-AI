"""Optional webcam data collector using Python, OpenCV and MediaPipe Tasks.

The web app's Sign Training page is the primary collector. This CLI is useful
for offline collection on a laptop. Both paths store the same landmark format,
so samples from either source can be mixed in one dataset.

Example (run from backend/):
    python -m ml.collect_data --label "Hello" --samples 5 --signer-id signer-1
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .dataset import canonical_label, load_samples_with_issues, save_sample
from .landmarks import FACE_INDICES, FEATURE_VERSION, LEFT_SLICE, RIGHT_SLICE, normalise_frames

DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[2] / "frontend" / "public" / "models"
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def _create_landmarkers(models_dir: Path):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    required = {
        "hand": models_dir / "hand_landmarker.task",
        "pose": models_dir / "pose_landmarker_lite.task",
        "face": models_dir / "face_landmarker.task",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing MediaPipe model files. Download them to frontend/public/models/ "
            "or pass --models-dir. Missing: " + ", ".join(missing)
        )
    hand = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(required["hand"])),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    )
    pose = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(required["pose"])),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    )
    face = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(required["face"])),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
    )
    return mp, hand, pose, face


def extract_frame(mp, hand_result, pose_result, face_result) -> dict:
    """Convert MediaPipe Tasks results into the shared raw landmark frame format."""
    hands = []
    handedness = getattr(hand_result, "handedness", None) or []
    hand_landmarks = getattr(hand_result, "hand_landmarks", None) or []
    for index, landmarks in enumerate(hand_landmarks):
        label = "Left" if index == 0 else "Right"
        if index < len(handedness) and handedness[index]:
            category = handedness[index][0]
            name = getattr(category, "category_name", None) or getattr(category, "display_name", None)
            if name in {"Left", "Right"}:
                label = name
        hands.append(
            {
                "label": label,
                "landmarks": [[float(p.x), float(p.y), float(p.z)] for p in landmarks],
            }
        )
    pose = []
    pose_landmarks = getattr(pose_result, "pose_landmarks", None) or []
    if pose_landmarks:
        pose = [[float(p.x), float(p.y), float(p.z)] for p in pose_landmarks[0]]
    face = []
    face_landmarks = getattr(face_result, "face_landmarks", None) or []
    if face_landmarks:
        points = face_landmarks[0]
        face = [
            [float(points[i].x), float(points[i].y), float(points[i].z)]
            for i in FACE_INDICES
            if i < len(points)
        ]
    return {"hands": hands, "pose": pose, "face": face}


def _draw_preview(frame_bgr, raw_frame: dict, lines: list[str]):
    import cv2

    height, width = frame_bgr.shape[:2]
    preview = cv2.flip(frame_bgr, 1)
    # Coordinates are in the unflipped frame; mirror x for the preview only.
    for hand in raw_frame.get("hands", []):
        points = [(int((1.0 - x) * width), int(y * height)) for x, y, _ in hand["landmarks"]]
        for a, b in HAND_CONNECTIONS:
            cv2.line(preview, points[a], points[b], (255, 210, 0), 2, cv2.LINE_AA)
        for x, y in points:
            cv2.circle(preview, (x, y), 4, (0, 230, 255), -1, cv2.LINE_AA)
    for index, text in enumerate(lines):
        cv2.putText(
            preview, text, (20, 36 + index * 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
            (255, 255, 255), 2, cv2.LINE_AA,
        )
    return preview


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect ISL sign samples from a webcam (CLI).")
    parser.add_argument("--label", required=True, help="Sign label, e.g. 'Hello' or 'Thank you'.")
    parser.add_argument("--samples", type=int, default=5, help="Number of usable samples to save.")
    parser.add_argument("--frames", type=int, default=30, help="Frames recorded per sample at --fps.")
    parser.add_argument("--fps", type=float, default=12.0, help="Recording frame rate.")
    parser.add_argument("--signer-id", default="cli-signer", help="Anonymous signer ID stored in metadata.")
    parser.add_argument("--session-id", default=None, help="Optional recording session ID.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index.")
    parser.add_argument("--dataset-dir", default="data/datasets")
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--no-pose", action="store_true", help="Skip pose landmark detection.")
    parser.add_argument("--no-face", action="store_true", help="Skip face landmark detection.")
    args = parser.parse_args()

    try:
        import cv2
    except ImportError:
        print("OpenCV is not installed. Install backend/requirements.txt first.", file=sys.stderr)
        return 1
    if args.samples < 1 or args.frames < 8 or args.fps <= 0:
        print("--samples must be >= 1, --frames >= 8 and --fps > 0.", file=sys.stderr)
        return 1
    try:
        label = canonical_label(args.label)
    except ValueError as exc:
        print(f"Invalid label: {exc}", file=sys.stderr)
        return 1
    try:
        mp, hand_landmarker, pose_landmarker, face_landmarker = _create_landmarkers(Path(args.models_dir))
    except Exception as exc:  # noqa: BLE001
        print(f"Could not load MediaPipe landmarkers: {exc}", file=sys.stderr)
        return 1

    capture = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    if not capture.isOpened():
        print(f"Could not open camera index {args.camera}. Close other camera apps and try again.", file=sys.stderr)
        hand_landmarker.close(); pose_landmarker.close(); face_landmarker.close()
        return 1
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    saved = 0
    sample_frames: list[dict] = []
    recorded_features: list[np.ndarray] = []
    stage = "ready"  # ready -> countdown -> recording -> save
    countdown_start = 0.0
    record_start = 0.0
    started_at = time.monotonic()
    last_timestamp = 0
    message = "Press SPACE to record. Q quits."

    print(f"Collecting '{label}'. Signer: {args.signer_id}. Target: {args.samples} samples.")
    print("Press SPACE in the preview window to start each sample (3 second countdown).")
    try:
        while saved < args.samples:
            ok, frame_bgr = capture.read()
            if not ok:
                print("Camera frame could not be read. Camera disconnected?", file=sys.stderr)
                return 1
            timestamp_ms = int((time.monotonic() - started_at) * 1000)
            if timestamp_ms <= last_timestamp:
                timestamp_ms = last_timestamp + 1
            last_timestamp = timestamp_ms

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            rgb = np.ascontiguousarray(rgb)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            hand_result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
            pose_result = pose_landmarker.detect_for_video(mp_image, timestamp_ms) if not args.no_pose else None
            face_result = face_landmarker.detect_for_video(mp_image, timestamp_ms) if not args.no_face else None
            raw_frame = extract_frame(mp, hand_result, pose_result, face_result)

            now = time.monotonic()
            lines = [
                f"Sign: {label}   Saved: {saved}/{args.samples}",
                message,
                f"Hands detected: {len(raw_frame['hands'])}",
            ]
            if stage == "ready":
                key = cv2.waitKey(1) & 0xFF
                if key == ord(" "):
                    stage = "countdown"
                    countdown_start = now
                    message = "Get ready..."
            elif stage == "countdown":
                remaining = 3.0 - (now - countdown_start)
                lines[1] = f"Starting in {max(1, int(remaining + 0.999))}..."
                if remaining <= 0:
                    stage = "recording"
                    record_start = now
                    sample_frames = []
                    recorded_features = []
                    message = "RECORDING"
            elif stage == "recording":
                elapsed = now - record_start
                if elapsed >= len(sample_frames) / args.fps:
                    sample_frames.append(raw_frame)
                    recorded_features.append(normalise_frames([raw_frame])[0])
                remaining = args.frames - len(sample_frames)
                lines[1] = f"RECORDING - {remaining} frames left"
                if len(sample_frames) >= args.frames:
                    stage = "save"
            elif stage == "save":
                try:
                    features = np.stack(recorded_features).astype(np.float32)
                    record = save_sample(
                        args.dataset_dir,
                        label=label,
                        features=features,
                        signer_id=args.signer_id,
                        session_id=args.session_id,
                        frames_per_second=args.fps,
                        source="cli-webcam",
                    )
                    saved += 1
                    message = f"Saved {record['sample_id']}. Press SPACE for the next sample."
                    print(
                        f"Saved sample {saved}/{args.samples}: {record['sample_id']} "
                        f"({record['frame_count']} frames)"
                    )
                except ValueError as exc:
                    message = f"Sample rejected: {exc}"
                    print(f"Sample rejected: {exc}", file=sys.stderr)
                stage = "ready"
                sample_frames = []
                recorded_features = []
                lines[1] = message

            preview = _draw_preview(frame_bgr, raw_frame, lines)
            if stage == "countdown":
                remaining = 3.0 - (now - countdown_start)
                cv2.putText(
                    preview, str(max(1, int(remaining + 0.999))), (preview.shape[1] // 2 - 30, preview.shape[0] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 220, 255), 6, cv2.LINE_AA,
                )
            if stage == "recording":
                cv2.circle(preview, (preview.shape[1] - 40, 40), 12, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.imshow("SignVoice AI - Data Collection (SPACE: record, Q: quit)", preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        for landmarker in (hand_landmarker, pose_landmarker, face_landmarker):
            try:
                landmarker.close()
            except Exception:  # noqa: BLE001
                pass

    print(f"Finished. Saved {saved} sample(s) for '{label}'.")
    samples, issues = load_samples_with_issues(args.dataset_dir)
    print(f"Dataset now has {len(samples)} usable sample(s), feature version {FEATURE_VERSION}.")
    if issues:
        print("Dataset issues: " + "; ".join(issues))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
