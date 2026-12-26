import numpy as np
import pytest

from helpers import make_frame, make_hand
from ml.landmarks import (
    FEATURE_DIM,
    FEATURE_VERSION,
    face_present,
    hand_count,
    hands_present,
    normalise_frame,
    normalise_frames,
    pose_present,
)


def test_missing_frame_returns_zero_vector():
    vector = normalise_frame({})
    assert vector.shape == (FEATURE_DIM,)
    assert np.allclose(vector, 0.0)
    assert hand_count(vector) == 0
    assert not pose_present(vector)
    assert not face_present(vector)


def test_hand_normalisation_is_translation_and_scale_invariant():
    base = make_hand("Right", "A", seed=1.0)
    points = np.asarray(base["landmarks"], dtype=np.float64)
    # Move the hand and make it twice as large relative to its wrist.
    wrist = points[0].copy()
    transformed = (points - wrist) * 2.0 + wrist + np.array([0.15, -0.08, 0.03])
    moved_hand = {"label": "Right", "landmarks": transformed.tolist()}

    original = normalise_frame({"hands": [base]})
    moved = normalise_frame({"hands": [moved_hand]})
    assert original[64] == 1.0 and moved[64] == 1.0
    assert np.allclose(original[64:128], moved[64:128], atol=1e-5)
    # Left slot stays empty.
    assert np.allclose(original[:64], 0.0)


def test_left_and_right_use_fixed_slots_regardless_of_order():
    left = make_hand("Left", "L", seed=0.3)
    right = make_hand("Right", "B", seed=0.9)
    order_one = normalise_frame({"hands": [left, right]})
    order_two = normalise_frame({"hands": [right, left]})
    assert np.allclose(order_one, order_two)
    assert order_one[0] == 1.0 and order_one[64] == 1.0

    only_left = normalise_frame({"hands": [left]})
    assert np.allclose(only_left[:64], order_one[:64])
    assert np.allclose(only_left[64:], 0.0)


def test_unlabelled_hands_fill_slots_in_order():
    hand_a = {"landmarks": make_hand("", "A", 0.0)["landmarks"]}
    hand_b = {"landmarks": make_hand("", "B", 1.0)["landmarks"]}
    vector = normalise_frame({"hands": [hand_a, hand_b]})
    assert vector[0] == 1.0 and vector[64] == 1.0
    assert vector[1:64].any() and vector[65:128].any()


def test_pose_and_face_are_normalised_in_shoulder_frame():
    pose = [[0.5, 0.5, 0.0] for _ in range(33)]
    pose[11] = [0.4, 0.40, 0.0]  # left shoulder
    pose[12] = [0.6, 0.40, 0.0]  # right shoulder (width 0.2)
    pose[0] = [0.5, 0.22, 0.0]   # nose
    pose[13] = [0.34, 0.55, 0.0]
    pose[23] = [0.45, 0.85, 0.0]
    pose[24] = [0.55, 0.85, 0.0]
    face = [[0.5 + 0.01 * index, 0.3 + 0.01 * index, 0.0] for index in range(9)]
    vector = normalise_frame({"hands": [], "pose": pose, "face": face})
    assert vector[128] == 1.0
    assert vector[150] == 1.0
    # Nose x matches the shoulder midpoint (0.0). Its y is 0.18 above it => -0.9.
    assert vector[129] == pytest.approx(0.0, abs=1e-3)
    assert vector[130] == pytest.approx(-0.9, abs=1e-3)
    assert vector[131] == pytest.approx(0.0, abs=1e-3)
    # Face uses the same shoulder frame when pose is available.
    assert vector[151] == pytest.approx((0.50 - 0.50) / 0.2, abs=1e-3)
    assert vector[152] == pytest.approx((0.30 - 0.40) / 0.2, abs=1e-3)


def test_face_falls_back_to_face_centred_coordinates():
    face = [[0.5, 0.2, 0.0], [0.5, 0.4, 0.0], [0.45, 0.3, 0.0], [0.47, 0.3, 0.0],
            [0.5, 0.3, 0.0], [0.53, 0.3, 0.0], [0.55, 0.3, 0.0], [0.5, 0.35, 0.0], [0.5, 0.37, 0.0]]
    vector = normalise_frame({"hands": [], "pose": [], "face": face})
    assert vector[150] == 1.0
    # Nose centre maps to zero; top-of-face maps to (0.2-0.3)/0.2 = -0.5.
    assert np.allclose(vector[163:166], 0.0, atol=1e-3)
    assert vector[152] == pytest.approx(-0.5, abs=1e-3)


def test_invalid_landmarks_do_not_produce_nan():
    bad = {"label": "Left", "landmarks": [[float("nan"), 0.2, 0.0]] * 21}
    good = make_hand("Right", "A", 0.0)
    vector = normalise_frame({"hands": [bad, good], "pose": [[float("inf"), 0.0, 0.0]]})
    assert np.isfinite(vector).all()
    assert vector[0] == 0.0
    assert vector[64] == 1.0


def test_normalise_frames_and_presence_helpers():
    frames = [make_frame("HELLO"), make_frame("WATER"), {}]
    features = normalise_frames(frames)
    assert features.shape == (3, FEATURE_DIM)
    assert features.dtype == np.float32
    assert hands_present(features).tolist() == [True, True, False]
    assert hand_count(features[0]) == 1
    assert hand_count(features[1]) == 2
    assert hand_count(features[2]) == 0
    assert FEATURE_VERSION == "signvoice-landmarks-v1"
