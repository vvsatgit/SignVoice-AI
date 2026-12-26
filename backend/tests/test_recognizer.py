import numpy as np
import pytest

from ml.landmarks import FEATURE_DIM
from ml.sequence_recognizer import ContinuousSignRecognizer, RecognizerConfig

LABELS = ["HELLO", "WATER", "NEED"]


def test_negative_scores_cannot_commit():
    recognizer = make_recognizer(min_stable_predictions=1)
    update = recognizer.update([2, -1, 0], LABELS, has_hands=True)
    assert not update.confident and not update.tokens


def test_completed_sentence_discards_old_motion():
    recognizer = make_recognizer(min_stable_predictions=1)
    for _ in range(4):
        recognizer.add_frame(np.ones(FEATURE_DIM))
    feed(recognizer, "WATER")
    for _ in range(5):
        update = recognizer.update(None, has_hands=False)
    assert update.completed_tokens == ["WATER"]
    assert recognizer.buffer_fill == 0


def make_recognizer(**overrides):
    params = dict(
        seq_len=4,
        confidence_threshold=0.7,
        smoothing_window=3,
        min_stable_predictions=3,
        release_predictions=3,
        sentence_pause_predictions=5,
    )
    params.update(overrides)
    return ContinuousSignRecognizer(RecognizerConfig(**params))


def probs(label=None, confidence=0.95):
    if label is None:
        result = np.zeros(len(LABELS), dtype=np.float32)
        return result
    index = LABELS.index(label)
    result = np.full(len(LABELS), (1.0 - confidence) / (len(LABELS) - 1), dtype=np.float32)
    result[index] = confidence
    return result


def feed(recognizer, label=None, ticks=1, has_hands=True, confidence=0.95):
    updates = []
    for _ in range(ticks):
        updates.append(
            recognizer.update(
                probs(label, confidence) if (has_hands and label is not None) else None,
                LABELS,
                has_hands=has_hands,
                hand_count=1 if has_hands else 0,
            )
        )
    return updates


def test_rolling_buffer_fills_then_returns_sequence():
    rec = make_recognizer(seq_len=4)
    frame = np.zeros(FEATURE_DIM, dtype=np.float32)
    frame[0] = 1.0
    assert rec.add_frame(frame) is None
    assert rec.add_frame(frame) is None
    assert rec.add_frame(frame) is None
    sequence = rec.add_frame(frame)
    assert sequence is not None and sequence.shape == (4, FEATURE_DIM)
    assert rec.buffer_fill == 4
    with pytest.raises(ValueError):
        rec.add_frame(np.zeros(10))


def test_commit_requires_stable_predictions_then_suppresses_held_sign():
    rec = make_recognizer()
    early = feed(rec, "HELLO", ticks=2)
    assert all(update.committed_token is None for update in early), "Must not commit before minimum stable time."
    committed = feed(rec, "HELLO", ticks=6)
    tokens = [update.committed_token for update in committed if update.committed_token]
    assert tokens == ["HELLO"], "A held sign must be committed exactly once."
    assert rec.tokens == ["HELLO"]
    assert committed[-1].active_sign == "HELLO"


def test_same_sign_repeats_only_after_release():
    rec = make_recognizer()
    feed(rec, "HELLO", ticks=6)
    assert rec.tokens == ["HELLO"]
    feed(rec, "HELLO", ticks=10)
    assert rec.tokens == ["HELLO"], "Holding a sign must never duplicate it."

    # Two idle ticks are shorter than the release window (3).
    feed(rec, None, ticks=2, has_hands=False)
    feed(rec, "HELLO", ticks=6)
    assert rec.tokens == ["HELLO"], "A too-short release should not allow an immediate duplicate."

    # Lowering the hands for the release window allows an intentional repeat.
    feed(rec, None, ticks=4, has_hands=False)
    feed(rec, "HELLO", ticks=6)
    assert rec.tokens == ["HELLO", "HELLO"]


def test_direct_transition_to_another_sign_commits_without_release():
    rec = make_recognizer()
    feed(rec, "HELLO", ticks=6)
    updates = feed(rec, "WATER", ticks=6)
    committed = [update.committed_token for update in updates if update.committed_token]
    assert committed == ["WATER"]
    assert rec.tokens == ["HELLO", "WATER"]


def test_low_confidence_is_rejected_and_never_forced_to_a_label():
    rec = make_recognizer(confidence_threshold=0.8)
    updates = feed(rec, "HELLO", ticks=10, confidence=0.5)
    assert all(update.committed_token is None for update in updates)
    assert rec.tokens == []
    last = updates[-1]
    assert last.unknown is True
    assert last.prediction_label is None
    assert last.top_label is not None, "Top label may be reported for diagnostics but must not be committed."


def test_sentence_completion_after_idle_emits_once_and_clears_tokens():
    rec = make_recognizer(sentence_pause_predictions=5)
    feed(rec, "WATER", ticks=6)
    assert rec.tokens == ["WATER"]
    idle_updates = feed(rec, None, ticks=8, has_hands=False)
    completions = [update for update in idle_updates if update.sentence_complete]
    assert len(completions) == 1
    completion = completions[0]
    assert completion.completed_tokens == ["WATER"]
    assert completion.tokens == []
    assert rec.tokens == []
    # Further idle ticks must not repeat the same completion.
    more = feed(rec, None, ticks=5, has_hands=False)
    assert all(not update.sentence_complete for update in more)


def test_no_completion_without_any_committed_sign():
    rec = make_recognizer()
    updates = feed(rec, None, ticks=12, has_hands=False)
    assert all(not update.sentence_complete for update in updates)
    updates = feed(rec, "HELLO", ticks=1, confidence=0.3)
    assert all(not update.sentence_complete for update in updates)


def test_warming_up_predictions_none_do_not_advance_or_reset_state():
    rec = make_recognizer(seq_len=4)
    feed(rec, "HELLO", ticks=6)
    update = rec.update(None, LABELS, has_hands=True, hand_count=1)
    assert update.committed_token is None
    assert rec.tokens == ["HELLO"]
    assert rec.active_label == "HELLO"


def test_probability_normalisation_and_length_validation():
    rec = make_recognizer()
    rec.set_labels(LABELS)
    with pytest.raises(ValueError):
        rec.update(np.array([1.0, 0.0]), LABELS, has_hands=True)
    # Unnormalised probabilities are normalised before smoothing.
    update = rec.update(np.array([95.0, 2.5, 2.5]), LABELS, has_hands=True)
    assert update.top_label == "HELLO"
    assert update.confidence == pytest.approx(0.95, abs=1e-4)


def test_undo_removes_last_token_and_allows_immediate_recommit():
    rec = make_recognizer()
    feed(rec, "HELLO", ticks=6)
    feed(rec, "WATER", ticks=6)
    assert rec.tokens == ["HELLO", "WATER"]
    remaining = rec.undo_last()
    assert remaining == ["HELLO"]
    assert rec.active_label is None
    updates = feed(rec, "WATER", ticks=6)
    assert any(update.committed_token == "WATER" for update in updates)
    assert rec.tokens == ["HELLO", "WATER"]


def test_reset_clears_everything():
    rec = make_recognizer()
    feed(rec, "HELLO", ticks=6)
    rec.reset()
    assert rec.tokens == []
    assert rec.active_label is None
    assert rec.buffer_fill == 0
    assert rec.no_hand_predictions == 0


def test_config_from_seconds_and_update_config():
    config = RecognizerConfig.from_seconds(
        seq_len=30,
        confidence_threshold=0.75,
        min_stable_seconds=0.5,
        release_seconds=0.5,
        sentence_pause_seconds=2.0,
        smoothing_window=5,
        prediction_fps=12,
    )
    assert config.min_stable_predictions == 6
    assert config.release_predictions == 6
    assert config.sentence_pause_predictions == 24
    rec = ContinuousSignRecognizer(config)
    rec.update_config(confidence_threshold=0.9, min_stable_predictions=2, sentence_pause_predictions=4)
    assert rec.config.confidence_threshold == 0.9
    assert rec.config.min_stable_predictions == 2
    assert rec.config.sentence_pause_predictions == 4
