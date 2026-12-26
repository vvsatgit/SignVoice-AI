"""Continuous recognition state machine for isolated dynamic signs.

This module does not contain a model. It consumes probability vectors from the
trained temporal classifier and turns them into stable sign commits.

How it works
------------
* A rolling buffer keeps the latest `seq_len` feature frames.
* Smoothed probabilities (mean of the last `smoothing_window` predictions) must
  exceed the confidence threshold for at least `min_stable_predictions` ticks
  before a sign is committed.
* A held sign is committed once. The same sign can be repeated only after the
  hands are released for `release_predictions` ticks or another sign is
  committed in between.
* When the signer becomes idle for `sentence_pause_predictions` ticks after at
  least one committed sign, the token buffer is emitted as a completed
  sentence and cleared. This gives continuous sentence-like use of isolated
  sign segments.

The segmentation approach is deliberately explicit. A full continuous sign
language model (for example a CTC or transformer sequence model) can replace
the classifier later without changing the WebSocket protocol or the UI.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .landmarks import FEATURE_DIM, SEQ_LEN, TARGET_FPS


@dataclass
class RecognizerConfig:
    seq_len: int = SEQ_LEN
    confidence_threshold: float = 0.70
    smoothing_window: int = 5
    min_stable_predictions: int = 5
    release_predictions: int = 5
    sentence_pause_predictions: int = 24
    prediction_fps: float = TARGET_FPS

    @classmethod
    def from_seconds(
        cls,
        *,
        seq_len: int = SEQ_LEN,
        confidence_threshold: float = 0.70,
        min_stable_seconds: float = 0.45,
        release_seconds: float = 0.45,
        sentence_pause_seconds: float = 2.0,
        smoothing_window: int = 5,
        prediction_fps: float = TARGET_FPS,
    ) -> "RecognizerConfig":
        fps = max(float(prediction_fps), 1.0)
        return cls(
            seq_len=seq_len,
            confidence_threshold=float(confidence_threshold),
            smoothing_window=max(1, int(smoothing_window)),
            min_stable_predictions=max(1, int(round(min_stable_seconds * fps))),
            release_predictions=max(1, int(round(release_seconds * fps))),
            sentence_pause_predictions=max(1, int(round(sentence_pause_seconds * fps))),
            prediction_fps=fps,
        )


@dataclass
class RecognitionUpdate:
    """Everything the client needs after one frame/prediction tick."""

    prediction_label: str | None = None
    top_label: str | None = None
    confidence: float = 0.0
    confident: bool = False
    committed_token: str | None = None
    tokens: list[str] = field(default_factory=list)
    sentence_complete: bool = False
    completed_tokens: list[str] = field(default_factory=list)
    idle: bool = True
    active_sign: str | None = None
    hands_detected: bool = False
    hand_count: int = 0
    buffer_fill: int = 0
    buffer_size: int = SEQ_LEN
    unknown: bool = False

    def to_dict(self) -> dict:
        return {
            "prediction": self.prediction_label,
            "top_label": self.top_label,
            "confidence": round(float(self.confidence), 4),
            "confident": bool(self.confident),
            "committed_token": self.committed_token,
            "tokens": list(self.tokens),
            "sentence_complete": bool(self.sentence_complete),
            "completed_tokens": list(self.completed_tokens),
            "idle": bool(self.idle),
            "active_sign": self.active_sign,
            "hands_detected": bool(self.hands_detected),
            "hand_count": int(self.hand_count),
            "buffer_fill": int(self.buffer_fill),
            "buffer_size": int(self.buffer_size),
            "unknown": bool(self.unknown),
        }


class ContinuousSignRecognizer:
    """Temporal smoothing and sign segmentation on top of a frame classifier."""

    def __init__(self, config: RecognizerConfig | None = None) -> None:
        self.config = config or RecognizerConfig()
        self._buffer: deque[np.ndarray] = deque(maxlen=self.config.seq_len)
        self._prob_history: deque[np.ndarray] = deque(maxlen=self.config.smoothing_window)
        self._labels: list[str] = []
        self.tokens: list[str] = []
        self.active_label: str | None = None
        self.candidate_label: str | None = None
        self.candidate_count: int = 0
        self.no_hand_predictions: int = 0
        self.idle_predictions: int = 0
        self._completion_sent: bool = False

    # ------------------------------------------------------------------ config
    def update_config(
        self,
        *,
        confidence_threshold: float | None = None,
        min_stable_predictions: int | None = None,
        release_predictions: int | None = None,
        sentence_pause_predictions: int | None = None,
        smoothing_window: int | None = None,
    ) -> None:
        if confidence_threshold is not None:
            self.config.confidence_threshold = float(min(max(confidence_threshold, 0.0), 1.0))
        if min_stable_predictions is not None:
            self.config.min_stable_predictions = max(1, int(min_stable_predictions))
        if release_predictions is not None:
            self.config.release_predictions = max(1, int(release_predictions))
        if sentence_pause_predictions is not None:
            self.config.sentence_pause_predictions = max(1, int(sentence_pause_predictions))
        if smoothing_window is not None and int(smoothing_window) != self.config.smoothing_window:
            self.config.smoothing_window = max(1, int(smoothing_window))
            recent = list(self._prob_history)[-self.config.smoothing_window :]
            self._prob_history = deque(recent, maxlen=self.config.smoothing_window)

    # ------------------------------------------------------------------- buffer
    def add_frame(self, features: Iterable[float]) -> np.ndarray | None:
        """Append one 178-value frame. Returns the sequence when the window is full."""
        row = np.asarray(features, dtype=np.float32).reshape(-1)
        if row.shape[0] != FEATURE_DIM:
            raise ValueError(f"Expected {FEATURE_DIM} features, got {row.shape[0]}.")
        row = np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)
        self._buffer.append(row)
        if len(self._buffer) < self.config.seq_len:
            return None
        return np.stack(self._buffer).astype(np.float32)

    @property
    def buffer_fill(self) -> int:
        return len(self._buffer)

    @property
    def buffer_size(self) -> int:
        return self.config.seq_len

    def frame_buffer(self) -> np.ndarray | None:
        if len(self._buffer) < self.config.seq_len:
            return None
        return np.stack(self._buffer).astype(np.float32)

    def short_segment(self):
        """Evaluate only complete, released strokes too short for stable rolling votes."""
        if (self.active_label is not None or self.no_hand_predictions != self.config.release_predictions - 1
                or not 14 <= len(self._buffer) <= self.buffer_size):
            return None
        return np.stack(self._buffer)

    def finish_segment(self, votes, labels):
        """Require agreement across three different temporal crops at release."""
        scores = np.asarray(votes)
        if (self.active_label or scores.shape != (3,len(labels)) or not labels
                or not np.isfinite(scores).all() or (scores < 0).any()
                or not np.allclose(scores.sum(axis=1), 1, atol=1e-4)):
            return None
        winners = scores.argmax(axis=1)
        if len(set(winners)) != 1 or scores.max(axis=1).min() < self.config.confidence_threshold:
            return None
        label = labels[winners[0]]
        self.tokens.append(label)
        self._completion_sent = False
        self.idle_predictions = 0
        return label, float(scores.max(axis=1).mean())

    # ---------------------------------------------------------------- inference
    def set_labels(self, labels: Iterable[str]) -> None:
        new_labels = [str(label) for label in labels]
        if new_labels != self._labels:
            self._labels = new_labels
            self._prob_history.clear()
            self.candidate_label = None
            self.candidate_count = 0

    def update(
        self,
        probabilities: Iterable[float] | None,
        labels: Iterable[str] | None = None,
        *,
        has_hands: bool,
        hand_count: int = 0,
    ) -> RecognitionUpdate:
        """Apply one prediction tick and return the recognition state.

        `probabilities` must be the classifier's probability vector for the
        current rolling window, or None when no prediction is available.
        """
        if labels is not None:
            self.set_labels(labels)
        probs = None
        if probabilities is not None:
            probs = np.asarray(probabilities, dtype=np.float32).reshape(-1)
            if probs.shape[0] != len(self._labels):
                raise ValueError("Probability vector length does not match label count.")
            total = float(probs.sum())
            if not np.isfinite(total) or total <= 0.0 or np.any(probs < 0):
                self._prob_history.clear()
                probs = None
            else:
                probs = probs / total
                self._prob_history.append(probs)

        committed: str | None = None
        completed_tokens: list[str] = []
        sentence_complete = False
        confident = False
        top_label: str | None = None
        confidence = 0.0

        if not has_hands or probs is None:
            # No hands: release after a short hold-off. No prediction is made,
            # so an uncertain frame is never forced into a known label.
            self.candidate_label = None
            self.candidate_count = 0
            if not has_hands:
                self.no_hand_predictions += 1
                self._prob_history.clear()
                if self.no_hand_predictions >= self.config.release_predictions:
                    self.active_label = None
                    self._buffer.clear()
                self.idle_predictions += 1
            else:
                self.no_hand_predictions = 0
                self.idle_predictions = 0
            # When hands are present but the window is still filling, do not
            # count it as idle and do not reset an active sign.
        else:
            self.no_hand_predictions = 0
            if self._prob_history:
                smoothed = np.mean(np.stack(list(self._prob_history)), axis=0)
            else:
                smoothed = probs
            best_index = int(np.argmax(smoothed))
            top_label = self._labels[best_index]
            confidence = float(smoothed[best_index])
            confident = confidence >= self.config.confidence_threshold

            if confident:
                if top_label == self.active_label:
                    # Sign is being held after it was already committed.
                    self.candidate_label = None
                    self.candidate_count = 0
                    self.idle_predictions = 0
                else:
                    if top_label == self.candidate_label:
                        self.candidate_count += 1
                    else:
                        self.candidate_label = top_label
                        self.candidate_count = 1
                    # A potentially new sign is in progress: not idle.
                    self.idle_predictions = 0
                    if self.candidate_count >= self.config.min_stable_predictions:
                        committed = top_label
                        self.tokens.append(top_label)
                        self.active_label = top_label
                        self.candidate_label = None
                        self.candidate_count = 0
                        self.idle_predictions = 0
                        self._completion_sent = False
            else:
                # Low confidence: reject the prediction and count idle ticks.
                self.candidate_label = None
                self.candidate_count = 0
                self.idle_predictions += 1

        # Sentence completion: a pause after at least one sign, or immediately
        # after a sign if sentence_pause_predictions were already accumulated.
        if (
            self.tokens
            and not sentence_complete
            and self.idle_predictions >= self.config.sentence_pause_predictions
            and not self._completion_sent
        ):
            sentence_complete = True
            completed_tokens = list(self.tokens)
            self.tokens = []
            self._completion_sent = True
            self.active_label = None
            self.candidate_label = None
            self.candidate_count = 0
            self.idle_predictions = 0
            self._prob_history.clear()
            self._buffer.clear()

        return RecognitionUpdate(
            prediction_label=top_label if confident else None,
            top_label=top_label,
            confidence=confidence,
            confident=confident,
            committed_token=committed,
            tokens=list(self.tokens),
            sentence_complete=sentence_complete,
            completed_tokens=completed_tokens,
            idle=not has_hands or (not confident and probs is not None) or bool(self.tokens) and self.idle_predictions > 0,
            active_sign=self.active_label,
            hands_detected=bool(has_hands),
            hand_count=int(hand_count),
            buffer_fill=self.buffer_fill,
            buffer_size=self.buffer_size,
            unknown=bool(has_hands and probs is not None and not confident),
        )

    # ----------------------------------------------------------------- controls
    def undo_last(self) -> list[str]:
        """Remove the most recent committed token and return the token list."""
        if self.tokens:
            self.tokens.pop()
        self._buffer.clear()
        self._completion_sent = False
        self.idle_predictions = 0
        self.candidate_label = None
        self.candidate_count = 0
        # Allow the signer to repeat the same sign intentionally after undo.
        self.active_label = None
        self._prob_history.clear()
        return list(self.tokens)

    def reset(self) -> None:
        """Clear tokens, buffers and state for a new sentence/session."""
        self._buffer.clear()
        self._prob_history.clear()
        self.tokens = []
        self.active_label = None
        self.candidate_label = None
        self.candidate_count = 0
        self.no_hand_predictions = 0
        self.idle_predictions = 0
        self._completion_sent = False

    def snapshot(self) -> RecognitionUpdate:
        """Return the current state without advancing the state machine."""
        return RecognitionUpdate(
            tokens=list(self.tokens),
            active_sign=self.active_label,
            buffer_fill=self.buffer_fill,
            buffer_size=self.buffer_size,
        )
