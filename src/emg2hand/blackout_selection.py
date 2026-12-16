"""Digit-level, offline choice between current and anchor-corrected predictions."""

from dataclasses import dataclass

import numpy as np


def _chains(pose):
    return pose[:, 1:].reshape(len(pose), 5, 4, 3)


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _stats(fingers, lengths):
    distance = _norm(np.diff(fingers, axis=2))
    deviation = np.abs(distance - lengths[None])
    tip = fingers[:, :, -1]
    return [
        deviation.mean((0, 2)),
        deviation.max((0, 2)),
        _norm(np.diff(tip, axis=0)).sum(0),
        _norm(tip[-1] - tip[0]),
    ]


def prediction_features(current, registered, lengths, duration_s):
    """One row per digit. No reference positions, test labels or fit residuals."""
    if (
        current.shape != registered.shape
        or current.shape[1:] != (21, 3)
        or len(current) < 1
        or lengths.shape != (5, 3)
        or not np.isfinite(lengths).all()
        or (lengths <= 0).any()
        or not np.isfinite(duration_s)
        or duration_s <= 0
    ):
        raise ValueError("Invalid hand window or segment lengths")
    a, b = _chains(current), _chains(registered)
    diff = _norm(a[:, :, -1] - b[:, :, -1])
    # log1p of millimetres reduces the influence of gross detector jumps.
    metrics = np.column_stack([*_stats(a, lengths), *_stats(b, lengths), diff.mean(0), diff.max(0)])
    features = np.column_stack([np.full(5, duration_s), np.eye(5), np.log1p(1000 * metrics)])
    valid = np.isfinite(a).all((0, 2, 3)) & np.isfinite(b).all((0, 2, 3))
    return np.where(valid[:, None], features, np.nan)


def training_gain(current, registered, reference):
    """Mean reduction in fingertip error in mm per digit in a training blackout."""
    truth = reference[:, 4::4]
    a, b = current[:, 4::4], registered[:, 4::4]
    diff = 1000 * (_norm(a - truth) - _norm((a + b) / 2 - truth))
    count = np.isfinite(diff).sum(0)
    return np.where(count >= len(current) / 2, np.nansum(diff, axis=0) / np.maximum(count, 1), np.nan)


@dataclass(frozen=True)
class DigitSelector:
    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    intercept: float

    @classmethod
    def fit(cls, features, gains_mm):
        """Learn a conservative ridge score on out-of-fold source predictions."""
        valid = np.isfinite(features).all(axis=1) & np.isfinite(gains_mm)
        x, y = features[valid], np.clip(gains_mm[valid], -10, 10)
        if len(x) < 50:
            raise ValueError("Insufficient paired training digits")
        center = x.mean(0)
        scale = np.maximum(x.std(0), 0.05)
        x = (x - center) / scale
        weights = np.linalg.solve(x.T @ x + 0.25 * len(x) * np.eye(x.shape[1]), x.T @ (y - y.mean()))
        return cls(center, scale, weights, float(y.mean()))

    def apply(self, current, registered, lengths, duration_s):
        """Use one decision for the entire chain and window. Never create coverage."""
        features = prediction_features(current, registered, lengths, duration_s)
        z = np.clip((features - self.center) / self.scale, -4, 4)
        scores = self.intercept + z @ self.weights
        chosen = (duration_s > 0.3005) & np.isfinite(scores) & (scores > 0.1)
        result = current.copy()
        mask = np.r_[False, np.repeat(chosen, 4)]
        result[:, mask] = (current[:, mask] + registered[:, mask]) / 2
        return result, chosen, scores
