"""Person-calibrated adapter on top of HSEmotion.

Input: the 8 HSEmotion logits of a frame *minus* the person's mean logits on their
own neutral clip (a personal baseline). Output: probabilities of the 7 states.
Model: class-balanced multinomial logistic regression with L2, trained by gradient
descent on the other actors only, so a new person needs nothing but one neutral clip.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from emotion_dynamics.labels import K, calibration_clip, clip_state


def load_actor_features(cache_file: str | Path, actor: str):
    """``X = logits - baseline`` and labels ``y`` for every frame of an actor's clips.

    The calibration clip only provides the baseline and is excluded from ``X``.
    Returns ``(X, y, baseline)``.
    """
    d = np.load(cache_file)
    calib = calibration_clip(actor)
    zb = np.nanmean(d[calib], 0)
    X, y = [], []
    for name in d.files:
        if name == calib:
            continue
        z = d[name]
        z = z[~np.isnan(z).any(1)]
        X.append(z - zb)
        y += [clip_state(name)] * len(z)
    return np.vstack(X), np.array(y), zb


class Adapter:
    def __init__(self, l2: float = 1e-2, iterations: int = 3000, learning_rate: float = 0.1,
                 k: int = K):
        self.l2, self.iterations, self.lr, self.k = l2, iterations, learning_rate, k

    @staticmethod
    def _softmax(Z: np.ndarray) -> np.ndarray:
        Z = Z - Z.max(1, keepdims=True)
        P = np.exp(Z)
        return P / P.sum(1, keepdims=True)

    def _design(self, X: np.ndarray) -> np.ndarray:
        return np.c_[(X - self.mu) / self.sd, np.ones(len(X))]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Adapter":
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xs = self._design(X)
        cnt = np.bincount(y, minlength=self.k)
        w = (len(y) / (self.k * np.maximum(cnt, 1)))[y]  # every class weighs the same
        W = np.zeros((Xs.shape[1], self.k))
        Y = np.eye(self.k)[y]
        for _ in range(self.iterations):
            P = self._softmax(Xs @ W)
            W -= self.lr * (Xs.T @ ((P - Y) * w[:, None]) / len(y) + self.l2 * W)
        self.W = W
        return self

    def predict_proba(self, z: np.ndarray, baseline: np.ndarray) -> np.ndarray:
        """z: ``[frames x 8]`` (or ``[8]``) raw logits; baseline: the person's neutral mean."""
        X = np.atleast_2d(z) - baseline
        return self._softmax(self._design(X) @ self.W)

    def save(self, path: str | Path) -> None:
        np.savez(path, mu=self.mu, sd=self.sd, W=self.W)

    @classmethod
    def load(cls, path: str | Path) -> "Adapter":
        d = np.load(path)
        a = cls(k=d["W"].shape[1])
        a.mu, a.sd, a.W = d["mu"], d["sd"], d["W"]
        return a


def train_excluding(cfg, held_out: str | None) -> Adapter:
    """Train on every configured actor except ``held_out`` (``None``: all) and save it."""
    train_on = [a for a in cfg.actors if a != held_out]
    Xs, ys = zip(*[load_actor_features(cfg.cache_file(a), a)[:2] for a in train_on])
    p = cfg["adapter"]
    ad = Adapter(p["l2"], p["iterations"], p["learning_rate"]).fit(np.vstack(Xs),
                                                                  np.concatenate(ys))
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    ad.save(cfg.adapter_file(held_out))
    return ad


def load_or_train(cfg, held_out: str | None) -> Adapter:
    f = cfg.adapter_file(held_out)
    return Adapter.load(f) if f.exists() else train_excluding(cfg, held_out)
