"""Build a long test "video" whose emotion dynamics are known exactly.

1. Sample a sequence of emotion episodes from a known jump chain ``P_TRUE``.
2. For every episode, take 1 or 2 random clips of that emotion from one actor and
   concatenate their cached logits. The true state of every frame is known.
3. The system decodes the sequence and estimates the chain; comparing it with the
   chain observed in the true sequence measures how well the dynamics are recovered.
"""
from __future__ import annotations

import numpy as np

from emotion_dynamics.labels import K, calibration_clip, clip_state

# Ground-truth jump chain (rows: current emotion, columns: next). Zero diagonal.
# Most emotions return to neutral; happy <-> surprised, angry <-> disgust and
# sad <-> fearful are frequent pairs.
P_TRUE = np.array([
    #  neu   hap   sur   sad   ang   dis   fea
    [0.00, 0.30, 0.20, 0.15, 0.10, 0.10, 0.15],  # neutral
    [0.50, 0.00, 0.30, 0.05, 0.05, 0.05, 0.05],  # happy
    [0.30, 0.35, 0.00, 0.05, 0.05, 0.05, 0.20],  # surprised
    [0.45, 0.05, 0.05, 0.00, 0.10, 0.05, 0.30],  # sad
    [0.35, 0.05, 0.05, 0.10, 0.00, 0.40, 0.05],  # angry
    [0.35, 0.05, 0.05, 0.05, 0.45, 0.00, 0.05],  # disgust
    [0.40, 0.05, 0.20, 0.25, 0.05, 0.05, 0.00],  # fearful
])


def sample_states(rng: np.random.Generator, n_episodes: int, P: np.ndarray = P_TRUE) -> list[int]:
    s = int(rng.integers(len(P)))
    states = [s]
    for _ in range(n_episodes - 1):
        s = int(rng.choice(len(P), p=P[s]))
        states.append(s)
    return states


def build_sequence(cache_file, actor: str, rng: np.random.Generator, n_episodes: int = 150):
    """Concatenate an actor's clips along a sampled episode sequence.

    Returns ``(z, truth, baseline, clips)``: logits ``[frames x 8]``, the true state of
    every frame, the person's neutral baseline, and the clip names used in order.
    """
    d = np.load(cache_file)
    calib = calibration_clip(actor)
    baseline = np.nanmean(d[calib], 0)
    by_state: dict[int, list[str]] = {s: [] for s in range(K)}
    for name in d.files:
        if name != calib:
            by_state[clip_state(name)].append(name)

    z_parts, truth, used = [], [], []
    for s in sample_states(rng, n_episodes):
        for _ in range(rng.choice([1, 2], p=[0.6, 0.4])):
            name = by_state[s][rng.integers(len(by_state[s]))]
            z = d[name]
            z = z[~np.isnan(z).any(1)]
            z_parts.append(z)
            truth += [s] * len(z)
            used.append(name)
    return np.vstack(z_parts), np.array(truth), baseline, used


def rng_for(seed: int, actor: str) -> np.random.Generator:
    """Per-actor generator, so every stage rebuilds the same sequence for an actor."""
    return np.random.default_rng(seed + int(actor))
