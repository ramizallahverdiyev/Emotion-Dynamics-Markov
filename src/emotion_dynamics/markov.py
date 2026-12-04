"""Markov-chain quantities estimated from a decoded emotion sequence.

The chain is an embedded *jump chain*: ``P[i, j]`` is the probability that the
episode after an ``i`` episode is a ``j`` episode, so the diagonal is zero. How long
an emotion lasts is modelled separately by its mean dwell time.
"""
from __future__ import annotations

import numpy as np

from emotion_dynamics.labels import K


def episodes(seq) -> list[tuple[int, int, int]]:
    """Split a state sequence into runs: ``[(state, start, end), ...]`` with ``end`` exclusive."""
    seq = np.asarray(seq)
    if seq.size == 0:
        return []
    cut = np.flatnonzero(np.diff(seq)) + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut, len(seq)]
    return [(int(seq[a]), int(a), int(b)) for a, b in zip(starts, ends)]


def transition_counts(seq, k: int = K) -> np.ndarray:
    """Count episode-to-episode transitions."""
    eps = episodes(seq)
    n = np.zeros((k, k))
    for (i, _, _), (j, _, _) in zip(eps[:-1], eps[1:]):
        n[i, j] += 1
    return n


def transition_matrix(counts: np.ndarray) -> np.ndarray:
    """Row-normalise counts. Rows with no observed transition stay all-zero."""
    s = counts.sum(1, keepdims=True)
    return np.divide(counts, s, out=np.zeros_like(counts, dtype=float), where=s > 0)


def stationary(P: np.ndarray) -> np.ndarray:
    """Stationary distribution ``pi = pi P`` (left eigenvector for eigenvalue 1)."""
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    return pi / pi.sum()


def mean_dwell(seq, fps: float, k: int = K) -> np.ndarray:
    """Mean episode length per state in seconds (NaN for a state that never occurs)."""
    d: list[list[float]] = [[] for _ in range(k)]
    for s, a, b in episodes(seq):
        d[s].append((b - a) / fps)
    return np.array([np.mean(x) if x else np.nan for x in d])


def time_share(pi_jump: np.ndarray, dwell: np.ndarray) -> np.ndarray:
    """Long-run share of time per state: jump-chain stationary weight times mean dwell."""
    w = pi_jump * np.nan_to_num(dwell)
    return w / w.sum()


def matrix_error(P_hat: np.ndarray, P_ref: np.ndarray) -> float:
    """Mean absolute difference of the off-diagonal cells, in percentage points."""
    m = ~np.eye(len(P_ref), dtype=bool)
    return float(100 * np.abs(P_hat - P_ref)[m].mean())


def matrix_correlation(P_hat: np.ndarray, P_ref: np.ndarray) -> float:
    """Pearson correlation of the off-diagonal cells."""
    m = ~np.eye(len(P_ref), dtype=bool)
    return float(np.corrcoef(P_hat[m], P_ref[m])[0, 1])


def next_state_hits(P_hat: np.ndarray, P_ref: np.ndarray) -> int:
    """Number of rows whose most likely next state matches the reference."""
    return int(np.sum(P_hat.argmax(1) == P_ref.argmax(1)))
