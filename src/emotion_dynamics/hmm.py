"""Hidden-Markov smoothing of noisy frame-level emotion probabilities.

``viterbi`` is the classic HMM decoder with a sticky transition matrix.
``viterbi_min_duration`` expands every emotion into ``min_len`` chained sub-states,
so an emotion that is entered must last at least ``min_len`` frames. This is an
explicit-duration (semi-Markov style) model: it removes the short A -> X -> A flicker
that a plain HMM keeps, because a geometric dwell time makes 1-frame episodes the most
likely length.
"""
from __future__ import annotations

import numpy as np


def _log_obs(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, 1e-9, 1.0))


def viterbi(p: np.ndarray, stay: float) -> np.ndarray:
    """Most likely state path.

    p: ``[T x K]`` per-frame emission probabilities.
    stay: probability of keeping the same state from one frame to the next.
    """
    T, k = p.shape
    logA = np.full((k, k), np.log((1 - stay) / (k - 1)))
    np.fill_diagonal(logA, np.log(stay))
    logB = _log_obs(p)
    d = np.log(np.full(k, 1 / k)) + logB[0]
    back = np.zeros((T, k), int)
    for t in range(1, T):
        m = d[:, None] + logA
        back[t] = m.argmax(0)
        d = m.max(0) + logB[t]
    path = np.empty(T, int)
    path[-1] = d.argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def viterbi_min_duration(p: np.ndarray, min_len: int, switch: float) -> np.ndarray:
    """Viterbi with a minimum episode length of ``min_len`` frames.

    Each emotion has ``min_len`` sub-states visited in order; only the last one may
    self-loop (probability ``1 - switch``) or leave to the first sub-state of another
    emotion (probability ``switch / (K - 1)`` each). ``min_len=1`` reduces to
    ``viterbi(p, 1 - switch)``.
    """
    T, k = p.shape
    N = int(min_len)
    if N < 1:
        raise ValueError("min_len must be >= 1")
    L = _log_obs(p)
    ls, lsw = np.log(1 - switch), np.log(switch / (k - 1))
    d = np.full((k, N), -np.inf)
    d[:, 0] = L[0]
    bp = np.zeros((T, k, N), np.int64)  # flat index (state * N + sub-state) of the predecessor
    ar = np.arange(k)
    for t in range(1, T):
        nd = np.full((k, N), -np.inf)
        b = np.zeros((k, N), np.int64)
        # enter emotion j from the last sub-state of another emotion i
        cand = np.repeat(d[:, N - 1][:, None], k, 1) + lsw
        np.fill_diagonal(cand, -np.inf)
        nd[:, 0] = cand.max(0)
        b[:, 0] = cand.argmax(0) * N + (N - 1)
        if N == 1:
            st = d[:, 0] + ls
            better = st > nd[:, 0]
            nd[better, 0] = st[better]
            b[better, 0] = ar[better] * N
        else:
            if N > 2:  # advance through the intermediate sub-states
                nd[:, 1:N - 1] = d[:, 0:N - 2]
                b[:, 1:N - 1] = ar[:, None] * N + np.arange(0, N - 2)[None, :]
            st, pr = d[:, N - 1] + ls, d[:, N - 2]
            nd[:, N - 1] = np.maximum(st, pr)
            b[:, N - 1] = np.where(st >= pr, ar * N + N - 1, ar * N + N - 2)
        d = nd + L[t][:, None]
        bp[t] = b
    flat = int(d.reshape(-1).argmax())
    path = np.empty(T, int)
    for t in range(T - 1, -1, -1):
        path[t] = flat // N
        flat = bp[t].reshape(-1)[flat]
    return path
