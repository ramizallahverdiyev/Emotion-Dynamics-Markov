"""Online (streaming) decoding with a fixed decision lag.

The minimum-duration decoder needs to see a little of the future, so the live tracker
re-runs it every ``step`` frames over the last ``window`` frames and *commits* the
states of frames older than ``lag``. Committed states never change, and transitions
are counted only from the committed sequence.
"""
from __future__ import annotations

import numpy as np

from emotion_dynamics.hmm import viterbi_min_duration
from emotion_dynamics.labels import K
from emotion_dynamics.markov import transition_matrix


class LaggedTracker:
    def __init__(self, fps: float, min_sec: float = 3.0, lag_sec: float = 4.0,
                 window_sec: float = 20.0, step: int = 15, switch: float | None = None,
                 k: int = K):
        self.fps = fps
        self.k = k
        self.N = max(1, int(min_sec * fps))
        self.lag = int(lag_sec * fps)
        self.window = int(window_sec * fps)
        self.step = step
        self.switch = switch if switch is not None else 1 / (2 * fps)
        self.p: list[np.ndarray] = []       # emission probabilities of every frame seen
        self.committed: list[int] = []      # final state of each committed frame
        self.counts = np.zeros((k, k))
        self.dwell: list[list[float]] = [[] for _ in range(k)]
        self._since = 0

    def update(self, probs) -> None:
        """Feed one frame. ``probs=None`` (no face) repeats the previous frame."""
        if probs is None:
            probs = self.p[-1] if self.p else np.full(self.k, 1 / self.k)
        self.p.append(np.asarray(probs, float))
        if len(self.p) % self.step == 0:
            self._decode(final=False)

    def finish(self) -> None:
        """Commit every remaining frame at the end of the stream."""
        self._decode(final=True)

    def _decode(self, final: bool) -> None:
        t = len(self.p)
        upto = t if final else t - self.lag
        start = len(self.committed)
        if upto <= start:
            return
        lo = max(0, min(start, t - self.window))
        path = viterbi_min_duration(np.array(self.p[lo:t]), self.N, self.switch)
        for s in path[start - lo:upto - lo]:
            self._commit(int(s))

    def _commit(self, s: int) -> None:
        if self.committed and s != self.committed[-1]:
            prev = self.committed[-1]
            self.counts[prev, s] += 1
            self.dwell[prev].append((len(self.committed) - self._since) / self.fps)
            self._since = len(self.committed)
        self.committed.append(s)

    @property
    def state(self) -> int | None:
        return self.committed[-1] if self.committed else None

    @property
    def P(self) -> np.ndarray:
        return transition_matrix(self.counts)

    def current_dwell(self) -> float:
        """Seconds spent in the current committed state."""
        return (len(self.committed) - self._since) / self.fps
