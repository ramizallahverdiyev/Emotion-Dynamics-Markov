import numpy as np

from conftest import noisy_probs
from emotion_dynamics.hmm import viterbi_min_duration
from emotion_dynamics.tracking import LaggedTracker


def test_lagged_tracker_commits_every_frame_and_counts(rng):
    seq = np.repeat([0, 2, 5, 0], 150)
    p = noisy_probs(seq, rng, accuracy=0.8)
    tr = LaggedTracker(fps=30, min_sec=1.0, lag_sec=2.0, window_sec=10.0, step=15)
    for row in p:
        tr.update(row)
    assert len(tr.committed) <= len(seq) - tr.lag + tr.step
    tr.finish()
    assert len(tr.committed) == len(seq)
    assert np.mean(np.array(tr.committed) == seq) > 0.9
    assert tr.counts.sum() == 3
    np.testing.assert_allclose(tr.P[tr.counts.sum(1) > 0].sum(1), 1)


def test_lagged_tracker_matches_offline_decoder_on_short_input(rng):
    seq = np.repeat([1, 4], 90)
    p = noisy_probs(seq, rng)
    tr = LaggedTracker(fps=30, min_sec=1.0, lag_sec=2.0, window_sec=60.0, step=10_000)
    for row in p:
        tr.update(row)
    tr.finish()  # one decode over the whole window = the offline result
    np.testing.assert_array_equal(tr.committed, viterbi_min_duration(p, 30, 1 / 60))


def test_missing_face_repeats_previous_frame():
    tr = LaggedTracker(fps=30, step=1000)
    tr.update(np.eye(7)[2])
    tr.update(None)
    np.testing.assert_array_equal(tr.p[1], tr.p[0])
