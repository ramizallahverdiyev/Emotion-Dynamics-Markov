import numpy as np

from conftest import noisy_probs
from emotion_dynamics.hmm import viterbi, viterbi_min_duration
from emotion_dynamics.markov import episodes


def _truth():
    return np.repeat([0, 3, 1, 4, 0, 6], 60)


def test_viterbi_follows_clean_input():
    seq = _truth()
    p = np.full((len(seq), 7), 0.01)
    p[np.arange(len(seq)), seq] = 0.94
    np.testing.assert_array_equal(viterbi(p, 0.98), seq)


def test_min_duration_one_equals_plain_viterbi(rng):
    p = noisy_probs(_truth(), rng)
    np.testing.assert_array_equal(viterbi_min_duration(p, 1, 0.02), viterbi(p, 0.98))


def test_min_duration_enforces_episode_length(rng):
    p = noisy_probs(_truth(), rng, accuracy=0.6)
    path = viterbi_min_duration(p, 30, 0.02)
    lengths = [b - a for _, a, b in episodes(path)]
    assert min(lengths) >= 30


def test_smoothing_removes_flicker(rng):
    seq = _truth()
    p = noisy_probs(seq, rng, accuracy=0.6)
    raw = p.argmax(1)
    smooth = viterbi_min_duration(p, 30, 0.02)
    assert len(episodes(smooth)) < len(episodes(raw))
    assert np.mean(smooth == seq) > np.mean(raw == seq)
