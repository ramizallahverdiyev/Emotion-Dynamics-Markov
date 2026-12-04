import numpy as np
import pytest

from emotion_dynamics.markov import (episodes, matrix_correlation, matrix_error, mean_dwell,
                                     next_state_hits, stationary, time_share,
                                     transition_counts, transition_matrix)


def test_episodes():
    assert episodes([0, 0, 1, 1, 1, 0]) == [(0, 0, 2), (1, 2, 5), (0, 5, 6)]
    assert episodes([]) == []


def test_transition_counts_ignore_self_loops():
    n = transition_counts([0, 0, 1, 1, 2, 0, 0], k=3)
    expected = np.zeros((3, 3))
    expected[0, 1] = expected[1, 2] = expected[2, 0] = 1
    np.testing.assert_array_equal(n, expected)


def test_transition_matrix_rows_sum_to_one_or_zero():
    P = transition_matrix(np.array([[0, 2, 2], [1, 0, 0], [0, 0, 0]], float))
    np.testing.assert_allclose(P.sum(1), [1, 1, 0])
    assert P[0, 1] == 0.5


def test_stationary_of_known_chain():
    P = np.array([[0, 1.0], [0.5, 0.5]])
    pi = stationary(P)
    np.testing.assert_allclose(pi, [1 / 3, 2 / 3], atol=1e-12)
    np.testing.assert_allclose(pi @ P, pi, atol=1e-12)


def test_mean_dwell_and_time_share():
    seq = [0] * 30 + [1] * 60 + [0] * 30
    d = mean_dwell(seq, fps=30, k=3)
    np.testing.assert_allclose(d[:2], [1.0, 2.0])
    assert np.isnan(d[2])
    share = time_share(np.array([0.5, 0.5, 0.0]), d)
    np.testing.assert_allclose(share, [1 / 3, 2 / 3, 0])


def test_matrix_scores():
    P = np.array([[0, 0.7, 0.3], [0.5, 0, 0.5], [0.9, 0.1, 0]])
    assert matrix_error(P, P) == 0
    assert matrix_correlation(P, P) == pytest.approx(1)
    assert next_state_hits(P, P) == 3
