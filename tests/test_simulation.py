import numpy as np

from emotion_dynamics.labels import K, clip_state
from emotion_dynamics.simulation import P_TRUE, build_sequence, rng_for, sample_states


def test_true_chain_is_a_jump_chain():
    np.testing.assert_allclose(P_TRUE.sum(1), 1)
    assert np.all(np.diag(P_TRUE) == 0)


def test_sample_states_never_repeats(rng):
    s = sample_states(rng, 500)
    assert all(a != b for a, b in zip(s, s[1:]))


def test_build_sequence_labels_match_clips(fake_cache):
    f, actor = fake_cache
    z, truth, baseline, clips = build_sequence(f, actor, rng_for(7, actor), n_episodes=20)
    assert len(z) == len(truth) == 29 * len(clips)
    assert set(truth) <= set(range(K))
    np.testing.assert_array_equal(truth[::29], [clip_state(c) for c in clips])
    assert "02-01-01-01-01-01-99" not in clips


def test_same_seed_same_sequence(fake_cache):
    f, actor = fake_cache
    a = build_sequence(f, actor, rng_for(7, actor), 20)[3]
    b = build_sequence(f, actor, rng_for(7, actor), 20)[3]
    assert a == b
