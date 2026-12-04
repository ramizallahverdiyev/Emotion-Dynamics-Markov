import numpy as np

from emotion_dynamics.adapter import Adapter, load_actor_features
from emotion_dynamics.labels import K


def test_load_actor_features_drops_calibration_and_nan(fake_cache):
    f, actor = fake_cache
    X, y, zb = load_actor_features(f, actor)
    assert X.shape == (K * 2 * 29, 8)          # 14 clips x 29 valid frames
    assert not np.isnan(X).any()
    assert np.bincount(y, minlength=K).tolist() == [58] * K
    assert zb.shape == (8,)


def test_adapter_learns_and_round_trips(fake_cache, tmp_path):
    f, actor = fake_cache
    X, y, zb = load_actor_features(f, actor)
    ad = Adapter(iterations=500).fit(X, y)
    p = ad.predict_proba(X + zb, zb)
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-9)
    assert np.mean(p.argmax(1) == y) > 0.9
    ad.save(tmp_path / "a.npz")
    np.testing.assert_allclose(Adapter.load(tmp_path / "a.npz").predict_proba(X + zb, zb), p)
