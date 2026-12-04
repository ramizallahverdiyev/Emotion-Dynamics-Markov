import numpy as np
import pytest

from emotion_dynamics.labels import K, LABELS, RAVDESS_EMOTION, STATES


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def noisy_probs(seq, rng, accuracy=0.7):
    """Emission probabilities that favour the true state with some flicker."""
    T = len(seq)
    p = rng.dirichlet(np.ones(K), size=T)
    flip = rng.random(T) < accuracy
    p[np.arange(T)[flip], np.asarray(seq)[flip]] += 1.5
    return p / p.sum(1, keepdims=True)


@pytest.fixture
def fake_cache(tmp_path, rng):
    """A small logits cache for actor 99: every state's clips peak on its own logit."""
    actor = "99"
    data = {f"02-01-01-01-01-01-{actor}": rng.normal(0, 0.3, (40, 8)).astype(np.float32)}
    codes = {v: k for k, v in RAVDESS_EMOTION.items() if k != "02"}
    for s in STATES:
        for rep in ("01", "02"):
            z = rng.normal(0, 0.3, (30, 8)).astype(np.float32)
            z[:, LABELS.index(s)] += 3.0
            z[0] = np.nan  # a frame without a face
            data[f"02-01-{codes[s]}-02-01-{rep}-{actor}"] = z
    f = tmp_path / f"logits_{actor}.npz"
    np.savez(f, **data)
    return f, actor
