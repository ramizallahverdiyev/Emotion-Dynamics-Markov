from emotion_dynamics.config import ROOT, load_config


def test_default_config_resolves_paths():
    cfg = load_config()
    assert cfg.data_dir == ROOT / "data" / "ravdess"
    assert cfg.actors == ["01", "02", "06", "07", "08", "12"]
    assert cfg.cache_file("02").name == "logits_02.npz"
    assert cfg.adapter_file("02").name == "adapter_excl02.npz"
    assert cfg.adapter_file(None).name == "adapter_all.npz"
