"""Cache the raw recognizer logits of every frame of every clip.

Later stages (adapter training, evaluation) work from this cache and never touch the
videos again. One ``.npz`` per actor: clip name -> ``[frames x 8]`` float32 array,
with a NaN row for frames where no face was found.
"""
from __future__ import annotations

import numpy as np

from emotion_dynamics.recognition import EmotionRecognizer, iter_frames


def make_recognizer(cfg) -> EmotionRecognizer:
    r = cfg["recognition"]
    return EmotionRecognizer(cfg.models_dir, r["face_score"], r["crop_margin"], r["detect_width"])


def extract_actor(cfg, actor: str, rec: EmotionRecognizer | None = None):
    rec = rec or make_recognizer(cfg)
    clips = sorted(cfg.actor_dir(actor).glob("02-01-*.mp4"))
    if not clips:
        raise FileNotFoundError(f"no clips in {cfg.actor_dir(actor)}: run "
                                "`emotion-dynamics download-data` first")
    data, missed, total = {}, 0, 0
    for clip in clips:
        rows = []
        for frame in iter_frames(clip):
            _, z = rec.frame_logits(frame)
            rows.append(z if z is not None else np.full(8, np.nan, np.float32))
        arr = np.array(rows, np.float32)
        data[clip.stem] = arr
        missed += int(np.isnan(arr).any(1).sum())
        total += len(arr)
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cfg.cache_file(actor), **data)
    return len(clips), total, missed
