"""Render an actor's synthetic sequence as a real video plus per-frame ground truth."""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2

from emotion_dynamics.labels import parse_clip
from emotion_dynamics.recognition import iter_frames
from emotion_dynamics.simulation import build_sequence, rng_for


def demo_paths(cfg, actor: str) -> tuple[Path, Path]:
    d = cfg.outputs_dir / "demo"
    return d / f"demo_{actor}.mp4", d / f"demo_{actor}_truth.csv"


def make_demo_video(cfg, actor: str) -> Path:
    sim, dm = cfg["simulation"], cfg["demo"]
    # same seed as the evaluation -> the same clip sequence
    _, _, _, clips = build_sequence(cfg.cache_file(actor), actor, rng_for(sim["seed"], actor),
                                    sim["episodes"])
    video, truth_csv = demo_paths(cfg, actor)
    video.parent.mkdir(parents=True, exist_ok=True)
    W, H = dm["width"], dm["height"]
    tmp = Path(tempfile.gettempdir()) / f"_emotion_dynamics_demo_{actor}.mp4"  # ASCII path for OpenCV
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), sim["fps"], (W, H))
    rows, i = ["frame,emotion,clip"], 0
    for name in clips:
        emotion = parse_clip(name)["emotion"]
        for frame in iter_frames(cfg.actor_dir(actor) / f"{name}.mp4"):
            vw.write(cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA))
            rows.append(f"{i},{emotion},{name}")
            i += 1
    vw.release()
    tmp.replace(video)
    truth_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"{i} frames ({i / sim['fps'] / 60:.1f} min) -> {video}")
    return video
