"""Precompute the web demo: run the full online system on the demo video, frame by frame.

Writes ``web/data.js`` (``window.DATA = {...}``) and ``web/demo.mp4``. OpenCV writes
MPEG-4 Part 2, which browsers cannot play, so the video is re-encoded to H.264 with
``ffmpeg`` (must be on PATH). Per frame: face box (in video pixels, -1 if none), the adapter's
7 probabilities (0..100, before smoothing), the committed state, and the true state.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from emotion_dynamics.adapter import load_or_train
from emotion_dynamics.demo_video import demo_paths
from emotion_dynamics.features import make_recognizer
from emotion_dynamics.labels import STATES, calibration_clip
from emotion_dynamics.recognition import baseline_logits, iter_frames, video_fps
from emotion_dynamics.tracking import LaggedTracker


def to_h264(src: Path, dst: Path, width: int = 640, crf: int = 26) -> None:
    """Browser-playable H.264 copy, downscaled to ``width`` (face boxes stay in source pixels)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH: it is needed to make a browser-playable video")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-an",
                    "-vf", f"scale={width}:-2", "-c:v", "libx264", "-preset", "slow",
                    "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)],
                   check=True)


def export(cfg, actor: str) -> None:
    video, truth_csv = demo_paths(cfg, actor)
    if not video.exists():
        raise FileNotFoundError(f"{video} is missing: run `emotion-dynamics demo-video` first")
    rec = make_recognizer(cfg)
    adapter = load_or_train(cfg, actor)
    baseline = baseline_logits(rec, cfg.actor_dir(actor) / f"{calibration_clip(actor)}.mp4")
    truth = [STATES.index(line.split(",")[1])
             for line in truth_csv.read_text(encoding="utf-8").splitlines()[1:] if line]

    fps = video_fps(video)
    sm, lv = cfg["smoothing"], cfg["live"]
    tr = LaggedTracker(fps, sm["min_duration_s"], lv["lag_s"], lv["window_s"], lv["step"],
                       1 / (sm["expected_dwell_s"] * fps))
    boxes, probs, n = [], [], 0
    for frame in iter_frames(video):
        box, z = rec.frame_logits(frame)
        p = adapter.predict_proba(z, baseline)[0] if z is not None else None
        tr.update(p)
        boxes += list(box) if box else [-1, -1, -1, -1]
        probs += [int(round(100 * v)) for v in p] if p is not None else [-1] * len(STATES)
        n += 1
        if n % 2000 == 0:
            print(n, "frames", flush=True)
    tr.finish()
    states = tr.committed[:n]
    data = {"fps": fps, "n": n, "names": STATES, "actor": actor,
            "width": cfg["demo"]["width"], "height": cfg["demo"]["height"],
            "box": boxes, "prob": probs, "sys": states, "truth": truth[:n]}
    web = cfg.web_dir
    (web / "data.js").write_text("window.DATA=" + json.dumps(data, separators=(",", ":")) + ";",
                                 encoding="utf-8")
    dm = cfg["demo"]
    to_h264(video, web / "demo.mp4", dm.get("web_width", 640), dm.get("web_crf", 26))
    acc = 100 * np.mean(np.array(states) == np.array(truth[:n]))
    print(f"{n} frames, accuracy {acc:.1f}%, {int(tr.counts.sum())} transitions -> {web}")
