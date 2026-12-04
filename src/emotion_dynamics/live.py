"""Desktop live demo: plays a video, tracks the emotion and builds the Markov chain live.

1. Calibration: the person's neutral clip is played and their resting face is learned.
2. Every frame of the main video is recognised (HSEmotion + adapter trained without
   this person) and fed to the online minimum-duration decoder (``LaggedTracker``).
   The video is shown ``lag`` seconds late, so the face on screen and the committed
   decision belong to the same moment.

Keys: space = pause, F = fast mode (redraws less often), Q / Esc = quit.
"""
from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from emotion_dynamics.adapter import load_or_train
from emotion_dynamics.dashboard import H, VW, W, Dashboard
from emotion_dynamics.features import make_recognizer
from emotion_dynamics.labels import STATES, calibration_clip
from emotion_dynamics.tracking import LaggedTracker


def read_truth(path) -> np.ndarray | None:
    if not path or not Path(path).exists():
        return None
    lines = Path(path).read_text(encoding="utf-8").splitlines()[1:]
    return np.array([STATES.index(line.split(",")[1]) for line in lines if line])


class Engine:
    """Recognition + lagged tracking; frames are queued until their state is committed."""

    def __init__(self, rec, adapter, baseline, tracker):
        self.rec, self.ad, self.baseline, self.tracker = rec, adapter, baseline, tracker
        self.queue: deque = deque()
        self.shown = 0

    def feed(self, frame):
        box, z = self.rec.frame_logits(frame)
        probs = self.ad.predict_proba(z, self.baseline)[0] if z is not None else None
        self.tracker.update(probs)
        s = VW / frame.shape[1]
        small = cv2.resize(frame, (VW, int(frame.shape[0] * s)))
        sbox = tuple(int(v * s) for v in box) if box else None
        self.queue.append((small, sbox, probs))

    def ready(self):
        if self.queue and self.shown < len(self.tracker.committed):
            item = self.queue.popleft()
            st = self.tracker.committed[self.shown]
            self.shown += 1
            return (*item, st, self.shown - 1)
        return None


def run(cfg, video, calib, truth_path=None, actor=None, lag=None, save_to=None):
    sm, lv = cfg["smoothing"], cfg["live"]
    lag = lag if lag is not None else lv["lag_s"]
    rec = make_recognizer(cfg)
    adapter = load_or_train(cfg, actor)  # actor=None: a new person, use every actor
    truth = read_truth(truth_path)
    label = f"RAVDESS actor {actor}" if actor else Path(video).name
    win = "Emotion dynamics"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, W, H)

    cap = cv2.VideoCapture(str(calib))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dash = Dashboard(fps, None, label, lag)
    zs = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        box, z = rec.frame_logits(frame)
        if z is not None:
            zs.append(z)
        cv2.imshow(win, dash.draw(frame, box, None, None, 0, "Calibrating: learning the resting face",
                                  f"{len(zs)} frames"))
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            return
    cap.release()
    if not zs:
        raise RuntimeError("no face found in the calibration clip")
    baseline = np.mean(zs, 0)

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tracker = LaggedTracker(fps, sm["min_duration_s"], lag, lv["window_s"], lv["step"],
                            1 / (sm["expected_dwell_s"] * fps))
    eng = Engine(rec, adapter, baseline, tracker)
    dash = Dashboard(fps, truth, label, lag)
    paused, fast, img, ended = False, False, None, False
    t_start, n_shown = None, 0
    while True:
        if not paused:
            if not ended:
                ok, frame = cap.read()
                if ok:
                    eng.feed(frame)
                else:
                    ended = True
                    tracker.finish()
            item = eng.ready()
            if item is None:
                if ended:
                    break
                if eng.shown == 0 and eng.queue:
                    img = dash.draw(eng.queue[-1][0], eng.queue[-1][1], None, None, 0, "Buffering",
                                    f"{len(eng.queue) / fps:.1f} / {lag:g} s")
                    cv2.imshow(win, img)
                    cv2.waitKey(1)
                continue
            frame, box, probs, st, idx = item
            dash.hist.append(st)
            if truth is not None and idx < len(truth):
                dash.correct += int(st == truth[idx])
            if t_start is None:
                t_start = time.time()
            n_shown += 1
            if idx % (15 if fast else 1) == 0:
                img = dash.draw(frame, box, probs, tracker, idx, None, "FAST MODE" if fast else None)
                cv2.imshow(win, img)
            wait = 1 if fast else max(1, int(1000 * (n_shown / fps - (time.time() - t_start))))
        else:
            wait = 50
        key = cv2.waitKey(wait) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused
        if key in (ord("f"), ord("F")):
            fast = not fast
        if key in (ord(" "), ord("f"), ord("F")) and t_start is not None:
            t_start = time.time() - n_shown / fps
    cap.release()
    if img is not None and save_to:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".png", img)[1].tofile(str(save_to))
        print("last frame saved:", save_to)
    if truth is not None and dash.hist:
        print(f"{len(dash.hist)} frames, accuracy {100 * dash.correct / len(dash.hist):.1f}%, "
              f"{int(tracker.counts.sum())} transitions")
    cv2.destroyAllWindows()


def default_inputs(cfg, actor):
    from emotion_dynamics.demo_video import demo_paths
    video, truth = demo_paths(cfg, actor)
    calib = cfg.actor_dir(actor) / f"{calibration_clip(actor)}.mp4"
    return video, calib, truth
