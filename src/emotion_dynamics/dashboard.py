"""Layout of the desktop live demo (1600 x 900).

Static parts (background, cards, titles, legend) are drawn once; each frame only
redraws what changes, and the transition matrix only when it changes.

  header
  [ video + emotion badge  ]   [ live transition matrix ]
  [ per-frame recognition  ]   [ next emotion | stats   ]
  [ timeline: truth / system, last 60 s                 ]
"""
from __future__ import annotations

import cv2
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from emotion_dynamics.labels import K
from emotion_dynamics.style import COLORS, NAMES

W, H = 1600, 900
RGB = [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in COLORS]
BG, CARD, INK, MUTED = (244, 246, 249), (255, 255, 255), (27, 36, 48), (110, 116, 122)
EMPTY = (240, 243, 245)


def _font(size, bold=False):
    path = font_manager.findfont(font_manager.FontProperties(
        family="DejaVu Sans", weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


F = {"title": _font(24, True), "sub": _font(14), "card": _font(16, True), "t": _font(14),
     "tb": _font(14, True), "s": _font(12), "badge": _font(28, True), "big": _font(20, True),
     "cell": _font(13, True)}

C_VIDEO = (20, 76, 840, 556)
C_PROB = (20, 568, 840, 780)
C_MAT = (856, 76, 1580, 556)
C_PRED = (856, 568, 1214, 780)
C_STAT = (1226, 568, 1580, 780)
C_TL = (20, 792, 1580, 886)
VX, VY, VW, VH = 30, 98, 800, 450
MX, MY, CS = 1066, 150, 56
TL_X0, TL_X1 = 110, 1566


def _bgr(rgb):
    return rgb[::-1]


def put_text(img, xy, text, font, color, anchor="la"):
    """Draw text with Pillow on a small patch only (no full-frame conversion)."""
    x, y = xy
    left, top, right, bottom = font.getbbox(text, anchor=anchor)
    x0, y0 = max(0, x + left - 2), max(0, y + top - 2)
    x1, y1 = min(img.shape[1], x + right + 2), min(img.shape[0], y + bottom + 2)
    if x1 <= x0 or y1 <= y0:
        return
    patch = Image.fromarray(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(patch).text((x - x0, y - y0), text, font=font, fill=color, anchor=anchor)
    img[y0:y1, x0:x1] = cv2.cvtColor(np.asarray(patch), cv2.COLOR_RGB2BGR)


class Dashboard:
    def __init__(self, fps, truth, label="", lag=4.0):
        self.fps, self.truth = fps, truth
        self.hist, self.correct = [], 0
        self._static = self._build_static(label, lag)
        self._mat_key, self._mat_img = None, None

    def _build_static(self, label, lag):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.text((24, 18), "Emotion dynamics", font=F["title"], fill=INK)
        x_sub = 24 + F["title"].getlength("Emotion dynamics") + 16
        d.text((x_sub, 27), "facial emotion tracking and a live Markov chain of emotion transitions",
               font=F["sub"], fill=MUTED)
        for i, chip in enumerate([label, f"decisions {lag:g} s behind"]):
            if not chip:
                continue
            w = F["s"].getlength(chip) + 24
            x1 = 1580 - i * 230
            d.rounded_rectangle([x1 - w, 20, x1, 50], 15, fill=(232, 238, 247))
            d.text((x1 - w / 2, 35), chip, font=F["s"], fill=(40, 70, 120), anchor="mm")
        for box in (C_VIDEO, C_PROB, C_MAT, C_PRED, C_STAT, C_TL):
            d.rounded_rectangle([box[0], box[1] + 2, box[2], box[3] + 2], 12, fill=(228, 232, 238))
            d.rounded_rectangle(box, 12, fill=CARD)
        d.text((C_PROB[0] + 14, C_PROB[1] + 10), "Per-frame recognition", font=F["card"], fill=INK)
        d.text((C_PROB[0] + 26 + F["card"].getlength("Per-frame recognition"), C_PROB[1] + 13),
               "this frame, before smoothing",
               font=F["s"], fill=MUTED)
        for k in range(K):
            d.text((C_PROB[0] + 18, C_PROB[1] + 44 + k * 23), NAMES[k], font=F["t"], fill=INK)
        d.text((C_MAT[0] + 14, C_MAT[1] + 10), "Transition matrix (live)", font=F["card"], fill=INK)
        d.text((C_MAT[0] + 26 + F["card"].getlength("Transition matrix (live)"), C_MAT[1] + 13),
               "row: current → column: next emotion",
               font=F["s"], fill=MUTED)
        for i in range(K):
            d.text((MX - 12, MY + i * CS + CS // 2), NAMES[i], font=F["t"], fill=INK, anchor="rm")
            d.text((MX + i * CS + CS // 2, MY - 14), NAMES[i][:3], font=F["s"], fill=INK,
                   anchor="mm")
        d.text((C_PRED[0] + 14, C_PRED[1] + 10), "Next emotion", font=F["card"], fill=INK)
        d.text((C_PRED[0] + 26 + F["card"].getlength("Next emotion"), C_PRED[1] + 13), "forecast",
               font=F["s"], fill=MUTED)
        d.text((C_STAT[0] + 14, C_STAT[1] + 10), "Statistics", font=F["card"], fill=INK)
        d.text((C_TL[0] + 14, C_TL[1] + 8), "Timeline", font=F["card"], fill=INK)
        d.text((C_TL[0] + 26 + F["card"].getlength("Timeline"), C_TL[1] + 11), "last 60 seconds",
               font=F["s"], fill=MUTED)
        x = 560
        for k in range(K):
            d.rounded_rectangle([x, C_TL[1] + 12, x + 13, C_TL[1] + 25], 3, fill=RGB[k])
            d.text((x + 18, C_TL[1] + 18), NAMES[k], font=F["s"], fill=INK, anchor="lm")
            x += 36 + F["s"].getlength(NAMES[k])
        d.text((C_TL[0] + 18, C_TL[1] + 46), "truth", font=F["t"], fill=INK, anchor="lm")
        d.text((C_TL[0] + 18, C_TL[1] + 70), "system", font=F["t"], fill=INK, anchor="lm")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)

    def _matrix(self, P, counts, state):
        key = (counts.tobytes(), state)
        if key == self._mat_key:
            return self._mat_img
        im = Image.new("RGB", (K * CS + 8, K * CS + 8), CARD)
        d = ImageDraw.Draw(im)
        for i in range(K):
            for j in range(K):
                x, y = 4 + j * CS, 4 + i * CS
                if i == j:
                    d.rectangle([x + 2, y + 2, x + CS - 2, y + CS - 2], fill=(238, 240, 243))
                    continue
                v = P[i, j]
                t = min(1.0, v / 0.6)
                col = (int(232 - 205 * t), int(236 - 200 * t), int(235 - 187 * t)) if v > 0 \
                    else (247, 249, 250)
                d.rounded_rectangle([x + 2, y + 2, x + CS - 2, y + CS - 2], 5, fill=col)
                if v > 0:
                    d.text((x + CS / 2, y + CS / 2), f"{v:.2f}", font=F["cell"],
                           fill=(255, 255, 255) if t > 0.5 else INK, anchor="mm")
        if state is not None:
            d.rounded_rectangle([1, 1 + state * CS, K * CS + 6, 7 + (state + 1) * CS - 1], 7,
                                outline=RGB[state], width=3)
        self._mat_key = key
        self._mat_img = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
        return self._mat_img

    def draw(self, frame, box, probs, tracker, idx, title=None, status=None):
        img = self._static.copy()
        h, w = frame.shape[:2]
        s = VW / w
        fr = cv2.resize(frame, (VW, int(h * s)), interpolation=cv2.INTER_AREA)
        img[VY:VY + min(VH, fr.shape[0]), VX:VX + fr.shape[1]] = fr[:VH]
        state = tracker.state if tracker else None
        if box is not None:
            x, y, bw, bh = [int(v * s) for v in box]
            col = _bgr(RGB[state]) if state is not None else (150, 150, 150)
            cv2.rectangle(img, (VX + x, VY + y), (VX + x + bw, VY + y + bh), col, 3, cv2.LINE_AA)
        if state is not None:
            label, dur = NAMES[state], f"{tracker.current_dwell():.1f} s"
            wl = int(F["badge"].getlength(label) + F["t"].getlength(dur) + 46)
            cv2.rectangle(img, (VX + 14, VY + 14), (VX + 14 + wl, VY + 66), _bgr(RGB[state]), -1)
            fg = (255, 255, 255) if state in (3, 6) else INK
            put_text(img, (VX + 28, VY + 40), label, F["badge"], fg, "lm")
            put_text(img, (VX + 14 + wl - 14, VY + 44), dur, F["t"], fg, "rm")
        elif title:
            cv2.rectangle(img, (VX + 14, VY + 14), (VX + 14 + 470, VY + 60), (90, 90, 90), -1)
            put_text(img, (VX + 28, VY + 37), title, F["big"], (255, 255, 255), "lm")
        if status:
            put_text(img, (VX + VW - 12, VY + VH - 14), status, F["t"], (255, 255, 255), "rb")

        bx, by, bmax = C_PROB[0] + 110, C_PROB[1] + 46, 560
        for k in range(K):
            y = by + k * 23
            cv2.rectangle(img, (bx, y + 2), (bx + bmax, y + 15), EMPTY, -1)
            if probs is not None:
                cv2.rectangle(img, (bx, y + 2), (bx + int(bmax * probs[k]), y + 15),
                              _bgr(RGB[k]), -1)
                put_text(img, (bx + bmax + 12, y + 8), f"{100 * probs[k]:.0f}%", F["t"], INK, "lm")

        if tracker is not None:
            m = self._matrix(tracker.P, tracker.counts, state)
            img[MY - 4:MY - 4 + m.shape[0], MX - 4:MX - 4 + m.shape[1]] = m
            put_text(img, (C_MAT[2] - 16, C_MAT[1] + 22),
                     f"committed transitions: {int(tracker.counts.sum())}", F["t"], MUTED, "rm")

        px, py = C_PRED[0] + 16, C_PRED[1] + 48
        if state is not None:
            row = tracker.P[state]
            put_text(img, (px, py), f"after {NAMES[state]} →", F["tb"], INK, "lm")
            if row.sum() > 0:
                for r, j in enumerate(np.argsort(row)[::-1][:3]):
                    y = py + 32 + r * 40
                    put_text(img, (px, y), NAMES[j], F["t"], INK, "lm")
                    cv2.rectangle(img, (px + 90, y - 7), (px + 290, y + 7), EMPTY, -1)
                    cv2.rectangle(img, (px + 90, y - 7), (px + 90 + int(200 * row[j]), y + 7),
                                  _bgr(RGB[j]), -1)
                    put_text(img, (px + 300, y), f"{100 * row[j]:.0f}%", F["tb"], INK, "lm")
            else:
                put_text(img, (px, py + 34), "no transition yet", F["t"], MUTED, "lm")

        sx, sy = C_STAT[0] + 16, C_STAT[1] + 50
        rows = [("time", f"{idx / self.fps / 60:.1f} min")]
        if self.truth is not None and self.hist:
            tr_state = self.truth[min(idx, len(self.truth) - 1)]
            ok = state == tr_state
            rows.append(("true emotion", NAMES[tr_state] + (" · correct" if ok else " · wrong")))
            rows.append(("accuracy", f"{100 * self.correct / len(self.hist):.0f}%"))
        if tracker is not None and state is not None:
            rows.append(("in this emotion", f"{tracker.current_dwell():.1f} s"))
        for r, (k_, v_) in enumerate(rows):
            y = sy + r * 38
            put_text(img, (sx, y), k_, F["t"], MUTED, "lm")
            colr = INK
            if k_ == "true emotion":
                colr = (30, 140, 60) if v_.endswith("correct") else (200, 50, 50)
            put_text(img, (C_STAT[2] - 16, y), v_, F["tb"], colr, "rm")

        n = int(60 * self.fps)
        cols = np.arange(TL_X0, TL_X1)
        frac = (cols - TL_X0) / (TL_X1 - TL_X0)
        cur = len(self.hist) - 1
        fidx = cur - n + (frac * n).astype(int)
        lut = np.array([_bgr(c) for c in RGB] + [EMPTY], np.uint8)
        for seq, y in [(self.truth, C_TL[1] + 38), (np.asarray(self.hist), C_TL[1] + 62)]:
            if seq is None or cur < 0:
                continue
            valid = (fidx >= 0) & (fidx < len(seq))
            st = np.full(len(cols), K)
            st[valid] = np.asarray(seq)[fidx[valid]]
            img[y:y + 18, TL_X0:TL_X1] = lut[st][None, :, :]
        return img
