"""Emotion label sets and RAVDESS file-name parsing."""
from __future__ import annotations

from pathlib import Path

# Unified order of the 8 raw recognizer outputs (logits are always stored in this order).
LABELS = ["neutral", "happy", "surprised", "sad", "angry", "disgust", "fearful", "contempt"]

# Markov states: the 7 basic emotions. RAVDESS has no "contempt", so it is not a state.
STATES = ["neutral", "happy", "surprised", "sad", "angry", "disgust", "fearful"]
K = len(STATES)

# Output order of the HSEmotion 8-class AffectNet model.
HSEMOTION_LABELS = ["angry", "contempt", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]

# RAVDESS emotion code (3rd file-name field) -> state. "calm" (02) is merged into neutral.
RAVDESS_EMOTION = {"01": "neutral", "02": "neutral", "03": "happy", "04": "sad",
                   "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"}


def calibration_clip(actor: str) -> str:
    """Name (without extension) of the actor's neutral clip used for calibration."""
    return f"02-01-01-01-01-01-{actor}"


def parse_clip(name: str) -> dict:
    """Parse a RAVDESS file name such as ``02-01-06-01-02-01-12`` (extension optional)."""
    f = Path(name).stem.split("-")
    if len(f) != 7:
        raise ValueError(f"not a RAVDESS file name: {name!r}")
    return {"modality": f[0], "channel": f[1], "emotion": RAVDESS_EMOTION[f[2]],
            "intensity": f[3], "statement": f[4], "repetition": f[5], "actor": f[6]}


def clip_state(name: str) -> int:
    """State index of a RAVDESS clip."""
    return STATES.index(parse_clip(name)["emotion"])
