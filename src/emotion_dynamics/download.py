"""Download the pretrained models and the RAVDESS clips."""
from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

from emotion_dynamics.recognition import DETECTOR_FILE, EMOTION_FILE

MODELS = {
    DETECTOR_FILE: (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
        "face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    EMOTION_FILE: (
        "https://github.com/av-savchenko/face-emotion-recognition/raw/main/models/"
        "affectnet_emotions/onnx/enet_b0_8_best_vgaf.onnx",
        "fa07e841fd06c7a67ee651ea4e6e4a3a2bb5695f47b37a7da50492526f59c898",
    ),
}

RAVDESS_URL = "https://zenodo.org/records/1188976/files/Video_Speech_Actor_{actor}.zip?download=1"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "emotion-dynamics"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.replace(dest)


def download_models(models_dir: Path) -> None:
    for name, (url, digest) in MODELS.items():
        dest = models_dir / name
        if dest.exists() and sha256(dest) == digest:
            print(f"ok       {name}")
            continue
        print(f"download {name}")
        _fetch(url, dest)
        if sha256(dest) != digest:
            dest.unlink()
            raise RuntimeError(f"checksum mismatch for {name}")


def download_ravdess(data_dir: Path, actors: list[str], keep_zip: bool = True) -> None:
    """Fetch ``Video_Speech_Actor_XX.zip`` and extract the video-only clips (``02-01-*``)."""
    raw = data_dir.parent / "raw"
    for actor in actors:
        out = data_dir / f"Actor_{actor}"
        if out.exists() and len(list(out.glob("02-01-*.mp4"))) == 60:
            print(f"ok       Actor_{actor}")
            continue
        zpath = raw / f"Video_Speech_Actor_{actor}.zip"
        if not zpath.exists():
            print(f"download Video_Speech_Actor_{actor}.zip (~570 MB)")
            _fetch(RAVDESS_URL.format(actor=actor), zpath)
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as z:
            for member in z.namelist():
                name = Path(member).name
                if name.startswith("02-01-") and name.endswith(".mp4"):
                    with z.open(member) as src, open(out / name, "wb") as dst:
                        shutil.copyfileobj(src, dst)
        print(f"extract  Actor_{actor}: {len(list(out.glob('02-01-*.mp4')))} clips")
        if not keep_zip:
            zpath.unlink()
