"""Frame-level face detection (YuNet) and emotion recognition (HSEmotion)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from emotion_dynamics.labels import HSEMOTION_LABELS, LABELS

DETECTOR_FILE = "face_detection_yunet_2023mar.onnx"
EMOTION_FILE = "enet_b0_8_best_vgaf.onnx"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - x.max(axis, keepdims=True))
    return e / e.sum(axis, keepdims=True)


class EmotionRecognizer:
    """Detect the largest face in a frame and return 8 raw emotion scores (logits).

    Logits are reordered to :data:`emotion_dynamics.labels.LABELS`.
    """

    def __init__(self, models_dir: str | Path, face_score: float = 0.8,
                 crop_margin: float = 0.1, detect_width: int = 640):
        models_dir = Path(models_dir)
        for f in (DETECTOR_FILE, EMOTION_FILE):
            if not (models_dir / f).exists():
                raise FileNotFoundError(f"{models_dir / f} is missing: run "
                                        "`emotion-dynamics download-models` first")
        # Load from bytes: OpenCV cannot open model paths containing non-ASCII characters.
        buf = np.frombuffer((models_dir / DETECTOR_FILE).read_bytes(), np.uint8)
        self.detector = cv2.FaceDetectorYN.create("onnx", buf, np.array([], np.uint8),
                                                  (320, 320), face_score)
        self.session = ort.InferenceSession((models_dir / EMOTION_FILE).read_bytes(),
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.order = [HSEMOTION_LABELS.index(label) for label in LABELS]
        self.margin = crop_margin
        self.detect_width = detect_width

    def detect(self, frame: np.ndarray) -> tuple[int, int, int, int] | None:
        """Box ``(x, y, w, h)`` of the largest face, or ``None``."""
        h, w = frame.shape[:2]
        s = min(1.0, self.detect_width / w)
        small = cv2.resize(frame, (int(w * s), int(h * s))) if s < 1 else frame
        self.detector.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.detector.detect(small)
        if faces is None or len(faces) == 0:
            return None
        x, y, bw, bh = max(faces, key=lambda f: f[2] * f[3])[:4] / s
        return int(x), int(y), int(bw), int(bh)

    def _crop(self, frame: np.ndarray, box) -> np.ndarray:
        x, y, w, h = box
        m = int(self.margin * max(w, h))
        H, W = frame.shape[:2]
        return frame[max(0, y - m):min(H, y + h + m), max(0, x - m):min(W, x + w + m)]

    @staticmethod
    def _prepare(face: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (224, 224)).astype(np.float32) / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return x.transpose(2, 0, 1)[None].astype(np.float32)

    def logits(self, frame: np.ndarray, box) -> np.ndarray:
        """Raw scores (before softmax) for one face, in ``LABELS`` order."""
        x = self._prepare(self._crop(frame, box))
        return self.session.run(None, {self.input_name: x})[0][0][self.order]

    def frame_logits(self, frame: np.ndarray):
        """``(box, logits)`` for a frame; ``(None, None)`` when no face is found."""
        box = self.detect(frame)
        return (box, self.logits(frame, box)) if box else (None, None)


def iter_frames(path: str | Path):
    """Yield the frames of a video file."""
    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    finally:
        cap.release()


def video_fps(path: str | Path, default: float = 30.0) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or default
    cap.release()
    return fps


def baseline_logits(rec: EmotionRecognizer, calib_video: str | Path) -> np.ndarray:
    """Mean logits over the faces of a person's neutral calibration clip."""
    zs = [z for _, z in (rec.frame_logits(f) for f in iter_frames(calib_video)) if z is not None]
    if not zs:
        raise RuntimeError(f"no face found in calibration clip {calib_video}")
    return np.mean(zs, 0)
