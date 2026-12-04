# Models

Gitignored except for this note.

```bash
emotion-dynamics download-models   # pretrained ONNX weights, SHA-256 verified
emotion-dynamics train             # adapters, one per held-out actor
```

| File | What | Source | License |
|---|---|---|---|
| `face_detection_yunet_2023mar.onnx` | YuNet face detector (232 KB) | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT |
| `enet_b0_8_best_vgaf.onnx` | HSEmotion EfficientNet-B0, 8 AffectNet emotions (16 MB) | [EmotiEffLib / HSEmotion](https://github.com/sb-ai-lab/EmotiEffLib) | Apache-2.0 |
| `adapter_excl<XX>.npz` | Softmax-regression adapter trained on every actor except XX | `emotion-dynamics train` | MIT (this repo) |
