# Data

This folder is gitignored except for this note. The project uses the
**RAVDESS** dataset (Livingstone & Russo, 2018), released under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) on
[Zenodo](https://zenodo.org/records/1188976).

```bash
emotion-dynamics download-data            # actors from configs/default.yaml
emotion-dynamics download-data --actors 02 06
```

Each `Video_Speech_Actor_XX.zip` (~570 MB) is downloaded to `data/raw/`, and only
the video-only speech clips (`02-01-*.mp4`, 60 per actor) are extracted to
`data/ravdess/Actor_XX/`.

## File names

`02-01-06-01-02-01-12.mp4` has seven fields:

| # | Field | Values |
|---|---|---|
| 1 | Modality | 01 full AV, **02 video-only**, 03 audio-only |
| 2 | Vocal channel | **01 speech**, 02 song |
| 3 | Emotion | 01 neutral, 02 calm, 03 happy, 04 sad, 05 angry, 06 fearful, 07 disgust, 08 surprised |
| 4 | Intensity | 01 normal, 02 strong (none for neutral) |
| 5 | Statement | 01 "Kids are talking by the door", 02 "Dogs are sitting by the door" |
| 6 | Repetition | 01, 02 |
| 7 | Actor | 01 to 24 (odd male, even female) |

*Calm* is merged into *neutral*. The neutral clip `02-01-01-01-01-01-XX` is held
out as the person's calibration clip and never used for training or evaluation.
