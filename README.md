<div align="center">

# Emotion Dynamics

### Facial emotion tracking in video and Markov-chain modelling of emotion transitions

A face in a video is read frame by frame, the noisy per-frame emotions are cleaned
into stable emotion episodes with a minimum-duration hidden Markov model, and the
sequence of episodes is turned into a Markov chain: which emotion follows which,
how long each one lasts, and where the person spends their time in the long run.

<p>
  <img src="https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/OpenCV-YuNet-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV YuNet">
  <img src="https://img.shields.io/badge/ONNX_Runtime-CPU-005CED?logo=onnx&logoColor=white" alt="ONNX Runtime">
  <img src="https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white" alt="pytest">
  <img src="https://img.shields.io/badge/license-MIT-yellow" alt="MIT License">
  <a href="https://emotion-dynamics-markov.vercel.app"><img src="https://img.shields.io/badge/live_demo-Vercel-000000?logo=vercel&logoColor=white" alt="Live demo on Vercel"></a>
</p>

<img src="docs/demo.gif" alt="Web demo: the system tracks a RAVDESS actor's emotion, the transition matrix fills in live, and the truth and system timelines run side by side" width="820">

<sub>Web demo replaying the online system on a 13-minute video of RAVDESS actor 02 (shown at 2× speed).<br>
<b><a href="https://emotion-dynamics-markov.vercel.app">Open the live web demo</a></b></sub>

</div>

---

## Table of contents

- [Overview](#overview)
- [How it works](#how-it-works)
  - [1. Face and emotion recognition](#1-face-and-emotion-recognition)
  - [2. Personal calibration](#2-personal-calibration)
  - [3. Temporal smoothing](#3-temporal-smoothing)
  - [4. The Markov chain](#4-the-markov-chain)
  - [5. Online decoding](#5-online-decoding)
- [Evaluation](#evaluation)
- [Results](#results)
- [Demos](#demos)
- [Getting started](#getting-started)
- [Project structure](#project-structure)
- [Configuration](#configuration)
- [Testing](#testing)
- [Limitations](#limitations)
- [Data and model sources](#data-and-model-sources)
- [References](#references)
- [Citation](#citation)
- [License](#license)

---

## Overview

Emotion recognition models answer *"what does this face show right now?"*. This
project asks a dynamic question instead: **how does a person's emotional state
evolve over time?** The state space is the seven basic emotions

`neutral · happy · surprised · sad · angry · disgust · fearful`

and the person moves between them. That is a discrete-state stochastic process, and
the natural model for it is a Markov chain. Its parameters answer the question
directly and can be read off and explained:

| Quantity | Meaning |
|---|---|
| Transition matrix **P** | `P[i, j]`: probability that emotion *j* comes after emotion *i* |
| Mean dwell time | how long each emotion lasts, in seconds |
| Stationary distribution **π** | long-run share of episodes, and with dwell times, of time |
| Next-emotion forecast | row *i* of **P**: what most likely comes next |

The hard part is the input. A frame-level classifier flickers: while a person
speaks, their face passes through shapes that look like other emotions for a few
frames. Counting transitions on raw predictions would produce hundreds of false
transitions and a meaningless matrix. The pipeline therefore has five stages:

```
video ─► 1 face + emotion recognition ─► 2 personal calibration ─► 3 minimum-duration HMM
                (YuNet + HSEmotion)        (neutral baseline +        (removes flicker,
                 8 logits / frame           softmax adapter)           stable episodes)
                                                                              │
          5 online decoding (fixed lag) ◄─── 4 Markov chain: P, dwell, π ◄────┘
```

Everything runs on a CPU, with two pretrained ONNX models (232 KB and 16 MB) and a
few hundred lines of NumPy. Recognition, the slowest stage, processed the 40,372
frames of the 360 clips (1280 × 720) in 20 minutes on a laptop CPU, about 34 frames
per second; the Markov and HMM stages take milliseconds.

---

## How it works

### 1. Face and emotion recognition

`recognition.py`. For every frame:

- **YuNet** (OpenCV Zoo) finds faces on a frame downscaled to 640 px wide; detections
  below a confidence of 0.8 are dropped and the largest face is kept.
- The face is cropped with a 10 % margin, resized to 224 × 224 and normalised.
- **HSEmotion** (EfficientNet-B0 trained on AffectNet) returns 8 raw scores
  (logits). They are reordered to one fixed label order and cached per clip
  (`features.py`), so later stages never decode the videos again.

### 2. Personal calibration

`adapter.py`. A pretrained model sees each face through its own biases: a person's
resting face may already score high on *angry* or *disgust*. Two steps fix that:

1. **Baseline.** The person's mean logits over one short neutral clip are subtracted
   from every frame. This needs nothing but a few seconds of the person's resting face.
2. **Adapter.** A class-balanced multinomial logistic regression with L2 maps the 8
   baseline-corrected logits to the 7 states. It is trained on *other* people only,
   so a new person needs no labelled data.

*Contempt* is not a state: RAVDESS has no contempt clips, so it stays an input
feature only. RAVDESS's *calm* is merged into *neutral*.

### 3. Temporal smoothing

`hmm.py`. The per-frame probabilities are treated as emissions of a hidden Markov
model and decoded with Viterbi.

- **Plain HMM.** A sticky transition matrix (stay probability `1 − 1/(2·fps)`, an
  expected episode of 2 s) already removes most flicker. But a plain HMM has a
  geometric dwell time, whose most likely length is a single frame, so short
  `A → X → A` jumps survive.
- **Minimum-duration HMM.** Each emotion is expanded into a chain of `N` sub-states
  that must be visited in order (`N` = 3 s × fps). An emotion that is entered must
  last at least 3 seconds; only its last sub-state can self-loop or leave. This is an
  explicit-duration, semi-Markov style model decoded with the same Viterbi recursion.
  With `N = 1` it reduces to the plain HMM (checked in the tests).

### 4. The Markov chain

`markov.py`. The decoded sequence is split into episodes (runs of one emotion).

- **Transition matrix.** Episode-to-episode transitions are counted and each row is
  normalised. This is the *embedded jump chain*: the diagonal is zero, because an
  emotion does not transition to itself; how long it stays is modelled separately.
- **Mean dwell time** per emotion, from the episode lengths.
- **Stationary distribution** `π = πP`, the left eigenvector for eigenvalue 1.
- **Long-run time share**: `π_i × dwell_i`, normalised. This is how the jump chain and
  the dwell times combine into the share of time spent in each emotion.

### 5. Online decoding

`tracking.py`. Viterbi looks at the whole sequence; a live system cannot. The
`LaggedTracker` re-runs the minimum-duration decoder every 15 frames over the last
20 s and **commits** the states of frames older than a fixed lag (4 s). Committed
states never change, and transitions are counted only from them. Both demos show the
video 4 s late, so the face on screen and the decision belong to the same moment.

---

## Evaluation

There is no video dataset with frame-accurate labels of spontaneous emotion
transitions, and there is no way to check an estimated transition matrix without
knowing the true one. So the evaluation builds videos whose dynamics are known
exactly (`simulation.py`):

1. A ground-truth jump chain `P_TRUE` over the 7 emotions is fixed.
2. 150 emotion episodes are sampled from it.
3. Each episode is filled with 1 or 2 random clips of that emotion from one RAVDESS
   actor, and the clips are concatenated. The result is a 13-minute "video" of one
   person with 149 true transitions and a known emotion on every frame.
4. The system decodes it and estimates the chain, which is compared with the chain
   counted from the true sequence.

**Leave-one-actor-out** (`evaluate.py`): each of the 6 actors (3 male, 3 female) is
the test person in turn, with the adapter trained on the other 5. The test person
contributes only their neutral calibration clip, which is never part of the video.

Metrics: frame accuracy; number of detected transitions; mean absolute error of the
off-diagonal matrix cells (percentage points) next to the error of a know-nothing
uniform matrix; Pearson *r* between estimated and true cells; and in how many of the
7 rows the most likely next emotion is right.

---

## Results

Mean over the 6 held-out actors (`outputs/evaluation.csv`):

| Decoding | Frame accuracy (%) | Transitions found (true: 149) | Matrix error (pp) | Matrix *r* | Next emotion right |
|---|---:|---:|---:|---:|---:|
| Per-frame argmax | 68.6 ± 2.5 | 2088 | 13.9 ± 1.5 | 0.39 ± 0.08 | 1.8 / 7 |
| HMM Viterbi | 76.5 ± 2.6 | 302 | 12.1 ± 1.6 | 0.44 ± 0.18 | 3.3 / 7 |
| **Minimum-duration HMM (offline)** | **82.7 ± 4.0** | **154** | **7.2 ± 1.6** | **0.77 ± 0.10** | **5.0 / 7** |
| **Minimum-duration HMM (online, 4 s lag)** | **82.7 ± 4.1** | **169** | **7.6 ± 1.2** | **0.75 ± 0.08** | **5.2 / 7** |

A uniform matrix that knows nothing scores a matrix error of 12.8 pp.

- **Raw predictions are worse than knowing nothing.** Per-frame argmax is right on
  69 % of frames, but its flicker produces about 14 times too many transitions, and
  the resulting matrix (13.9 pp) is further from the truth than a uniform guess (12.8 pp).
- **A plain HMM is not enough.** It removes most of the flicker (302 transitions
  instead of 2088) but still finds twice the true number, and the matrix barely
  improves (*r* = 0.44).
- **The minimum-duration HMM recovers the dynamics.** It finds almost exactly the
  true number of transitions (154 vs 149), cuts the matrix error to 7.2 pp, and its
  matrix correlates with the true one at *r* = 0.77; the most likely next emotion is
  right in 5 of 7 rows.
- **Going online costs almost nothing.** With decisions committed 4 s late, every
  metric stays within the actor-to-actor spread of the offline decoder.
- Per actor, frame accuracy ranges from 77 % (actor 12) to 87 % (actor 02) and *r*
  from 0.61 to 0.89.

<p align="center">
  <img src="docs/figures/ablation.png" alt="Frame accuracy, matrix correlation and number of detected transitions for the four decoding variants" width="900">
</p>

For the demo actor (02), the decoded timeline against the truth, and the estimated
transition matrix against the true one:

<p align="center">
  <img src="docs/figures/timeline.png" alt="First two minutes: per-frame predictions flicker, the minimum-duration decoder follows the ground truth" width="900">
</p>
<p align="center">
  <img src="docs/figures/transition_matrices.png" alt="True and estimated 7x7 transition matrices side by side" width="900">
</p>
<p align="center">
  <img src="docs/figures/state_graph.png" alt="Estimated transition graph: edges with probability at least 0.15" width="440">
  <img src="docs/figures/dwell_and_share.png" alt="Mean dwell time and long-run time share per emotion, truth and system" width="440">
</p>

---

## Demos

Both demos run the same online system (adapter trained without the shown actor,
minimum-duration decoder, 4 s lag) on a video built like the evaluation videos.

**Web demo** (`web/`, live at <https://emotion-dynamics-markov.vercel.app>). A static page that replays a precomputed run frame by frame:
video with the face box and the committed emotion, per-frame probabilities, the
transition matrix filling in as transitions are committed, the next-emotion forecast
from the current row, running accuracy, and a 60-second truth/system timeline.
Space plays and pauses, the arrow keys jump 5 s, `1` `2` `4` set the speed.

**Desktop live demo** (`live.py`). An OpenCV window that runs recognition live, first
calibrating on the person's neutral clip. It also accepts any video of one person:

```bash
emotion-dynamics live --video talk.mp4 --calib talk_neutral.mp4
```

For a new person the adapter trained on all 6 actors is used.

---

## Getting started

```bash
git clone https://github.com/ramizallahverdiyev/Emotion-Dynamics-Markov.git
cd Emotion-Dynamics-Markov
python -m venv .venv && . .venv/Scripts/activate      # POSIX: . .venv/bin/activate
pip install -e ".[dev]"
```

Then run the pipeline. Every stage reads `configs/default.yaml` (or `--config <file>`).

```bash
emotion-dynamics download-models   # YuNet + HSEmotion ONNX, SHA-256 verified (16 MB)
emotion-dynamics download-data     # RAVDESS, 6 actors (~570 MB zip each, 60 clips kept)
emotion-dynamics extract           # per-frame logits of all 360 clips -> outputs/cache/
emotion-dynamics train             # 6 leave-one-out adapters + 1 on all actors -> models/
emotion-dynamics evaluate          # leave-one-actor-out -> outputs/evaluation.csv
emotion-dynamics figures           # -> outputs/figures/

emotion-dynamics demo-video        # actor 02's evaluation video -> outputs/demo/
emotion-dynamics web-export        # run the online system on it -> web/data.js, web/demo.mp4
emotion-dynamics serve             # open the web demo at http://127.0.0.1:8611
emotion-dynamics live              # or the desktop demo
```

`web-export` re-encodes the video to H.264 for browsers and needs `ffmpeg` on the
PATH. `python -m emotion_dynamics <command>` works as well.

---

## Project structure

```
Emotion-Dynamics-Markov/
├── src/emotion_dynamics/
│   ├── cli.py            # `emotion-dynamics <command>`
│   ├── config.py         # YAML config, paths resolved against the repo root
│   ├── labels.py         # label orders, RAVDESS file-name parsing
│   ├── download.py       # model weights (checksummed) and RAVDESS from Zenodo
│   ├── recognition.py    # YuNet face detection + HSEmotion logits
│   ├── features.py       # per-frame logit cache
│   ├── adapter.py        # neutral baseline + softmax-regression adapter
│   ├── hmm.py            # Viterbi and minimum-duration Viterbi
│   ├── markov.py         # episodes, transition matrix, stationary, dwell, time share
│   ├── tracking.py       # online decoder with a fixed lag
│   ├── simulation.py     # synthetic videos from a known chain
│   ├── evaluate.py       # leave-one-actor-out evaluation
│   ├── figures.py        # result figures
│   ├── demo_video.py     # render a synthetic sequence as a video
│   ├── web_export.py     # precompute the web demo
│   ├── serve.py          # local server with HTTP Range support
│   ├── live.py           # desktop live demo
│   └── dashboard.py      # desktop demo layout
├── web/                  # static web demo, served by Vercel (vercel.json)
├── configs/default.yaml  # every tunable parameter
├── tests/                # pytest, no data or weights needed
├── docs/                 # README figures and demo GIF
├── data/                 # RAVDESS (gitignored)
├── models/               # ONNX weights and adapters (gitignored)
├── outputs/              # cache, evaluation, figures, demo video (gitignored)
├── pyproject.toml  requirements.txt  CITATION.cff  LICENSE
```

---

## Configuration

`configs/default.yaml` holds every parameter: actors, detector threshold and crop
margin, adapter regularisation, the simulation (episodes, seed, fps), the minimum
episode length (3 s) and expected dwell (2 s), and the online lag, window and step.
Copy it to `configs/local.yaml` (gitignored) to experiment, and pass
`--config configs/local.yaml` to any command.

---

## Testing

```bash
pytest
```

24 tests cover the Markov estimates against hand-computed values, the decoders
(minimum duration 1 equals plain Viterbi, episodes are never shorter than the
minimum, smoothing beats the raw argmax), the online tracker (commits every frame,
matches the offline decoder on one window), the adapter, the simulation and the
config. They use synthetic probabilities and a fake logit cache, so they need
neither the dataset nor the model weights.

---

## Limitations

- **Acted, not spontaneous, emotion.** RAVDESS actors pose each emotion while
  speaking one sentence. The evaluation videos are concatenations of such clips, so
  transitions are instantaneous cuts, and the true chain is one chosen for the test.
- **Six actors.** The adapter is trained on five people at a time; results vary by
  person (see the standard deviations in `outputs/evaluation.csv`).
- **One face, frontal, good light.** The largest face is tracked; there is no
  identity tracking across several people.
- **Minimum duration is a prior.** A 3 s minimum suits these clips (the shortest is
  about 3.1 s); emotions shorter than that are merged into their neighbours.
- **First-order Markov assumption.** The next emotion depends only on the current
  one. With about 150 transitions per video, a second-order chain (343 cells) or a
  learned sequence model would be under-determined.

---

## Data and model sources

| Resource | Used for | License |
|---|---|---|
| [RAVDESS](https://zenodo.org/records/1188976), video-only speech clips of actors 01, 02, 06, 07, 08, 12 | adapter training, evaluation, demos | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) `face_detection_yunet_2023mar.onnx` | face detection | MIT |
| [HSEmotion / EmotiEffLib](https://github.com/sb-ai-lab/EmotiEffLib) `enet_b0_8_best_vgaf.onnx` | 8-class emotion logits | Apache-2.0 |

Neither the dataset nor the weights are redistributed here; the `download-*`
commands fetch them from the original sources. The demo GIF and figures show
RAVDESS actor 02 and are shared under the dataset's CC BY-NC-SA 4.0 terms, for
non-commercial use with attribution.

Built with [NumPy](https://numpy.org), [OpenCV](https://opencv.org),
[ONNX Runtime](https://onnxruntime.ai), [pandas](https://pandas.pydata.org),
[Matplotlib](https://matplotlib.org), [NetworkX](https://networkx.org) and
[Pillow](https://python-pillow.org). Colours: Paul Tol's colour-blind-safe
*muted* scheme.

---

## References

1. Livingstone, S. R., & Russo, F. A. (2018). The Ryerson Audio-Visual Database of
   Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal
   expressions in North American English. *PLoS ONE, 13*(5), e0196391.
   https://doi.org/10.1371/journal.pone.0196391
2. Savchenko, A. V., Savchenko, L. V., & Makarov, I. (2022). Classifying emotions and
   engagement in online learning based on a single facial expression recognition
   neural network. *IEEE Transactions on Affective Computing, 13*(4), 2132–2143.
   https://doi.org/10.1109/TAFFC.2022.3188390
3. Mollahosseini, A., Hasani, B., & Mahoor, M. H. (2019). AffectNet: A database for
   facial expression, valence, and arousal computing in the wild. *IEEE Transactions
   on Affective Computing, 10*(1), 18–31. https://doi.org/10.1109/TAFFC.2017.2740923
4. Wu, W., Peng, H., & Yu, S. (2023). YuNet: A tiny millisecond-level face detector.
   *Machine Intelligence Research, 20*(5), 656–665.
   https://doi.org/10.1007/s11633-023-1423-y
5. Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications
   in speech recognition. *Proceedings of the IEEE, 77*(2), 257–286.
   https://doi.org/10.1109/5.18626
6. Viterbi, A. (1967). Error bounds for convolutional codes and an asymptotically
   optimum decoding algorithm. *IEEE Transactions on Information Theory, 13*(2),
   260–269. https://doi.org/10.1109/TIT.1967.1054010
7. Yu, S.-Z. (2010). Hidden semi-Markov models. *Artificial Intelligence, 174*(2),
   215–243. https://doi.org/10.1016/j.artint.2009.11.011

---

## Citation

If this project is useful to you, please cite it with the metadata in
[`CITATION.cff`](CITATION.cff) (GitHub's *Cite this repository* button), and cite
RAVDESS and the models above.

---

## License

[MIT](LICENSE) © 2026 Ramiz Allahverdiyev. The license covers the code in this
repository only. RAVDESS, the YuNet and HSEmotion weights, and any image or video
derived from RAVDESS keep their own licenses (see
[Data and model sources](#data-and-model-sources)).
