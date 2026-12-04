"""Leave-one-actor-out evaluation of the whole system.

For every actor in turn: train the adapter on the other actors, build the actor's
synthetic video (``simulation.py``), decode it with each variant, estimate the
transition matrix and compare it with the matrix of the true sequence.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from emotion_dynamics.adapter import train_excluding
from emotion_dynamics.hmm import viterbi, viterbi_min_duration
from emotion_dynamics.labels import K
from emotion_dynamics.markov import (episodes, matrix_correlation, matrix_error, mean_dwell,
                                     next_state_hits, stationary, time_share,
                                     transition_counts, transition_matrix)
from emotion_dynamics.simulation import P_TRUE, build_sequence, rng_for
from emotion_dynamics.tracking import LaggedTracker

VARIANTS = {
    "raw": "Per-frame argmax (no smoothing)",
    "hmm": "HMM Viterbi",
    "min_duration": "Minimum-duration Viterbi (offline)",
    "online": "Minimum-duration Viterbi, online with lag",
}


def decode_all(p: np.ndarray, cfg) -> dict[str, np.ndarray]:
    fps = cfg["simulation"]["fps"]
    sm, lv = cfg["smoothing"], cfg["live"]
    switch = 1 / (sm["expected_dwell_s"] * fps)
    tr = LaggedTracker(fps, sm["min_duration_s"], lv["lag_s"], lv["window_s"], lv["step"], switch)
    for row in p:
        tr.update(row)
    tr.finish()
    return {
        "raw": p.argmax(1),
        "hmm": viterbi(p, 1 - switch),
        "min_duration": viterbi_min_duration(p, int(sm["min_duration_s"] * fps), switch),
        "online": np.array(tr.committed),
    }


def evaluate_actor(cfg, actor: str) -> tuple[list[dict], dict]:
    sim = cfg["simulation"]
    fps = sim["fps"]
    adapter = train_excluding(cfg, actor)
    z, truth, baseline, clips = build_sequence(cfg.cache_file(actor), actor,
                                               rng_for(sim["seed"], actor), sim["episodes"])
    p = adapter.predict_proba(z, baseline)
    P_obs = transition_matrix(transition_counts(truth))
    uniform = np.full((K, K), 1 / (K - 1))
    np.fill_diagonal(uniform, 0)

    rows, arrays = [], {"truth": truth, "probs": p, "P_true": P_TRUE, "P_obs": P_obs,
                        "fps": fps, "clips": np.array(clips)}
    for key, seq in decode_all(p, cfg).items():
        P = transition_matrix(transition_counts(seq))
        arrays[f"seq_{key}"], arrays[f"P_{key}"] = seq, P
        rows.append({
            "actor": actor, "variant": key,
            "frame_accuracy": 100 * float(np.mean(seq == truth)),
            "transitions": len(episodes(seq)) - 1,
            "true_transitions": len(episodes(truth)) - 1,
            "matrix_error_pp": matrix_error(P, P_obs),
            "uniform_error_pp": matrix_error(uniform, P_obs),
            "matrix_r": matrix_correlation(P, P_obs),
            "next_state_hits": next_state_hits(P, P_obs),
        })
    best = arrays["seq_min_duration"]
    arrays["dwell_true"], arrays["dwell_sys"] = mean_dwell(truth, fps), mean_dwell(best, fps)
    arrays["share_true"] = time_share(stationary(P_obs), arrays["dwell_true"])
    arrays["share_sys"] = time_share(stationary(arrays["P_min_duration"]), arrays["dwell_sys"])
    return rows, arrays


def run(cfg) -> pd.DataFrame:
    out = cfg.outputs_dir / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for actor in cfg.actors:
        r, arrays = evaluate_actor(cfg, actor)
        np.savez_compressed(out / f"actor_{actor}.npz", **arrays)
        rows += r
        best = next(x for x in r if x["variant"] == "min_duration")
        print(f"actor {actor}: {len(arrays['truth'])} frames, "
              f"frame accuracy {best['frame_accuracy']:.1f}%, "
              f"matrix error {best['matrix_error_pp']:.1f} pp, r={best['matrix_r']:.2f}",
              flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(cfg.outputs_dir / "evaluation.csv", index=False)
    return df


def summary(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["frame_accuracy", "transitions", "true_transitions", "matrix_error_pp",
            "uniform_error_pp", "matrix_r", "next_state_hits"]
    s = df.groupby("variant")[cols].mean().reindex(list(VARIANTS))
    s.index = [VARIANTS[v] for v in s.index]
    return s.round(2)
