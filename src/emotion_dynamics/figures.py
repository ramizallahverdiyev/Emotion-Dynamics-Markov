"""Result figures from ``outputs/experiments/*.npz`` and ``outputs/evaluation.csv``."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from emotion_dynamics.evaluate import VARIANTS  # noqa: E402
from emotion_dynamics.labels import K  # noqa: E402
from emotion_dynamics.style import COLORS, INK, NAMES  # noqa: E402

plt.rcParams.update({
    "font.size": 12, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "axes.edgecolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
})
SYSTEM, TRUE = "#332288", "#BBBBBB"


def _save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, facecolor="white")
    plt.close(fig)
    print("saved", out / name)


def timeline(R, out, seconds=120):
    fps = float(R["fps"])
    n = int(seconds * fps)
    fig, ax = plt.subplots(figsize=(13, 2.8))
    rows = [("Per-frame argmax", R["seq_raw"][:n]),
            ("Minimum-duration HMM", R["seq_min_duration"][:n]),
            ("Ground truth", R["truth"][:n])]
    for i, (_, seq) in enumerate(rows):
        ax.imshow(seq[None, :], aspect="auto", cmap=ListedColormap(COLORS), vmin=-0.5,
                  vmax=K - 0.5, extent=[0, len(seq) / fps, i, i + 0.8], interpolation="nearest")
    ax.set_ylim(-0.1, len(rows))
    ax.set_yticks([i + 0.4 for i in range(len(rows))], [r[0] for r in rows])
    ax.set_xlabel("time (s)")
    ax.set_title(f"Emotion timeline, first {seconds // 60} minutes")
    ax.legend(handles=[Patch(color=c, label=label) for c, label in zip(COLORS, NAMES)],
              ncol=K, loc="upper center", bbox_to_anchor=(0.5, -0.38))
    _save(fig, out, "timeline.png")


def matrices(R, out):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"wspace": 0.35})
    for ax, P, title in [(axes[0], R["P_obs"], "True transition matrix"),
                         (axes[1], R["P_min_duration"], "Estimated by the system")]:
        im = ax.imshow(np.where(np.eye(K, dtype=bool), np.nan, P), cmap="Blues", vmin=0, vmax=0.6)
        for i in range(K):
            for j in range(K):
                if i != j:
                    ax.text(j, i, f"{P[i, j]:.2f}", ha="center", va="center", fontsize=10,
                            color="white" if P[i, j] > 0.35 else INK)
        ax.set_xticks(range(K), NAMES, rotation=45, ha="right")
        ax.set_yticks(range(K), NAMES)
        ax.set_xlabel("next emotion")
        ax.set_ylabel("current emotion")
        ax.set_title(title)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="transition probability")
    _save(fig, out, "transition_matrices.png")


def state_graph(R, out, threshold=0.15):
    P = R["P_min_duration"]
    G = nx.DiGraph()
    G.add_nodes_from(range(K))
    for i in range(K):
        for j in range(K):
            if i != j and P[i, j] >= threshold:
                G.add_edge(i, j, w=P[i, j])
    pos = nx.circular_layout(G)
    fig, ax = plt.subplots(figsize=(8, 8))
    nx.draw_networkx_nodes(G, pos, node_color=COLORS, node_size=2800, edgecolors=INK, ax=ax)
    nx.draw_networkx_labels(G, pos, {i: NAMES[i] for i in range(K)}, font_size=11,
                            font_color=INK, ax=ax)
    for i in (3, 6):  # dark nodes get white labels
        nx.draw_networkx_labels(G, {i: pos[i]}, {i: NAMES[i]}, font_size=11,
                                font_color="white", ax=ax)
    ws = [G[u][v]["w"] for u, v in G.edges]
    nx.draw_networkx_edges(G, pos, width=[1 + 8 * w for w in ws], arrowsize=18,
                           connectionstyle="arc3,rad=0.15", node_size=2800,
                           edge_color="#555555", ax=ax)
    nx.draw_networkx_edge_labels(G, pos, {(u, v): f"{G[u][v]['w']:.2f}" for u, v in G.edges},
                                 connectionstyle="arc3,rad=0.15", label_pos=0.35,
                                 font_size=9, ax=ax)
    ax.set_title(f"Estimated emotion transitions (p ≥ {threshold})")
    ax.axis("off")
    _save(fig, out, "state_graph.png")


def dwell_and_share(R, out):
    x = np.arange(K)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, a, b, title, unit in [
            (axes[0], R["dwell_true"], R["dwell_sys"], "Mean dwell time", "seconds"),
            (axes[1], 100 * R["share_true"], 100 * R["share_sys"], "Long-run time share", "%")]:
        ax.bar(x - 0.2, a, 0.4, label="ground truth", color=TRUE)
        ax.bar(x + 0.2, b, 0.4, label="system", color=SYSTEM)
        ax.set_xticks(x, NAMES, rotation=30)
        ax.set_ylabel(unit)
        ax.set_title(title)
        ax.legend()
    _save(fig, out, "dwell_and_share.png")


def ablation(df, out):
    order = list(VARIANTS)
    g = df.drop(columns="actor").groupby("variant").agg(["mean", "std"]).reindex(order)
    labels = ["per-frame\nargmax", "HMM\nViterbi", "min-dur.\noffline", "min-dur.\nonline"]
    colors = [TRUE, TRUE, SYSTEM, SYSTEM]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"wspace": 0.3})
    specs = [("frame_accuracy", "Frame accuracy (%)", "{:.0f}"),
             ("matrix_r", "Matrix correlation with truth (r)", "{:.2f}"),
             ("transitions", "Detected transitions", "{:.0f}")]
    for ax, (col, title, fmt) in zip(axes, specs):
        m, s = g[(col, "mean")].values, g[(col, "std")].values
        bars = ax.bar(range(4), m, yerr=s, color=colors, capsize=4, ecolor="#666666")
        top = (m + s).max()
        for b_, v, e in zip(bars, m, s):
            ax.text(b_.get_x() + b_.get_width() / 2, v + e + 0.02 * top, fmt.format(v),
                    ha="center", va="bottom", fontsize=11)
        ax.set_ylim(0, top * 1.15)
        if col == "transitions":
            t = df["true_transitions"].mean()
            ax.axhline(t, color=INK, ls="--", lw=1)
            ax.text(2.5, 0.4 * top, f"dashed line:\n{t:.0f} true transitions", ha="center",
                    fontsize=10)
        ax.set_xticks(range(4), labels, fontsize=10)
        ax.set_title(title)
    fig.suptitle(f"Leave-one-actor-out, mean ± sd over {df.actor.nunique()} actors",
                 x=0.01, ha="left", fontsize=11)
    _save(fig, out, "ablation.png")


def run(cfg, actor: str | None = None):
    actor = actor or str(cfg["demo"]["actor"]).zfill(2)
    out = cfg.outputs_dir / "figures"
    R = np.load(cfg.outputs_dir / "experiments" / f"actor_{actor}.npz")
    timeline(R, out)
    matrices(R, out)
    state_graph(R, out)
    dwell_and_share(R, out)
    ablation(pd.read_csv(cfg.outputs_dir / "evaluation.csv", dtype={"actor": str}), out)
