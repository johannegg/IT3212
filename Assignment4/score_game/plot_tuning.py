"""Part 2: how the tuning progressed, round by round.   python plot_tuning.py

One panel per model. Each dot is one setting's mean score over its 5 seeds in that round (20 test games per agent, the
tuning games, not the held-out test games). The lines are the median and the best setting of each round. A vertical line marks round 4, where the search switched from fixed step sizes to CMA-ES (design_decisions.md 6.19).
The source runs are named in the report's caption. Writes tuning/tuning_progress.png.
"""
import json
import os

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TUN = os.path.join(HERE, "tuning")
INK, INK2, DOT, BEST = "#191919", "#666666", "#b3b3b3", "#257de0"     # dataviz reference palette: text inks, blue


def main():
    d = pd.DataFrame([json.loads(l) for l in open(os.path.join(TUN, "results.jsonl"))])
    s = d.groupby(["algo", "round", "sid"]).score.mean().reset_index()
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for ax, (algo, name) in zip(axes, (("q", "Q-learning"), ("ppo", "PPO"))):
        g = s[s.algo == algo]; rounds = sorted(g["round"].unique())
        rng = np.random.default_rng(0)
        for r in rounds:
            y = g[g["round"] == r].score.values
            ax.scatter(r + rng.uniform(-0.12, 0.12, len(y)), y, s=10, color=DOT, lw=0, zorder=1)
        med = [g[g["round"] == r].score.median() for r in rounds]; best = [g[g["round"] == r].score.max() for r in rounds]
        ax.plot(rounds, best, color=BEST, lw=1.6, marker="o", ms=4, zorder=3, label="Best setting")
        ax.plot(rounds, med, color=INK, lw=1.6, marker="o", ms=4, zorder=3, label="Median setting")
        ax.axvline(3.5, color=INK2, lw=0.8, ls=":", zorder=0)
        ax.text(3.55, ax.get_ylim()[1] * 0.97, "CMA-ES from round 4", color=INK2, fontsize=7, va="top")
        ax.set_title(name, fontsize=9, color=INK, loc="left"); ax.set_xlabel("Tuning round"); ax.set_xticks(rounds)
        ax.set_xlim(0.5, 6.5); ax.grid(axis="y", alpha=0.25, lw=0.5); ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{t:,.0f}"))
    axes[0].set_ylabel("Mean score of a setting (tuning games)")
    axes[0].legend(loc="upper left", frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(TUN, "tuning_progress.png"), dpi=200); plt.close(fig)
    print("wrote", os.path.join(TUN, "tuning_progress.png"))


if __name__ == "__main__": main()
