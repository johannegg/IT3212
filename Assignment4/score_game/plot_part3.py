"""Part 3: one figure with the learning curves of every sweep value.   python plot_part3.py

One panel per investigation and model, three lines each: the lower value, the tuned value and the higher value. Each line is
the mean over 15 agents of the 5 curve games played every 25,000 interactions, not smoothed. The tuned line is the dark
reference between a blue lower and a red higher value, the same in every panel, so one legend serves the whole figure.
The source runs are listed in the report's caption, not in the image. Writes records/part3/results/sweep_curves.png.
"""
import os

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "records", "part3", "results")
PANELS = [("exploration", "q", "Exploration, Q-learning"), ("horizon", "q", "Planning horizon (γ), Q-learning"),
          ("update_size_q", "q", "Update size (α), Q-learning"), ("horizon", "ppo", "Planning horizon (γ), PPO"),
          ("entropy", "ppo", "Policy exploration (entropy), PPO"), ("update_size_ppo", "ppo", "Update size (learning rate), PPO"),
          ("epochs", "ppo", "Data reuse (epochs), PPO")]
COLOR = {"lower": "#257de0", "tuned": "#191919", "higher": "#ec4647"}   # dataviz reference palette: blue, text ink, red
INK, INK2 = "#191919", "#666666"


def mean_curve(dirs):
    cv = [pd.read_csv(os.path.join(HERE, d, "curve.csv")) for d in dirs]
    n = min(map(len, cv))
    return cv[0].env_steps.values[:n], np.mean([c.score.values[:n] for c in cv], 0)


def fmt(v):
    if v == int(v): return f"{int(v)}"                                    # epochs, and entropy 0
    return f"{v:.2f}" if v >= 0.1 else f"{v:.2g}"


def main():
    p = pd.read_csv(os.path.join(RES, "per_agent.csv"))
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(4, 2, figsize=(7.0, 8.6), sharex=True)
    for ax, (inv, algo, title) in zip(axes.flat, PANELS):
        g = p[(p.investigation == inv) & (p.algo == algo)]
        vals = sorted(g.value.unique()); tuned = g[g.is_winner].value.iloc[0]
        for v in vals:
            role = "tuned" if v == tuned else ("lower" if v < tuned else "higher")
            x, y = mean_curve(g[g.value == v].run_dir)
            ax.plot(x, y, color=COLOR[role], lw=1.6 if role == "tuned" else 1.3, zorder=3 if role == "tuned" else 2)
        ax.set_title(f"{title}\n" + " / ".join(fmt(v) for v in vals), fontsize=8, color=INK, loc="left")
        ax.grid(alpha=0.25, lw=0.5); ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{t:,.0f}"))
    for ax in axes[:, 0]: ax.set_ylabel("Score per curve game")
    kfmt = matplotlib.ticker.FuncFormatter(lambda t, _: f"{t / 1000:.0f}k")
    for ax in axes.flat: ax.xaxis.set_major_formatter(kfmt)
    for ax in axes[-1]: ax.set_xlabel("Environment interactions")
    leg = axes.flat[-1]; leg.axis("off")
    for role, lab in (("lower", "Lower value"), ("tuned", "Tuned value"), ("higher", "Higher value")):
        leg.plot([], [], color=COLOR[role], lw=1.6, label=lab)
    leg.legend(loc="center", frameon=False, fontsize=9, title="Values in each panel title:\nlower / tuned / higher", title_fontsize=8)
    axes[-2, 1].tick_params(labelbottom=True)
    axes[-2, 1].set_xlabel("Environment interactions")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "sweep_curves.png"), dpi=200); plt.close(fig)
    print("wrote", os.path.join(RES, "sweep_curves.png"))


if __name__ == "__main__": main()
