"""Part 3 diagnostic: each learning method with the other kind of memory.   python run_diagnostic.py --algo ppo_table|q_net|q_net_noreplay [--workers 15]
                                                                              python run_diagnostic.py --summarize-only

Question: does PPO learn fast because its network shares what it learns between similar situations, or because of PPO's
update itself? Two agents answer it from both sides, in the same game, seeds, budget and test games as A-D Setting B:
  * ppo_table (game/table_ppo.py): PPO's update with a table instead of a network. Keeps the update, loses the sharing.
  * q_net (game/net_q.py): Q-learning with a network instead of a table. Keeps Q-learning, gains the sharing.
  * q_net_noreplay: q_net without its replay memory, so each step is used once as in table Q-learning. q_net changed both
    the memory and how often each experience is reused; this control leaves the network as the only main change.

1. Learning rate. The tuned rates belong to the other kind of memory (PPO's to a network, Q-learning's alpha to a table),
   so each diagnostic agent gets its own small search: four rates, training seeds 50-52, judged on the score of the
   training games in the last quarter of the budget. No test games are used for the choice.
2. The chosen rate with training seeds 0-14 (SEEDS=0,...,14), Setting B and the same 200 held-out test games as A-D.
   Every other value is the tuned winner's of the same method (PPO for ppo_table, Q-learning for q_net).
3. Results against the Q-learning and PPO Setting B runs of A-D -> records/diagnostic/results/.
Finished runs are skipped, so it can be stopped and started again."""
import argparse, glob, json, os, time, traceback
from multiprocessing import Pool
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from adlib import *

ROOT = os.path.join(HERE, "records", "diagnostic"); AD = os.path.join(HERE, "records", "ad", "runs", "B"); LR_SEEDS = [50, 51, 52]


def plan(algo):
    """(base hp, {label: learning rate}, test mode) of a diagnostic agent."""
    W = winners()
    if algo == "ppo_table":
        hp = W["ppo"][0]; return hp, {f"x{f}": hp["lr"] * f for f in (1, 10, 100, 1000)}, "argmax"     # x1 = PPO's own rate
    hp = W["q"][0]; return hp, {f"{v:g}": v for v in (1e-4, 3e-4, 1e-3, 3e-3)}, "greedy"                  # usual Adam rates for a small network


def train_job(a):
    algo, hp, seed, budget, x, bonus, d, curve = a
    try: train_run(algo, replace(setting_of("B", x, bonus), start_maze="train"), hp, seed, budget, d, curve); return True, d, ""
    except Exception: return False, d, traceback.format_exc()[-600:]


def eval_job(a):
    d, mode, x, bonus = a
    try: eval_run(d, "B", mode, x, bonus, N_TEST, False); return True, d, ""
    except Exception: return False, d, traceback.format_exc()[-600:]


def run(jobs, fn, workers):
    bad = 0
    with Pool(workers, maxtasksperchild=1) as po:
        for ok, d, err in po.imap_unordered(fn, jobs): print("ok" if ok else "FAILED", d.replace(HERE, ""), err, flush=True); bad += not ok
    if bad: raise SystemExit(f"{bad} failed")


def lr_choice(algo, budget):
    """The learning rate search result, read from the saved runs."""
    hp, lrs, _ = plan(algo); score = {}
    for lab in lrs:
        v = []
        for s in LR_SEEDS:
            f = os.path.join(ROOT, "lr_search", f"lr_{lab}", algo, f"seed{s}", "train_games.csv")
            if os.path.exists(f): g = pd.read_csv(f); v.append(float(g[g.env_steps > .75 * budget].score.mean()))
        if len(v) == len(LR_SEEDS): score[lab] = float(np.mean(v))
    if len(score) < len(lrs): return None
    best = max(score, key=score.get)
    return dict(rule=f"mean score of the training games in the last quarter of the budget, training seeds {LR_SEEDS[0]}-{LR_SEEDS[-1]}", candidates=lrs, training_score=score, chosen=best, lr=lrs[best])


def main():
    p = argparse.ArgumentParser(); p.add_argument("--algo", choices=["ppo_table", "q_net", "q_net_noreplay"]); p.add_argument("--workers", type=int, default=15); p.add_argument("--summarize-only", action="store_true"); a = p.parse_args()
    os.environ["AD_WORKERS"] = str(a.workers); os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    if not a.summarize_only:
        x, bonus = success_line(), SUCCESS_BONUS; hp0, lrs, mode = plan(a.algo); budget = winners()["ppo" if a.algo == "ppo_table" else "q"][1]; t0 = time.time()
        jobs = [(a.algo, {**hp0, "lr": lr}, s, budget, x, bonus, os.path.join(ROOT, "lr_search", f"lr_{lab}", a.algo, f"seed{s}"), False) for lab, lr in lrs.items() for s in LR_SEEDS]
        run([j for j in jobs if not os.path.exists(os.path.join(j[6], "config.json"))], train_job, a.workers)
        ch = lr_choice(a.algo, budget); json.dump(ch, open(os.path.join(ROOT, "results", f"lr_search_{a.algo}.json"), "w"), indent=1)
        print("learning rate search:", {k: round(v) for k, v in ch["training_score"].items()}, "-> chosen", ch["chosen"], ch["lr"], flush=True)
        dirs = [os.path.join(ROOT, "runs", "B", a.algo, f"seed{s}") for s in TRAIN_SEEDS]
        run([(a.algo, {**hp0, "lr": ch["lr"]}, s, budget, x, bonus, d, True) for s, d in zip(TRAIN_SEEDS, dirs) if not os.path.exists(os.path.join(d, "config.json"))], train_job, a.workers)
        run([(d, mode, x, bonus) for d in dirs if not os.path.exists(os.path.join(d, f"eval_B_{mode}.json"))], eval_job, a.workers)
        print(f"{a.algo} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    summarize()


NAMES = {"q": "Q-learning (table)", "q_net": "Q-learning (network)", "q_net_noreplay": "Q-learning (network, no replay)", "ppo_table": "PPO (table)", "ppo": "PPO (network)"}
COLORS = {"q": "tab:blue", "q_net": "tab:cyan", "q_net_noreplay": "tab:purple", "ppo_table": "tab:green", "ppo": "tab:red"}


def summarize():
    """Test results and learning curves of the four agents that are complete (Setting B, the same seeds and test games)."""
    groups = {"q": (os.path.join(AD, "q"), "greedy"), "q_net": (os.path.join(ROOT, "runs", "B", "q_net"), "greedy"), "q_net_noreplay": (os.path.join(ROOT, "runs", "B", "q_net_noreplay"), "greedy"), "ppo_table": (os.path.join(ROOT, "runs", "B", "ppo_table"), "argmax"), "ppo": (os.path.join(AD, "ppo"), "argmax")}
    rows, pts, src = [], {}, []
    for k, (base, mode) in groups.items():
        ds = sorted(glob.glob(os.path.join(base, "seed*")), key=lambda d: int(d.rsplit("seed", 1)[1]))
        ds = [d for d in ds if os.path.exists(os.path.join(d, f"eval_B_{mode}.json"))]
        if len(ds) < 15: continue
        for d in ds:
            e = json.load(open(os.path.join(d, f"eval_B_{mode}.json"))); c = json.load(open(os.path.join(d, "config.json")))
            rows.append(dict(agent=NAMES[k], seed=c["seed"], lr=c["hp"].get("lr", c["hp"].get("alpha")), score=e["score"], success=e["success"], failure=e["failure"], train_minutes=c["train_minutes"], run_dir=os.path.relpath(d, HERE)))
        cv = [pd.read_csv(os.path.join(d, "curve.csv")) for d in ds]; n = min(map(len, cv))
        pts[k] = (cv[0].env_steps.values[:n], np.mean([c.score.values[:n] for c in cv], 0), [c.score.values[:n] for c in cv]); src.append(os.path.relpath(base, HERE) + "/seed0-14")
    if not rows: print("no complete agent group yet"); return
    d = pd.DataFrame(rows); out = os.path.join(ROOT, "results"); d.to_csv(os.path.join(out, "per_agent.csv"), index=False)
    s = d.groupby("agent", sort=False).agg(agents=("seed", "nunique"), score=("score", "mean"), score_sd=("score", "std"), success=("success", "mean"), success_sd=("success", "std"), train_minutes=("train_minutes", "mean"))
    T = ["# Part 3 diagnostic: each learning method with each kind of memory", "", "Setting B, training seeds 0-14, 300,000 steps, the same 200 held-out test games (greedy / argmax). Mean ± sd across agents.", "",
         "| Agent | Agents | Score | Success | Training time (min) |", "|---|---|---|---|---|"] + [f"| {k} | {int(r.agents)} | {r.score:.0f} ± {r.score_sd:.0f} | {r.success:.2f} ± {r.success_sd:.2f} | {r.train_minutes:.1f} |" for k, r in s.iterrows()]
    T += ["", "Learning curves: mean score of 5 curve games per agent at each point, no smoothing (steps of the first agent shown).", "", "| Steps | " + " | ".join(NAMES[k] for k in pts) + " |", "|---" * (len(pts) + 1) + "|"]
    ref = next(iter(pts.values()))[0]
    for i in range(min(len(v[0]) for v in pts.values())): T.append(f"| {int(ref[i]):,} | " + " | ".join(f"{pts[k][1][i]:.0f}" for k in pts) + " |")
    for algo in ("ppo_table", "q_net", "q_net_noreplay"):
        f = os.path.join(out, f"lr_search_{algo}.json")
        if os.path.exists(f): ch = json.load(open(f)); T += ["", f"Learning rate of {NAMES[algo]}: {ch['chosen']} = {ch['lr']:.4g}, chosen by {ch['rule']}: " + ", ".join(f"{k}: {v:.0f}" for k, v in ch["training_score"].items()) + "."]
    T += ["", "Source runs: " + ", ".join(src) + ". Learning rate searches: records/diagnostic/lr_search/."]
    open(os.path.join(out, "summary.md"), "w").write("\n".join(T)); print("\n".join(T))
    # No title or source line in the image: the report's caption carries both, as for the Part 3 sweep figure (plot_part3.py).
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    for k, (st, m, each) in pts.items():
        for e in each: ax.plot(st, e, color=COLORS[k], lw=.5, alpha=.2)
        ax.plot(st, m, color=COLORS[k], lw=2.0, label=NAMES[k])
    ax.set_xlabel("Environment interactions"); ax.set_ylabel("Score per curve game"); ax.grid(alpha=.25, lw=.5)
    ax.spines[["top", "right"]].set_visible(False); ax.legend(fontsize=8, frameon=False)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{t:,.0f}"))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{t / 1000:.0f}k"))
    fig.tight_layout(); fig.savefig(os.path.join(out, "curves.png"), dpi=200); plt.close(fig)


if __name__ == "__main__": main()
