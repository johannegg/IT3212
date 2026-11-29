"""Select the ten Part 4 episodes from Settings B and D with a fixed, written rule.

The rule is fixed before any individual episode is looked at:

Typical episodes (Setting B only, so that only the algorithm differs)
  * 2 PPO + 1 Q-learning success, 1 PPO + 2 Q-learning failures: typical episodes
    are taken where the outcome is common for the model.
  * Only agents whose own success rate lies between the 25th and 75th percentile of
    their model's agents are eligible, so a typical episode does not come from an
    unusual agent.
  * Among eligible agents, the episode closest to the median score and the median
    number of decisions is chosen. Each distance is divided by the interquartile
    range. Median and IQR are computed over all agents of that model and outcome.
    Two episodes in the same category come from different agents.

Surprising episodes (outcome that is rare for the model)
  * Success: a Q-learning success on B and one on D, drawn at random from the top
    TAIL of Q-learning successes by score (unusually good for Q-learning).
  * Failure: a PPO failure on B and one on D, drawn at random from the earliest TAIL
    of PPO failures by decisions (unusually early death for PPO).
  * Drawing at random from a tail avoids picking the single most extreme game.
  * Failures within NEAR_THRESHOLD points of the success threshold are excluded,
    because they are in practice successes. The highest such failure is reported
    separately as a threshold case (a limitation of the binary success measure).

All random draws use RNG_SEED, so the selection is reproducible.

Output: a table on screen, records/part4/selection.csv,
records/part4/selection_distribution.png (score distributions with the selected
episodes marked) and records/part4/selection_scatter.png (points against
decisions for every game, selected episodes circled).
"""

import csv
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median, quantiles

HERE = Path(__file__).resolve().parent
RUNS = HERE / "records" / "ad" / "runs" / "B"   # D is the B agents tested on the unseen maze
OUT = HERE / "records" / "part4"
POLICIES = {"q": "greedy", "ppo": "argmax"}
NAMES = {"q": "Q-learning", "ppo": "PPO"}

SUCCESS_THRESHOLD = 6952   # points; same definition as records/ad/results/summary.md
NEAR_THRESHOLD = 200       # failures this close to the threshold are not used as failures
TAIL = 0.10                # size of the rare tail for surprising episodes
RNG_SEED = 0

TYPICAL = [  # (category, setting, agent, outcome, how many)
    ("Typical success", "B", "ppo", "success", 2),
    ("Typical success", "B", "q", "success", 1),
    ("Typical failure", "B", "ppo", "failure", 1),
    ("Typical failure", "B", "q", "failure", 2),
]
SURPRISING = [  # (category, setting, agent, outcome)
    ("Surprising success", "B", "q", "success"),
    ("Surprising success", "D", "q", "success"),
    ("Surprising failure", "B", "ppo", "failure"),
    ("Surprising failure", "D", "ppo", "failure"),
]


@dataclass(frozen=True)
class Episode:
    setting: str
    agent: str
    training_seed: int
    number: int
    evaluation_seed: int
    score: float
    decisions: int
    outcome: str
    run_dir: str


def read_episodes(setting, agent):
    policy = POLICIES[agent]
    episodes = []
    for result in sorted((RUNS / agent).glob(f"seed*/eval_{setting}_{policy}.csv")):
        trace = result.with_name(f"traces_{setting}_{policy}.npz")
        if not trace.is_file():
            raise FileNotFoundError(trace)
        training_seed = int(result.parent.name.removeprefix("seed"))
        with result.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                episodes.append(Episode(
                    setting, agent, training_seed, int(row["episode"]), int(row["seed"]),
                    float(row["score"]), int(row["decisions"]), row["outcome"],
                    str(result.parent.relative_to(HERE)),
                ))
    if not episodes:
        raise ValueError(f"No evaluation episodes for {setting}/{agent} in {RUNS / agent}")
    return episodes


def success_rates(episodes):
    """Success rate of each trained agent (one value per training seed)."""
    rates = {}
    for seed in {e.training_seed for e in episodes}:
        own = [e for e in episodes if e.training_seed == seed]
        rates[seed] = sum(e.outcome == "success" for e in own) / len(own)
    return rates


def iqr(values):
    q1, _, q3 = quantiles(values, n=4, method="inclusive")
    return q1, q3


def typical_episodes(group, rates, how_many):
    """Episodes closest to the group median, from agents with a middle success rate."""
    scores = [e.score for e in group]
    lengths = [e.decisions for e in group]
    mid_score, mid_length = median(scores), median(lengths)
    s1, s3 = iqr(scores)
    l1, l3 = iqr(lengths)
    r1, r3 = iqr(list(rates.values()))
    eligible = [e for e in group if r1 <= rates[e.training_seed] <= r3]

    def distance(e):
        return (abs(e.score - mid_score) / max(s3 - s1, 1)
                + abs(e.decisions - mid_length) / max(l3 - l1, 1), e.training_seed, e.number)

    chosen = []
    for e in sorted(eligible, key=distance):
        if all(e.training_seed != c.training_seed for c in chosen):
            chosen.append(e)
        if len(chosen) == how_many:
            break
    reason = (f"closest to median of {len(group)} episodes ({mid_score:g} points, {mid_length:g} decisions); "
              f"agents with success rate {r1:.0%}-{r3:.0%} eligible")
    return chosen, reason


def surprising_episode(group, outcome, rng, taken):
    """Random draw from the rare tail: best-scoring successes or earliest failures."""
    if outcome == "success":
        ordered = sorted(group, key=lambda e: (-e.score, e.training_seed, e.number))
        what = f"top {TAIL:.0%} by score"
    else:
        ordered = sorted(group, key=lambda e: (e.decisions, e.training_seed, e.number))
        what = f"earliest {TAIL:.0%} by decisions"
    tail = ordered[:max(1, round(len(ordered) * TAIL))]
    pool = [e for e in tail if e not in taken] or tail
    return rng.choice(pool), f"random draw from {what} ({len(pool)} of {len(group)} episodes)"


def plot(pools, rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [("B", "ppo"), ("B", "q"), ("D", "ppo"), ("D", "q")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, key in zip(axes.flat, keys):
        episodes = pools[key]
        success = [e.score for e in episodes if e.outcome == "success"]
        failure = [e.score for e in episodes if e.outcome != "success"]
        ax.hist([failure, success], bins=40, stacked=True, label=["failure", "success"],
                color=["#c0504d", "#4f81bd"])
        ax.axvline(SUCCESS_THRESHOLD, color="black", linestyle="--", linewidth=1, label="success threshold")
        top = ax.get_ylim()[1]
        for i, row in enumerate(r for r in rows if (r["setting"], r["agent"]) == key):
            ax.plot(row["score"], top * (0.92 - 0.07 * i), "v", color="black")
            ax.annotate(row["label"], (row["score"], top * (0.92 - 0.07 * i)),
                        xytext=(4, 0), textcoords="offset points", fontsize=8, va="center")
        rates = list(success_rates(episodes).values())
        ax.set_title(f"Setting {key[0]}, {NAMES[key[1]]} ({len(rates)} agents, {len(episodes)} games)")
        ax.set_xlabel("Points")
        ax.set_ylabel("Games")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Part 4 selection. Source: records/ad/runs/B/<model>/seed*/eval_<setting>_<policy>.csv")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def scatter(pools, rows, path):
    """Points against decisions for every game, so that length is visible as well as score."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [("B", "ppo"), ("B", "q"), ("D", "ppo"), ("D", "q")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, key in zip(axes.flat, keys):
        episodes = pools[key]
        for outcome, color in (("failure", "#c0504d"), ("success", "#4f81bd")):
            own = [e for e in episodes if (e.outcome == "success") == (outcome == "success")]
            ax.scatter([e.score for e in own], [e.decisions for e in own], s=4, alpha=0.25,
                       color=color, label=outcome, linewidths=0)
        ax.axvline(SUCCESS_THRESHOLD, color="black", linestyle="--", linewidth=1, label="success threshold")
        for i, row in enumerate(r for r in rows if (r["setting"], r["agent"]) == key):
            ax.scatter(row["score"], row["decisions"], s=60, marker="o", facecolors="none",
                       edgecolors="black", linewidths=1.5, zorder=3)
            offset = (8, 6) if i % 2 == 0 else (-8, -12)   # alternate sides so close labels do not overlap
            ax.annotate(row["label"], (row["score"], row["decisions"]), xytext=offset,
                        ha="left" if i % 2 == 0 else "right", textcoords="offset points",
                        fontsize=8, zorder=4)
        ax.set_title(f"Setting {key[0]}, {NAMES[key[1]]} ({len(episodes)} games)")
        ax.set_xlabel("Points")
        ax.set_ylabel("Decisions (episode length)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[0].legend(handles, labels, fontsize=8, markerscale=3)
    fig.suptitle("Part 4 selection: points and length of every test game (selected episodes circled).\n"
                 "Source: records/ad/runs/B/<model>/seed*/eval_<setting>_<policy>.csv")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    pools = {(s, a): read_episodes(s, a) for s in ("B", "D") for a in POLICIES}
    rates = {key: success_rates(episodes) for key, episodes in pools.items()}

    def group(setting, agent, outcome):
        episodes = [e for e in pools[setting, agent] if e.outcome == outcome]
        if outcome == "failure":
            episodes = [e for e in episodes if e.score < SUCCESS_THRESHOLD - NEAR_THRESHOLD]
        if not episodes:
            raise ValueError(f"No {outcome} episodes for {setting}/{agent}")
        return episodes

    def success_at_seed(setting, agent, evaluation_seed):
        same = [e for e in pools[setting, agent] if e.evaluation_seed == evaluation_seed]
        return sum(e.outcome == "success" for e in same) / len(same) if same else float("nan")

    selected = []
    for category, setting, agent, outcome, how_many in TYPICAL:
        episodes, reason = typical_episodes(group(setting, agent, outcome), rates[setting, agent], how_many)
        selected += [(category, e, reason) for e in episodes]

    rng = random.Random(RNG_SEED)
    for category, setting, agent, outcome in SURPRISING:
        taken = {e for _, e, _ in selected}
        episode, reason = surprising_episode(group(setting, agent, outcome), outcome, rng, taken)
        share = sum(e.outcome == outcome for e in pools[setting, agent]) / len(pools[setting, agent])
        selected.append((category, episode, f"{reason}; {outcome} in {share:.1%} of {NAMES[agent]} games on {setting}"))

    near = {s: [e for e in pools[s, "ppo"]
                if e.outcome == "failure" and e.score >= SUCCESS_THRESHOLD - NEAR_THRESHOLD]
            for s in ("B", "D")}
    failures = {s: sum(e.outcome == "failure" for e in pools[s, "ppo"]) for s in ("B", "D")}

    rows = []
    for i, (category, e, reason) in enumerate(selected, 1):
        other = "q" if e.agent == "ppo" else "ppo"
        row = asdict(e)
        row.update(
            id=f"E{i:02d}", category=category, policy=POLICIES[e.agent],
            agent_success_rate=round(rates[e.setting, e.agent][e.training_seed], 3),
            same_model_success_at_seed=round(success_at_seed(e.setting, e.agent, e.evaluation_seed), 3),
            other_model_success_at_seed=round(success_at_seed(e.setting, other, e.evaluation_seed), 3),
            trace_file=f"{e.run_dir}/traces_{e.setting}_{POLICIES[e.agent]}.npz",
            reason=reason,
        )
        row["label"] = f"{row['id']} {category.split()[0][0]}{category.split()[1][0].upper()}"
        rows.append(row)

    OUT.mkdir(parents=True, exist_ok=True)
    fields = ["id", "category", "setting", "agent", "policy", "training_seed", "number", "evaluation_seed",
              "score", "decisions", "outcome", "agent_success_rate", "same_model_success_at_seed",
              "other_model_success_at_seed", "run_dir", "trace_file", "reason"]
    with (OUT / "selection.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    plot(pools, rows, OUT / "selection_distribution.png")
    scatter(pools, rows, OUT / "selection_scatter.png")

    print("ID | Category | Setting | Agent | Train seed | Episode | Eval seed | Points | Decisions | "
          "Agent success | Same model at seed | Other model at seed | Reason")
    for r in rows:
        print(f"{r['id']} | {r['category']} | {r['setting']} | {r['agent']} | {r['training_seed']} | "
              f"{r['number']} | {r['evaluation_seed']} | {r['score']:g} | {r['decisions']} | "
              f"{r['agent_success_rate']:.0%} | {r['same_model_success_at_seed']:.0%} | "
              f"{r['other_model_success_at_seed']:.0%} | {r['reason']}")

    print(f"\nPPO failures within {NEAR_THRESHOLD} points of the success threshold ({SUCCESS_THRESHOLD}):")
    for s in ("B", "D"):
        share = len(near[s]) / failures[s] if failures[s] else 0
        print(f"  Setting {s}: {len(near[s])} of {failures[s]} failures ({share:.1%})")
    all_near = near["B"] + near["D"]
    if all_near:
        e = max(all_near, key=lambda e: (e.score, -e.training_seed, -e.number))
        print(f"Threshold case (not selected as a failure): {e.setting}/{e.agent} seed {e.training_seed}, "
              f"episode {e.number}, {e.score:g} points.")
    print(f"\nWrote {(OUT / 'selection.csv').relative_to(HERE)}, "
          f"{(OUT / 'selection_distribution.png').relative_to(HERE)} and "
          f"{(OUT / 'selection_scatter.png').relative_to(HERE)}")


if __name__ == "__main__":
    main()
