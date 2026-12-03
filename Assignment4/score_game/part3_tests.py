"""Part 3: are the differences larger than the spread between training seeds?   python part3_tests.py

Welch's t-test over the agent means (one mean of 200 test games per trained agent, 15 agents per configuration), for score
and success rate. The same test as Part 2 uses for Settings A-D. Welch's version, because the spread differs between
configurations (for example PPO epochs 2: sd 3,261 against 1,841 for the tuned value). Unpaired, because a shared training
seed does not give two configurations the same experience once their policies differ.

For the sweep also: Welch's t-test on game length (decisions) and ghosts per 1,000 decisions, and Levene's test (centred on
the median, Brown-Forsythe) on the score, which asks whether the spread between agents differs, not the mean.

Comparisons:
  * The sweep: each changed value against the tuned value of the same factor (records/part3/results/behaviour_per_agent.csv,
    written by part3_behaviour.py, which must run first).
  * The diagnostic: table against network for each learning method, and the no-replay control against both Q-learning
    agents, when its runs are complete (records/diagnostic/results/per_agent.csv).
No training; reads the saved results only. Writes records/part3/results/tests.csv.
"""
import os

import pandas as pd
from scipy.stats import levene, ttest_ind

HERE = os.path.dirname(os.path.abspath(__file__))
BEHAV = os.path.join(HERE, "records", "part3", "results", "behaviour_per_agent.csv")
DIAG = os.path.join(HERE, "records", "diagnostic", "results", "per_agent.csv")
OUT = os.path.join(HERE, "records", "part3", "results", "tests.csv")


def compare(part, label, a, b, a_name, b_name):
    """a against b: means, difference and Welch's p for score and success."""
    row = dict(part=part, comparison=label, a=a_name, b=b_name, n_a=len(a), n_b=len(b))
    for m in ("score", "success"):
        row[f"{m}_a"], row[f"{m}_b"] = a[m].mean(), b[m].mean()
        row[f"{m}_diff"] = a[m].mean() - b[m].mean()
        row[f"{m}_p"] = ttest_ind(a[m], b[m], equal_var=False).pvalue
    return row


def main():
    rows = []
    s = pd.read_csv(BEHAV)                                  # per agent: score, success, decisions, ghosts_per_1000
    for (inv, algo), g in s.groupby(["investigation", "algo"], sort=False):
        w = g[g.is_winner]
        for v, o in g[~g.is_winner].groupby("value"):
            r = compare("sweep", f"{inv} ({algo}): {o.factor.iloc[0]} {v:.4g} vs tuned {w.value.iloc[0]:.4g}", o, w, f"{v:.4g}", f"{w.value.iloc[0]:.4g}")
            for m in ("decisions", "ghosts_per_1000"):
                r[f"{m}_a"], r[f"{m}_b"], r[f"{m}_p"] = o[m].mean(), w[m].mean(), ttest_ind(o[m], w[m], equal_var=False).pvalue
            r["score_sd_a"], r["score_sd_b"], r["score_sd_p"] = o.score.std(), w.score.std(), levene(o.score, w.score, center="median").pvalue
            rows.append(r)
    d = pd.read_csv(DIAG); A = {k: g for k, g in d.groupby("agent")}
    pairs = [("PPO: table vs network", "PPO (table)", "PPO (network)"),
             ("Q-learning: network vs table", "Q-learning (network)", "Q-learning (table)"),
             ("Q-learning: network without replay vs table", "Q-learning (network, no replay)", "Q-learning (table)"),
             ("Q-learning: network without replay vs with replay", "Q-learning (network, no replay)", "Q-learning (network)")]
    for label, x, y in pairs:
        if x in A and y in A and len(A[x]) == 15 and len(A[y]) == 15: rows.append(compare("diagnostic", label, A[x], A[y], x, y))
        else: print(f"skipped (runs not complete): {label}")
    t = pd.DataFrame(rows); t.to_csv(OUT, index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 80):
        print(t[["comparison", "score_p", "success_p", "decisions_a", "decisions_b", "decisions_p", "ghosts_per_1000_a", "ghosts_per_1000_b", "ghosts_per_1000_p", "score_sd_a", "score_sd_b", "score_sd_p"]].round(3).to_string(index=False))


if __name__ == "__main__": main()
