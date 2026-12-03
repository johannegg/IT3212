"""Part 3: how the agents play with each sweep value, not only how much they score.   python part3_behaviour.py

For every agent in records/part3/results/per_agent.csv, read its 200 held-out test games (greedy for Q-learning, the most
likely action for PPO) and compute the length of a game in decisions (how long she survives) and ghosts eaten per 1,000
decisions (how much she goes for the delayed reward after a power pellet). Per value: the mean over the 15 agents, plus the
standard deviation and the lowest agent's score, which show how reliable the value is across training seeds.
No training; reads the saved results only. Writes records/part3/results/behaviour.csv (per value) and
behaviour_per_agent.csv (per agent, used by part3_tests.py).
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "records", "part3", "results")


def main():
    p = pd.read_csv(os.path.join(RES, "per_agent.csv"))
    rows = []
    for _, r in p.iterrows():
        e = pd.read_csv(os.path.join(HERE, r.run_dir, f"eval_B_{'greedy' if r.algo == 'q' else 'argmax'}.csv"))
        rows.append(dict(investigation=r.investigation, algo=r.algo, factor=r.factor, value=r.value, is_winner=r.is_winner, seed=r.seed,
                         score=r.score, success=r.success, decisions=e.decisions.mean(), ghosts_per_1000=1000 * e.ghosts.sum() / e.decisions.sum()))
    d = pd.DataFrame(rows); d.to_csv(os.path.join(RES, "behaviour_per_agent.csv"), index=False)
    s = d.groupby(["investigation", "algo", "factor", "value", "is_winner"], sort=False).agg(
        agents=("seed", "nunique"), score=("score", "mean"), score_sd=("score", "std"), score_min=("score", "min"), success=("success", "mean"),
        decisions=("decisions", "mean"), ghosts_per_1000=("ghosts_per_1000", "mean")).reset_index()
    s.to_csv(os.path.join(RES, "behaviour.csv"), index=False)
    with pd.option_context("display.width", 200):
        print(s.round(3).to_string(index=False))


if __name__ == "__main__": main()
