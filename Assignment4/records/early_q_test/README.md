# Early Q-learning test

Single changes to plain Q-learning on the first version of the game (`Assignment4/pacman_rl/`, commit 2d7e37b), Setting B, training seeds 100–104. Eligibility traces with γ = 0.95 gave the best result, so λ became one of Q-learning's tuned values (design_decisions.md 6.26).

Files: `tune.py` (runs a batch of changes), `b1.json`, `b2.json`, `b2b.json` (the batches), `show.py` (summary), `results.txt` (all 43 runs).

Run next to a copy of `pacman_rl/`: `python tune.py b1.json 100,101,102 log.jsonl 12`, then `python show.py`.
