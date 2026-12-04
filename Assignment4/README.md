# Q-learning vs PPO on Ms. Pac-Man (IT3212 Assignment 4, Group 44)

This folder holds the code and every result behind our report. Two agents, tabular Q-learning (Watkins' Q(λ)) and PPO, learn to play Ms. Pac-Man (Atari, through the Arcade Learning Environment) for score. They are compared in four settings, and then investigated one setting at a time.

All code is in `score_game/`. All results are in `score_game/records/` and `score_game/tuning/`.

## Setup

Python 3.13. From this folder:

```bash
pip install -r requirements.txt
```

The exact versions used for the report (Python 3.13.11, PyTorch 2.14.1, NumPy 2.5.3, Gymnasium 1.4.0, ale-py 0.12.1) are saved in each run's `config.json`.

## Reproduce the results

One command reproduces Parts 2 and 3:

```bash
bash score_game/run_all.sh
```

- Every step skips work that is already saved. With the delivered `records/` and `tuning/` folders in place, the command only rebuilds the summaries and figures, which takes a few minutes.
- To retrain from scratch, delete `score_game/tuning/state.json`, `score_game/records/ad/`, `score_game/records/part3/` and `score_game/records/diagnostic/` first. This takes roughly 17 hours with 15 runs in parallel on the hardware below, most of it for the tuning (1,200 runs).
- `run_all.sh` runs 15 training runs in parallel. Use `WORKERS=4 bash score_game/run_all.sh` for fewer.
- The script can be stopped and started again at any point.

Check that the game works before a long run:

```bash
cd score_game
python tests/test_game.py
python tests/test_heldout.py    # Setting D stays on maze 4, and training never sees maze 4
```

## Where each result in the report comes from

| Report | Made by | Saved in |
|---|---|---|
| Table 2, Figure 1 (tuning) | `tune.py`, `plot_tuning.py` | `tuning/` (`results.jsonl`, `decisions.log`, `winners.json`) |
| Table 3, Figure 2 (Settings A–D) | `run_ad.py`, `summarize.py` | `records/ad/results/` (`summary.csv`, `per_agent.csv`) |
| Random and hand-written play | `baseline.py` | `records/ad/results/baseline.csv` |
| Tables 4–5, Figure 3 (Part 3 sweep) | `run_part3.py`, `part3_tests.py`, `part3_behaviour.py`, `plot_part3.py` | `records/part3/results/` |
| Table 6 (updates and score) | from the learning curves | `records/ad/runs/B/{q,ppo}/seed*/curve.csv` |
| Table 7, Figure 4 (diagnostic) | `run_diagnostic.py` | `records/diagnostic/results/` |
| Tables 8–9, Figures 5–6, Part 4 decision tables | the Part 4 scripts below | `records/part4/` |

Paths in this table are relative to `score_game/`. Each training run is saved in its own folder (for example `records/ad/runs/B/ppo/seed0/`) with its settings and software versions (`config.json`), its learning curve (`curve.csv`), its 200 test games (`eval_*.csv`), the recorded test games (`traces_*.npz`) and the trained agent.

## Part 4: inspecting single episodes

Part 4 uses the recorded test games of Settings B and D. The steps, run from `score_game/`:

```bash
python select_part4_episodes.py     # the ten episodes, chosen by a fixed rule -> records/part4/selection.csv, Figures 5-6
python analyze_part4.py             # one step file per episode -> records/part4/episodes/
python choose_decisions.py          # three decisions per episode, chosen by a fixed rule -> records/part4/decisions.md
python episode_viewer.py all        # a frame-by-frame page per episode -> records/part4/viewer/
python sticky_test.py               # replays a decision with sticky actions turned off (default: E01, t = 87 and 88)
python sticky_test.py --report      # every tested decision -> records/part4/sticky_test_results.txt
```

The scripts propose the decisions. We then inspected them in the viewer and moved six of them by hand (Table 9 in the report). `sticky_test.py` takes the run, setting, test seed and decisions as arguments (`python sticky_test.py --help`), and the results for every tested decision are in `records/part4/sticky_test_results.txt`.

## Folder layout

```
requirements.txt
score_game/
  game/           the game (read from the game's memory), the inputs and both agents
  game/maps/      which memory bit is which dot, for all four mazes (made by make_maps.py)
  tune.py         the tuning of both models
  tuning/         every tuning run and decision, and the winners
  adlib.py        training, test games and recordings, shared by the experiment scripts
  run_ad.py       Settings A-D
  run_part3.py    Part 3, one setting at a time
  run_diagnostic.py   Part 3, each learning method with the other kind of memory
  tests/          checks of the game and of the held-out maze
  records/        all results
```

## Hardware and run times

AMD Ryzen 7 PRO 6850U (8 cores), WSL2, 15 runs in parallel, each on one CPU thread. Python 3.13, PyTorch 2.14.1, Gymnasium 1.4.0, ale-py 0.12.1. One training run of 300,000 interactions takes about 7 minutes for Q-learning and 11 minutes for PPO.
