"""Part 4: was a missed turn caused by a sticky action? A counterfactual test of single decisions.

The script replays a recorded test game exactly as eval_run did, stops just before each chosen decision and saves
the emulator state. From that state it replays the decision in a copy of the game:

  1. WITHOUT sticky actions, pressing the agent's chosen direction in every frame.
     She turns   -> the turn was possible at this moment, so the original miss needed a sticky action.
     No turn     -> the turn was not possible at this moment (timing or position), sticky actions or not.
  2. WITH sticky actions (0.25 per frame), TRIALS times with different random draws.
     The share of trials in which she turns estimates how likely the turn was to succeed in Setting B.

Default: E01 (PPO, Setting B, training seed 6, test game 96, evaluation seed 500000096), decisions t = 87 and 88.
Run from Assignment4/score_game:   python3 sticky_test.py
Another decision:                  python3 sticky_test.py --run records/ad/runs/B/ppo/seed5 --seed 500000081 --t 768 --steps records/part4/episodes/E09_steps.csv
Another input than the agent's:    add --action UP (or RIGHT, LEFT, DOWN), and --frames 40 to follow the outcome longer.
  E01 t=555 with UP:   python3 sticky_test.py --t 555 --action UP --frames 40
  E07 t=599 with RIGHT: python3 sticky_test.py --run records/ad/runs/B/q/seed11 --seed 500000002 --t 599 --steps records/part4/episodes/E07_steps.csv --action RIGHT --frames 40
The points and lives lost during the replayed frames are printed for the chosen input and for --action.

All decisions tested in the report: python3 sticky_test.py --report
This replays the logged inputs of each episode (no agent needed), checks position and heading against the step file
at every step, runs test 1 at each decision in REPORT_CASES, and writes records/part4/sticky_test_results.txt.

Notes: the replay is checked against the recorded steps (heading and position) before the result is used.
ALE's saved state may not include the previous action that a sticky action repeats; after a restore the repeated
action is then NOOP, which in Ms. Pac-Man also means "keep going", so the effect is the same as repeating RIGHT.
"""

import argparse
import csv
import os
from dataclasses import replace

import gymnasium as gym
import numpy as np
import torch

from adlib import HERE, SUCCESS_BONUS, load_agent, setting_of, success_line
from game.env import ACTION_NAMES, ACTIONS, DIRECTION, RAM_DIRECTION, RAM_PAC_X, RAM_PAC_Y, ScoreGame

FRAMES = 8          # frames replayed in the counterfactual: two decisions of 4 frames


def heading_of(ram):
    d = DIRECTION.get(int(ram[RAM_DIRECTION]), 4)
    return ACTION_NAMES[d] if d < 4 else "none"


def replay_decision(state, action, sticky, seed, n_frames=FRAMES, outcome=None):
    """Restore the saved state in a fresh emulator and press `action` for n_frames frames. Returns the frame (1-based)
    at which her heading became the chosen direction, or None, plus the frame-by-frame record.
    If `outcome` is a dict, the points and lives lost during the replayed frames are stored in it."""
    env = gym.make("ALE/MsPacman-v5", repeat_action_probability=sticky, frameskip=1, full_action_space=False)
    env.reset(seed=seed)
    ale = env.unwrapped.ale
    ale.restoreState(state)
    want, turned, frames = ACTION_NAMES[action], None, []
    points, lives0 = 0.0, ale.lives()
    for f in range(1, n_frames + 1):
        _, rew, term, trunc, _ = env.step(ACTIONS[action])   # env.step maps the game's action index to the emulator's action, as ScoreGame does
        points += float(rew)
        r = ale.getRAM()
        frames.append((f, heading_of(r), int(r[RAM_PAC_X]), int(r[RAM_PAC_Y])))
        if turned is None and heading_of(r) == want:
            turned = f
        if term or trunc:
            break
    if outcome is not None:
        outcome.update(points=points, lives_lost=lives0 - ale.lives())
    env.close()
    return turned, frames


# Decisions tested in the report: every annotated decision where the agent selected a turn that did not happen,
# replayed with the agent's own input, plus the right input at E08 t=539 (the alternative discussed in that table).
# (episode, evaluation seed, setting, {decision t: inputs to press}).
REPORT_CASES = [
    ("E01", 500000096, "B", {87: ["UP"], 88: ["UP"]}),
    ("E04", 500000070, "B", {1240: ["LEFT"]}),
    ("E06", 500000050, "B", {536: ["LEFT"]}),
    ("E08", 500000129, "D", {539: ["LEFT", "RIGHT"]}),
    ("E09", 500000081, "B", {768: ["DOWN"]}),
    ("E10", 500000008, "D", {83: ["LEFT"]}),
]
REPORT_OUT = "records/part4/sticky_test_results.txt"


def report():
    """Test 1 (no sticky actions) at every decision in REPORT_CASES, reaching each state by replaying the logged inputs."""
    lines = []
    for ep, seed, setting, targets in REPORT_CASES:
        with open(os.path.join(HERE, f"records/part4/episodes/{ep}_steps.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        st = replace(setting_of(setting, success_line(), SUCCESS_BONUS),
                     start_maze="3" if setting == "D" else "0", step_penalty=0.0)      # as in eval_run
        g = ScoreGame(st, training=False)
        g.reset(seed)
        last, matched = max(targets) + 1, True
        for row in rows:
            t = int(row["t"])
            if t > last:
                break
            ram = g.ale.getRAM()
            actual = (int(ram[RAM_PAC_X]), int(ram[RAM_PAC_Y]), heading_of(ram))
            expected = (int(row["x"]), int(row["y"]), row["heading"])
            if actual != expected:
                lines.append(f"{ep} trace mismatch at t={t}: replay {actual}, recorded {expected}")
                matched = False
                break
            for name in targets.get(t, []):
                turned, frames = replay_decision(g.ale.cloneState(), ACTION_NAMES.index(name), 0.0, 0)
                lines.append(f"{ep} t={t} input {name} (logged input {row['action']}), sticky actions off: "
                             f"turn frame {turned}, headings {[fr[1] for fr in frames]}")
            g.step(ACTION_NAMES.index(row["action"]))
        if matched:
            lines.append(f"{ep} positions and headings matched the step file through t={last}")
        g.close()
    text = "\n".join(lines) + "\n"
    print(text, end="")
    with open(os.path.join(HERE, REPORT_OUT), "w") as f:
        f.write(text)
    print(f"Written to {REPORT_OUT}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="records/ad/runs/B/ppo/seed6")
    p.add_argument("--setting", default="B")
    p.add_argument("--seed", type=int, default=500000096, help="evaluation seed of the test game")
    p.add_argument("--t", type=int, nargs="+", default=[87, 88], help="decisions to test")
    p.add_argument("--steps", default="records/part4/episodes/E01_steps.csv", help="recorded steps, to check the replay")
    p.add_argument("--trials", type=int, default=200)
    p.add_argument("--action", choices=list(ACTION_NAMES[:4]), help="also replay this input instead of the agent's choice")
    p.add_argument("--frames", type=int, default=FRAMES, help="frames to replay (default: two decisions)")
    p.add_argument("--report", action="store_true", help="test all decisions in REPORT_CASES and write the results file")
    a = p.parse_args()
    if a.report:
        report()
        return

    torch.set_num_threads(1)
    agent, cfg = load_agent(os.path.join(HERE, a.run))
    algo = cfg["algo"]
    st = replace(setting_of(a.setting, success_line(), SUCCESS_BONUS),
                 start_maze="3" if a.setting == "D" else "0", step_penalty=0.0)      # as in eval_run
    g = ScoreGame(st, training=False)
    g.reset(a.seed)
    if algo == "q":
        agent.rng = np.random.default_rng(a.seed)
    else:
        agent.gen.manual_seed(a.seed % (2 ** 31 - 1))

    recorded = {}
    if a.steps and os.path.exists(os.path.join(HERE, a.steps)):
        with open(os.path.join(HERE, a.steps), newline="") as f:
            recorded = {int(r["t"]): r for r in csv.DictReader(f)}

    targets, saved, replayed = sorted(a.t), {}, {}
    t, last = 0, max(targets) + 3
    while t <= last:
        act = agent.greedy(agent.state(g)) if algo == "q" else agent.act(g, "argmax")[0]
        ram = g.ale.getRAM()
        replayed[t] = (ACTION_NAMES[act], ACTION_NAMES[g.direction] if g.direction < 4 else "none", int(ram[RAM_PAC_X]), int(ram[RAM_PAC_Y]))
        if t in targets:
            saved[t] = (g.ale.cloneState(), act)
        _, done, tr, _ = g.step(act)
        t += 1
        if done or tr:
            break
    g.close()

    print("Check of the replay against the recorded steps (input, heading, x, y):")
    ok = True
    for t in range(max(0, min(targets) - 5), last + 1):
        if t not in replayed:
            continue
        rec = recorded.get(t)
        mine = replayed[t]
        theirs = (rec["action"], rec["heading"], int(rec["x"]), int(rec["y"])) if rec else None
        same = theirs is None or mine == theirs
        ok &= same
        print(f"  t={t:>5}  replay {mine}  recorded {theirs}  {'ok' if same else 'DIFFERENT'}")
    if not ok:
        print("\nThe replay does not match the recording, so the test below is not valid for this game.")
        return

    for t in targets:
        state, act = saved[t]
        if a.action:
            alt = ACTION_NAMES.index(a.action)
            print(f"\nDecision t={t}: chosen input {ACTION_NAMES[act]} vs {a.action}, {a.frames} frames, without sticky actions.")
            for name, inp in ((ACTION_NAMES[act] + " (chosen)", act), (a.action, alt)):
                out = {}
                turned, frames = replay_decision(state, inp, 0.0, 0, a.frames, out)
                print(f"  {name}: {out['points']:.0f} points, {out['lives_lost']} lives lost; heading reached {ACTION_NAMES[inp]} at frame {turned}.")
                print("    first frames (frame, heading, x, y):", frames[:8])
            continue
        turned, frames = replay_decision(state, act, 0.0, 0)
        print(f"\nDecision t={t}: the agent chose {ACTION_NAMES[act]}.")
        print("  Without sticky actions, frame by frame (frame, heading, x, y):")
        for fr in frames:
            print(f"    {fr}")
        if turned is not None and turned <= 4:
            print(f"  -> She turns at frame {turned} within this decision: the turn WAS possible. "
                  "The original miss therefore needed a sticky action.")
        elif turned is not None:
            print(f"  -> She turns only at frame {turned}, after this decision.")
        else:
            print(f"  -> She does not turn within {FRAMES} frames: the turn was NOT possible at this moment, "
                  "with or without sticky actions.")
        hits = sum(1 for s in range(1, a.trials + 1)
                   if (lambda r: r is not None and r <= 4)(replay_decision(state, act, 0.25, s)[0]))
        print(f"  With sticky actions (0.25): she turned within the decision in {hits} of {a.trials} trials "
              f"({hits / a.trials:.0%}).")


if __name__ == "__main__":
    main()
