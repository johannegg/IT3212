"""Part 4: turn the traces of the ten selected episodes into readable tables and suggest decisions to annotate.

Reads records/part4/selection.csv (made by select_part4_episodes.py) and, for each episode, the matching rows of
traces_<setting>_<policy>.npz. The traces were written during the original test games (adlib.Recorder), so nothing
is replayed: these are the decisions the agent actually made.

For every decision the trace holds what the agent saw (open directions, danger per direction, direction to the
nearest dot, power pellet, blue ghost and fruit), its four Q-values (Q-learning) or action probabilities (PPO), the
chosen action, Ms. Pac-Man's heading, positions of her and the ghosts, points gained and lives lost.

Output in records/part4/:
  episodes/<ID>_steps.csv   every decision of the episode, decoded (one row per decision)
  candidates.csv            per episode, the decisions most worth annotating, with the reason each was suggested
  overview.csv              per episode: checks against selection.csv, when lives were lost, turns that were not carried out

Walls: an action into a wall is not blocked, and she then keeps going in her heading (design decision 1.7). The
column "moves" is therefore the direction she actually takes: the chosen direction if it is open, otherwise her
heading. Danger is judged in that direction. "certainty" is about that movement: for PPO the probabilities of every
action that leads to it added up (the chosen open direction, or her heading plus all walls); for Q-learning the
best Q-value among those actions minus the best Q-value of any other movement.

Candidate decisions are only suggestions. Choose the three to annotate yourself and say why.

About sticky actions: the trace does not record whether a sticky action changed what happened. The script
therefore looks at turns: the agent chose an open direction different from its heading.
  * "turn delayed": the heading after the decision is not the chosen direction, but that way is still open, so
    the turn can still happen at the next decision. This is common even without sticky actions (game timing).
  * "missed junction": the turn did not happen and the chosen way is no longer open: she went past the junction.
    In Setting B and D a sticky action (the previous action repeated for one or more of the 4 frames) can cause
    this, but so can the game itself.
For comparison, both rates are also computed for all agents trained and tested in Setting A (no sticky actions)
and all B agents in Setting B. The difference is an observed difference only: the A and B agents were trained and
tested under different conditions, so it does not isolate the effect of sticky actions. A single case can only be
called "possibly sticky".
"""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "records" / "part4"
SELECTION = OUT / "selection.csv"
RUNS = HERE / "records" / "ad" / "runs"
POLICIES = {"q": "greedy", "ppo": "argmax"}

ACTION_NAMES = ["UP", "RIGHT", "LEFT", "DOWN"]           # same order as game/env.py
OPPOSITE = [3, 2, 1, 0]
DIRECTION_NAMES = ACTION_NAMES + ["none"]

PRE_LOSS = 5            # decisions before (and including) a lost life that are always suggested
NEAR_GHOST_PX = 24      # a dangerous ghost this close (Manhattan distance in screen pixels) with no danger registered
LOW_PROB = 0.6          # PPO: probability of the movement made below this = an uncertain decision
LOW_GAP_SHARE = 0.10    # Q-learning: the 10% of decisions with the smallest gap to the best other movement
CANDIDATES = 8          # suggestions per episode
SUCCESS_THRESHOLD = 6952  # points; same as select_part4_episodes.py
BIG_GAIN = 200          # points in one decision that count as a big gain (a ghost, a fruit, or several pellets)
MAX_START_POINTS = 300  # most points the 0-30 random start moves can give (dots and at most one power pellet)
MIN_SPACING = 3         # suggested decisions (other than the ones before a lost life) are at least this many decisions apart


def load_trace(path):
    with np.load(path) as f:
        columns = {str(name): i for i, name in enumerate(f["columns"])}
        return f["data"].astype(np.int64), f["values"].astype(np.float64), columns


def decode_danger(code):
    """Danger per direction: 0 none, 1 a dangerous ghost within 16 units, 2 within 6 units (base-3 code from adlib.Recorder)."""
    return [(int(code) // 3 ** k) % 3 for k in range(4)]


def open_list(mask):
    return [k for k in range(4) if int(mask) >> k & 1]


def turn_flags(data, c):
    """For each decision: (turn requested, turn carried out). Uses the heading at the next decision of the same game."""
    a, h, ep = data[:, c["action"]], data[:, c["heading"]], data[:, c["episode"]]
    has_next = np.zeros(len(data), bool)
    has_next[:-1] = ep[1:] == ep[:-1]
    next_heading = np.full(len(data), -1)
    next_heading[:-1] = h[1:]
    next_open = np.zeros(len(data), np.int64)
    next_open[:-1] = data[1:, c["open"]]
    is_open = (data[:, c["open"]] >> a) & 1 == 1
    still_open = (next_open >> a) & 1 == 1
    requested = has_next & (data[:, c["lost"]] == 0) & (h < 4) & (a != h) & is_open
    carried = requested & (next_heading == a)
    missed = requested & ~carried & ~still_open      # the turn did not happen and the way is gone: she passed the junction
    return requested, carried, missed


def turn_rates(paths):
    """(requested turns, share delayed, share missed) over all test games in the given trace files."""
    req = delayed = missed = 0
    for p in paths:
        data, _, c = load_trace(p)
        r, k, m = turn_flags(data, c)
        req += int(r.sum())
        missed += int(m.sum())
        delayed += int((r & ~k & ~m).sum())
    return req, delayed / req if req else float("nan"), missed / req if req else float("nan")


def nearest_dangerous_ghost(row, c):
    """Manhattan distance in screen pixels (RAM coordinates) to the nearest dangerous ghost, or -1 if there is none."""
    mask = int(row[c["dangerous"]])
    d = [abs(int(row[c[f"gx{k}"]]) - int(row[c["x"]])) + abs(int(row[c[f"gy{k}"]]) - int(row[c["y"]]))
         for k in range(4) if mask >> k & 1]
    return min(d) if d else -1


def movement_of(action, opened, heading):
    """The direction she actually moves: the action if it is open, otherwise her heading (a wall = keep going,
    design decision 1.7), or None if she stops."""
    return action if action in opened else (heading if heading in opened else None)


def movement_values(values, agent, opened, heading):
    """Value of each possible movement. Several actions can give the same movement (her heading and every wall).
    PPO: the probabilities of those actions added up. Q-learning: the best Q-value among them (what greedy compares)."""
    out = {}
    for k in range(4):
        m = movement_of(k, opened, heading)
        out.setdefault(m, []).append(float(values[k]))
    return {m: (sum(v) if agent == "ppo" else max(v)) for m, v in out.items()}


def certainty(values, agent, opened, heading, moves):
    """How sure the agent was about the movement it made. PPO: probability of that movement.
    Q-learning: its value minus the best value of any other movement (inf when there is no other movement)."""
    mv = movement_values(values, agent, opened, heading)
    if agent == "ppo":
        return mv[moves]
    others = [v for m, v in mv.items() if m != moves]
    return mv[moves] - max(others) if others else float("inf")


def analyse_episode(sel, baseline):
    agent, setting, number = sel["agent"], sel["setting"], int(sel["number"])
    data, values, c = load_trace(HERE / sel["trace_file"])
    keep = data[:, c["episode"]] == number
    data, values = data[keep], values[keep]
    requested, carried, missed = turn_flags(data, c)

    moves_all, margins = [], []
    for row, v in zip(data, values):
        opened, h = open_list(row[c["open"]]), int(row[c["heading"]])
        m = movement_of(int(row[c["action"]]), opened, h)
        moves_all.append(m)
        margins.append(certainty(v, agent, opened, h, m))
    margins = np.array(margins)
    finite = margins[np.isfinite(margins)]
    gap_cut = np.quantile(finite, LOW_GAP_SHARE) if agent == "q" and len(finite) else None
    losses = np.flatnonzero(data[:, c["lost"]] > 0)
    pre_loss = {t for l in losses for t in range(max(0, l - PRE_LOSS + 1), l + 1)}

    start_points = float(sel["score"]) - int(data[:, c["points"]].sum())
    running = start_points + np.cumsum(data[:, c["points"]])
    crossed = np.flatnonzero((running >= SUCCESS_THRESHOLD) & (running - data[:, c["points"]] < SUCCESS_THRESHOLD))
    crossing = int(crossed[0]) if len(crossed) else None

    steps = []
    for t, (row, v) in enumerate(zip(data, values)):
        a, h = int(row[c["action"]]), int(row[c["heading"]])
        nxt = int(data[t + 1, c["heading"]]) if t + 1 < len(data) else 4
        danger = decode_danger(row[c["danger"]])
        opened = open_list(row[c["open"]])
        ghost_px = nearest_dangerous_ghost(row, c)
        flags = []
        if t in pre_loss:
            flags.append(f"before life lost at t={min(l for l in losses if l >= t)}")
        if row[c["lost"]] > 0:
            flags.append("life lost in this decision")
        moves = moves_all[t]                                           # wall = keep going (1.7); None = she stops
        if a not in opened:
            flags.append(f"chose a wall, so she keeps going {DIRECTION_NAMES[moves] if moves is not None else 'nowhere (stops)'}")
        if moves is not None and danger[moves] > 0:
            flags.append(f"moved in a direction marked dangerous ({danger[moves]})")
        elif any(danger):
            flags.append("danger registered elsewhere, none in the direction taken")
        if 0 <= ghost_px <= NEAR_GHOST_PX and not any(danger):
            flags.append(f"dangerous ghost {ghost_px} px away but no danger registered")
        if (agent == "ppo" and margins[t] < LOW_PROB) or (agent == "q" and gap_cut is not None and margins[t] <= gap_cut):
            flags.append("uncertain decision")
        if missed[t]:
            flags.append("missed junction: turn not carried out and the way is gone (possibly sticky)")
        elif requested[t] and not carried[t]:
            flags.append("turn delayed")
        if int(row[c["points"]]) >= BIG_GAIN:
            flags.append(f"big gain (+{int(row[c['points']])} points)")
        if t == crossing:
            flags.append(f"score crossed the success threshold ({running[t]:g} points)")
        if int(row[c["power"]]) < 4 and moves == int(row[c["power"]]):
            flags.append("moved towards a power pellet")
        if int(row[c["blue"]]) < 4:
            flags.append(f"blue ghost near ({ACTION_NAMES[int(row[c['blue']])]})")

        step = dict(
            t=t, action=ACTION_NAMES[a], moves=DIRECTION_NAMES[moves] if moves is not None else "stops",
            heading=DIRECTION_NAMES[h], heading_after=DIRECTION_NAMES[nxt],
            open="|".join(ACTION_NAMES[k] for k in opened),
            **{f"danger_{ACTION_NAMES[k]}": danger[k] for k in range(4)},
            dot=DIRECTION_NAMES[int(row[c["dot"]])], power=DIRECTION_NAMES[int(row[c["power"]])],
            blue=DIRECTION_NAMES[int(row[c["blue"]])], fruit=DIRECTION_NAMES[int(row[c["fruit"]])],
            value_type="probability" if agent == "ppo" else "Q-value",
            **{f"value_{ACTION_NAMES[k]}": round(float(v[k]), 4) for k in range(4)},
            certainty=round(float(margins[t]), 4) if np.isfinite(margins[t]) else "only one way",
            score=round(float(running[t]), 1), lives=int(row[c["lives"]]), dots_left=int(row[c["dots_left"]]),
            maze=int(row[c["maze"]]), x=int(row[c["x"]]), y=int(row[c["y"]]), nearest_danger_px=ghost_px,
            dangerous_ghosts=bin(int(row[c["dangerous"]])).count("1"), edible_ghosts=bin(int(row[c["edible"]])).count("1"),
            points=int(row[c["points"]]), lost=int(row[c["lost"]]), flags="; ".join(flags),
        )
        steps.append(step)

    # Suggestions: the decision just before each lost life first, then the rest by how many reasons they have.
    chosen = [int(l) for l in losses] + ([crossing] if crossing is not None else [])
    weight = lambda s: sum(2 if f.startswith(("dangerous ghost", "missed junction", "moved in a direction marked", "big gain")) else 1
                           for f in s["flags"].split("; ") if f)
    for s in sorted(steps, key=lambda s: (-weight(s), margins[s["t"]], s["t"])):   # ties: the less certain decision first
        if len(chosen) >= CANDIDATES or weight(s) == 0:
            break
        if all(abs(s["t"] - t) >= MIN_SPACING for t in chosen):
            chosen.append(s["t"])
    candidates = [steps[t] for t in sorted(chosen)[:CANDIDATES]]

    trace_points = int(data[:, c["points"]].sum())
    checks = dict(
        trace_rows=len(data), decisions_in_selection=int(sel["decisions"]),
        trace_points=trace_points, score_in_selection=float(sel["score"]),
        # the game makes 0-30 random moves before the first decision (env.reset); dots eaten then count in the score only
        points_before_first_decision=float(sel["score"]) - trace_points,
        lives_lost_at="|".join(str(int(l)) for l in losses),
        turns_requested=int(requested.sum()), turns_missed=int(missed.sum()),
        missed_rate=round(float(missed.sum() / requested.sum()), 3) if requested.any() else "",
        missed_rate_A_all=round(baseline["A", agent][1], 3),
        missed_rate_B_all=round(baseline["B", agent][1], 3),
    )
    checks["matches_selection"] = (checks["trace_rows"] == checks["decisions_in_selection"]
                                   and 0 <= checks["points_before_first_decision"] <= MAX_START_POINTS)
    return steps, candidates, checks


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    with SELECTION.open(newline="", encoding="utf-8") as f:
        selection = list(csv.DictReader(f))

    baseline = {}
    print("Requested turns over all test games (A: no sticky actions, B: sticky actions 0.25):")
    for setting in ("A", "B"):
        for agent, policy in POLICIES.items():
            paths = sorted((RUNS / setting / agent).glob(f"seed*/traces_{setting}_{policy}.npz"))
            if not paths:
                raise FileNotFoundError(f"No Setting {setting} traces for {agent} in {RUNS / setting / agent}")
            n, delayed, missed = turn_rates(paths)
            baseline[setting, agent] = (delayed, missed)
            print(f"  {setting} {agent:>3}: {n} turns, delayed {delayed:.1%}, missed junction {missed:.1%} ({len(paths)} agents)")
    for agent in POLICIES:
        print(f"  Missed junctions, B minus A, {agent}: {baseline['B', agent][1] - baseline['A', agent][1]:+.1%} points. "
              "An observed difference only: the A and B agents were trained and tested under different conditions, "
              "so this does not isolate the effect of sticky actions.")

    overview, all_candidates = [], []
    for sel in selection:
        steps, candidates, checks = analyse_episode(sel, baseline)
        write_csv(OUT / "episodes" / f"{sel['id']}_steps.csv", steps)
        overview.append(dict(id=sel["id"], category=sel["category"], setting=sel["setting"], agent=sel["agent"],
                             training_seed=sel["training_seed"], episode=sel["number"], **checks))
        all_candidates += [dict(id=sel["id"], category=sel["category"], **s) for s in candidates]

    write_csv(OUT / "overview.csv", overview)
    write_csv(OUT / "candidates.csv", all_candidates)

    print("\nID  | Category           | Matches | Start points | Lives lost at (t)   | Missed junctions")
    for o in overview:
        rate = f"{o['missed_rate']:.1%}" if o["missed_rate"] != "" else "-"
        print(f"{o['id']} | {o['category']:<18} | {'yes' if o['matches_selection'] else 'NO':<7} | "
              f"{o['points_before_first_decision']:>12g} | {o['lives_lost_at'] or '-':<19} | "
              f"{o['turns_missed']} of {o['turns_requested']} ({rate}; all A {o['missed_rate_A_all']:.1%}, all B {o['missed_rate_B_all']:.1%})")
    if not all(o["matches_selection"] for o in overview):
        print("\nWARNING: at least one trace does not match selection.csv (decisions, or more than "
              f"{MAX_START_POINTS} points before the first decision). Check before using it.")
    print(f"\nWrote {OUT.relative_to(HERE)}/episodes/E01_steps.csv ... E10_steps.csv, candidates.csv and overview.csv")


if __name__ == "__main__":
    main()
