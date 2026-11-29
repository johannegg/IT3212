"""Part 4: choose the three decisions to annotate in each episode with a fixed rule, and write them in a readable form.

Reads records/part4/selection.csv and records/part4/episodes/<ID>_steps.csv (from analyze_part4.py).
Writes records/part4/decisions.md (open it with Markdown preview) and records/part4/decisions.csv.

Rule (the same for every episode):
  Successes:  1. the decision where the score crossed the success threshold
              2. a high-risk decision followed by no life lost
              3. a decision before the first life lost
  Failures:   1. a decision before the last life lost
              2. a decision before the first life lost
              3. a high-risk decision followed by no life lost

  Decision before a life lost: searching back from the decision BEFORE the one in which the life was lost (at
  most WINDOW decisions), the last decision where danger was registered in some direction AND at least one open
  direction had no registered danger. The log shows what the agent could choose there; whether another choice
  would have saved the life is uncertain. If there is none, the decision in which the life was lost is used and
  this is stated.
  High-risk decision followed by no life lost: the decision with the highest danger level in the direction she
  actually moved, then the nearest dangerous ghost, among decisions with no life lost in the next WINDOW decisions.
  A suggested decision is a starting point: an annotator may choose a nearby step that shows the choice more
  clearly, and must say why.
  "Direction she moved" follows design decision 1.7: an action into a wall means she keeps going in her heading.
"""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "records" / "part4"
WINDOW = 30        # decisions before a lost life that belong to that loss
CONTEXT = 5        # decisions shown before and after each chosen decision
DIRS = ["UP", "RIGHT", "LEFT", "DOWN"]


def as_int(x, default=-1):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return default


def danger(row):
    return {d: as_int(row[f"danger_{d}"], 0) for d in DIRS}


def opened(row):
    return [d for d in row["open"].split("|") if d]


def moved_danger(row):
    return danger(row).get(row["moves"], 0) if row["moves"] in DIRS else 0


def decisive_before(steps, loss):
    for t in range(loss - 1, max(-1, loss - WINDOW - 1), -1):
        dg, op = danger(steps[t]), opened(steps[t])
        if any(dg.values()) and any(dg[d] == 0 for d in op):
            return t, (f"last decision before the life lost at t = {loss} where danger was registered and an open "
                       "direction had none")
    return loss, f"no decision in the {WINDOW} before the loss had a danger-free open direction; the losing decision is used"


def riskiest_survived(steps, losses):
    near_loss = {t for l in losses for t in range(max(0, l - WINDOW), l + 1)}
    pool = [s for s in steps if as_int(s["t"]) not in near_loss and moved_danger(s) > 0]
    if not pool:
        return None, f"no decision with danger in the direction moved and no life lost in the next {WINDOW} decisions"
    px = lambda s: as_int(s["nearest_danger_px"]) if as_int(s["nearest_danger_px"]) >= 0 else 10 ** 6
    best = min(pool, key=lambda s: (-moved_danger(s), px(s), as_int(s["t"])))
    return as_int(best["t"]), (f"high risk: danger level {moved_danger(best)} in the direction moved, nearest "
                               f"dangerous ghost {px(best)} px, followed by no life lost in the next {WINDOW} decisions")


def crossing(steps):
    for s in steps:
        if "score crossed the success threshold" in s["flags"]:
            return as_int(s["t"]), "the score crossed the success threshold in this decision"
    return None, "the score never crossed the threshold in the logged decisions"


def describe(s):
    dg = danger(s)
    return {
        "t": s["t"],
        "input": s["action"],
        "moves": s["moves"],
        "after": s["heading_after"],
        "open": s["open"].replace("|", " "),
        "danger U/R/L/D": "/".join(str(dg[d]) for d in DIRS),
        "certainty": s["certainty"],
        "ghost px": s["nearest_danger_px"],
        "blue": s["blue"],
        "power": s["power"],
        "points": s["points"],
        "lost": s["lost"],
        "score": s["score"],
    }


def md_table(rows, mark):
    keys = list(rows[0])
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for r in rows:
        cells = [f"**{r[k]}**" if r["t"] == str(mark) else str(r[k]) for k in keys]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    with (OUT / "selection.csv").open(newline="", encoding="utf-8") as f:
        selection = list(csv.DictReader(f))

    md = ["# Part 4: chosen decisions", "",
          "Chosen by `choose_decisions.py` with a fixed rule (see the top of the script). "
          "The chosen decision is in **bold**; the table shows "
          f"{CONTEXT} decisions before and after it.", "",
          "Columns: *input* = the action sent; *moves* = the direction she actually moves (a wall means she keeps "
          "going, design decision 1.7); *after* = her heading at the next decision; *danger* = level per direction "
          "(1 = dangerous ghost within 16 units, 2 = within 6); *certainty* = PPO: probability of the movement, "
          "Q-learning: Q-value gap to the best other movement; *ghost px* = distance to the nearest dangerous ghost.", ""]
    out_rows = []
    for sel in selection:
        with (OUT / "episodes" / f"{sel['id']}_steps.csv").open(newline="", encoding="utf-8") as f:
            steps = list(csv.DictReader(f))
        losses = [as_int(s["t"]) for s in steps if as_int(s["lost"], 0) > 0]
        success = sel["outcome"] == "success"
        picks = []
        if success:
            picks.append(("Crossed the threshold",) + crossing(steps))
            picks.append(("High-risk decision, no life lost",) + riskiest_survived(steps, losses))
            if losses:
                picks.append(("Decision before the first life lost",) + decisive_before(steps, losses[0]))
        else:
            picks.append(("Decision before the last life lost",) + decisive_before(steps, losses[-1]))
            if len(losses) > 1:
                picks.append(("Decision before the first life lost",) + decisive_before(steps, losses[0]))
            picks.append(("High-risk decision, no life lost",) + riskiest_survived(steps, losses))

        md += [f"## {sel['id']}: {sel['category']}, {'PPO' if sel['agent'] == 'ppo' else 'Q-learning'}, "
               f"Setting {sel['setting']}", "",
               f"{float(sel['score']):,.0f} points in {sel['decisions']} decisions. Lives lost at t = "
               f"{', '.join(map(str, losses)) or 'none'}.", ""]
        for n, (label, t, reason) in enumerate(picks, 1):
            out_rows.append(dict(id=sel["id"], decision=n, label=label, t=t if t is not None else "", reason=reason))
            md.append(f"### Decision {n}: {label}" + (f" (t = {t})" if t is not None else ""))
            md.append(f"*Why this t:* {reason}.")
            md.append("")
            if t is not None:
                window = [describe(s) for s in steps[max(0, t - CONTEXT): t + CONTEXT + 1]]
                md.append(md_table(window, t))
                md.append("")
                if steps[t]["flags"]:
                    md.append(f"*Notes at t = {t}:* {steps[t]['flags']}")
                    md.append("")

    (OUT / "decisions.md").write_text("\n".join(md), encoding="utf-8")
    with (OUT / "decisions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    for r in out_rows:
        print(f"{r['id']} decision {r['decision']}: t = {r['t'] if r['t'] != '' else '-':>5}  {r['label']}")
    print(f"\nWrote {(OUT / 'decisions.md').relative_to(HERE)} and {(OUT / 'decisions.csv').relative_to(HERE)}")


if __name__ == "__main__":
    main()
