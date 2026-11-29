"""Part 4: build a page for inspecting one selected episode frame by frame.

Replays the test game exactly as eval_run did (same agent, setting and evaluation seed), saves the screen at every
decision (what the agent saw before acting), and writes one self-contained HTML page with the frames and the
decoded log of each decision (records/part4/episodes/<ID>_steps.csv). Open the page in any browser.

Run from Assignment4/score_game:
    python3 episode_viewer.py all                    # every selected episode, plus records/part4/viewer/index.html
    python3 episode_viewer.py E01                    # whole episode
    python3 episode_viewer.py E10 --from 70 --to 100 # only part of it (smaller file)
Output: records/part4/viewer/<ID>.html (or <ID>_<from>-<to>.html)

The replay is checked against the recorded positions at every decision. If they ever differ, the page says so at
the top, because the frames would then not show the recorded game.
"""

import argparse
import base64
import csv
import io
import json
import os
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import numpy as np
import torch

from adlib import HERE, SUCCESS_BONUS, load_agent, setting_of, success_line
from game.env import ScoreGame

OUT = os.path.join(HERE, "records", "part4")
DIRS = ["UP", "RIGHT", "LEFT", "DOWN"]


def png_base64(rgb):
    buf = io.BytesIO()
    mpimg.imsave(buf, rgb, format="png")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build(ep_id, start=0, stop=None):
    """Replay one episode and write its page. Returns (path, number of frames, replay matches recording)."""
    a = argparse.Namespace(id=ep_id, start=start, end=stop)
    sel = {r["id"]: r for r in read_csv(os.path.join(OUT, "selection.csv"))}[a.id]
    steps = {int(r["t"]): r for r in read_csv(os.path.join(OUT, "episodes", f"{a.id}_steps.csv"))}
    chosen = []
    if os.path.exists(os.path.join(OUT, "decisions.csv")):
        chosen = [dict(t=int(r["t"]), label=f"Decision {r['decision']}: {r['label']}")
                  for r in read_csv(os.path.join(OUT, "decisions.csv")) if r["id"] == a.id and r["t"] != ""]
    end = a.end if a.end is not None else max(steps)

    torch.set_num_threads(1)
    agent, cfg = load_agent(os.path.join(HERE, sel["run_dir"]))
    algo, setting, seed = cfg["algo"], sel["setting"], int(sel["evaluation_seed"])
    st = replace(setting_of(setting, success_line(), SUCCESS_BONUS),
                 start_maze="3" if setting == "D" else "0", step_penalty=0.0)      # as in eval_run
    g = ScoreGame(st, training=False)
    g.reset(seed)
    if algo == "q":
        agent.rng = np.random.default_rng(seed)
    else:
        agent.gen.manual_seed(seed % (2 ** 31 - 1))

    frames, mismatches, t = [], [], 0
    while t <= end:
        act = agent.greedy(agent.state(g)) if algo == "q" else agent.act(g, "argmax")[0]
        ram = g.ale.getRAM()
        rec = steps.get(t)
        if rec and (int(rec["x"]), int(rec["y"])) != (int(ram[10]), int(ram[16])):
            mismatches.append(t)
        if t >= a.start and rec:
            frames.append(png_base64(g.ale.getScreenRGB()))
        _, done, tr, _ = g.step(act)
        t += 1
        if done or tr:
            break
    g.close()

    keep = ["t", "action", "moves", "heading", "heading_after", "open"] + [f"danger_{d}" for d in DIRS] + \
           ["value_type"] + [f"value_{d}" for d in DIRS] + \
           ["certainty", "nearest_danger_px", "dot", "power", "blue", "fruit", "lives", "points", "lost", "score", "flags"]
    rows = [{k: steps[i].get(k, "") for k in keep} for i in range(a.start, a.start + len(frames))]
    name = "PPO" if sel["agent"] == "ppo" else "Q-learning"
    losses = [i for i in range(a.start, a.start + len(frames)) if steps[i]["lost"] not in ("", "0")]
    title = (f"{a.id}: {sel['category']}, {name}, Setting {setting}, training seed {sel['training_seed']}, "
             f"test game {sel['number']} (evaluation seed {seed})")
    settings = {
        "Setting": setting,
        "Sticky actions (per frame)": st.sticky,
        "Maze at test": "4 (unseen)" if setting == "D" else "1, then continues",
        "Stays on the same maze": st.keep_maze,
        "Success threshold (points)": st.success_score,
        "Evaluation seed": seed,
        "Policy at test": "greedy (highest Q-value)" if algo == "q" else "argmax (highest probability)",
        "Algorithm": name,
        "Training seed": cfg.get("seed"),
        "Training budget (env steps)": cfg.get("budget"),
        "Trained in setting": cfg.get("setting", {}).get("name", ""),
    }
    settings.update({f"hp: {k}": v for k, v in sorted(cfg.get("hp", {}).items())})
    data = dict(title=title, frames=frames, rows=rows, start=a.start, losses=losses, settings=settings,
                chosen=[c for c in chosen if a.start <= c["t"] < a.start + len(frames)], mismatches=mismatches[:20],
                agent=sel["agent"])

    os.makedirs(os.path.join(OUT, "viewer"), exist_ok=True)
    suffix = "" if (a.start == 0 and a.end is None) else f"_{a.start}-{a.start + len(frames) - 1}"
    path = os.path.join(OUT, "viewer", f"{a.id}{suffix}.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__DATA__", json.dumps(data)))
    return path, len(frames), not mismatches, title


def main():
    p = argparse.ArgumentParser()
    p.add_argument("id", help="episode ID from selection.csv, e.g. E01, or 'all' for every selected episode")
    p.add_argument("--from", dest="start", type=int, default=0)
    p.add_argument("--to", dest="end", type=int, default=None)
    a = p.parse_args()
    ids = [r["id"] for r in read_csv(os.path.join(OUT, "selection.csv"))] if a.id == "all" else [a.id]
    built = []
    for ep_id in ids:
        print(f"{ep_id}: replaying ...", flush=True)
        path, n, ok, title = build(ep_id, a.start, a.end)
        built.append((path, title, ok))
        print(f"{ep_id}: {n} frames, replay {'matches' if ok else 'DIFFERS from'} the recording -> {os.path.relpath(path, HERE)}")
    if a.id == "all":
        items = "".join(f'<li><a href="{os.path.basename(pth)}">{t}</a>{"" if ok else " (replay differs from recording)"}</li>'
                        for pth, t, ok in built)
        index = os.path.join(OUT, "viewer", "index.html")
        with open(index, "w", encoding="utf-8") as f:
            f.write('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Part 4 episodes</title>'
                    '<style>body{font-family:system-ui,sans-serif;margin:24px}li{margin:6px 0}</style></head><body>'
                    f'<h1>Part 4: selected episodes</h1><ul>{items}</ul></body></html>')
        print(f"\nOpen {os.path.relpath(index, HERE)} in a browser.")
    else:
        print(f"Open {os.path.relpath(built[0][0], HERE)} in a browser.")


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Episode viewer</title>
<style>
 body{font-family:system-ui,-apple-system,sans-serif;margin:16px;background:#fafafa;color:#222}
 h1{font-size:16px;margin:0 0 8px}
 .warn{background:#fde2e1;border:1px solid #e0a3a0;padding:6px 10px;margin-bottom:8px;border-radius:4px}
 .wrap{display:flex;gap:20px;align-items:flex-start}
 .main{flex:none;width:400px}
 .side{flex:1;min-width:0;max-width:720px;overflow-x:auto}
 #screen{width:400px;height:525px;image-rendering:pixelated;border:1px solid #ccc;background:#000}
 .controls{margin:8px 0;display:flex;gap:6px;align-items:center;flex-wrap:wrap}
 button{padding:4px 10px;font-size:13px;cursor:pointer}
 input[type=range]{width:400px}
 table{border-collapse:collapse;font-size:13px}
 td,th{border:1px solid #ddd;padding:3px 8px;text-align:left;vertical-align:top}
 th{background:#f0f0f0;font-weight:600;white-space:nowrap}
 .ctx td{font-size:12px;padding:2px 6px;white-space:nowrap} .ctx tr.cur{background:#fff3c4;font-weight:600}
 .jump{display:flex;gap:6px;flex-wrap:wrap;margin-top:6px} .jump button{font-size:12px}
 .lost{color:#b00020;font-weight:600} .d1{background:#fff0cc} .d2{background:#ffd0cc}
 .hint{font-size:12px;color:#666;margin-top:6px}
</style></head><body>
<h1 id="title"></h1><div id="warn"></div>
<div class="wrap">
 <div class="main">
  <img id="screen" alt="game screen">
  <div class="controls" style="max-width:400px">
   <button id="first">|&lt;</button><button id="back">&lt; 1</button><button id="play">Play</button>
   <button id="next">1 &gt;</button><button id="last">&gt;|</button>
   <label>Speed <select id="speed"><option value="400">slow</option><option value="150" selected>normal</option><option value="50">fast</option></select></label>
   <label>Go to t <input id="goto" type="number" style="width:70px"></label>
  </div>
  <input id="slider" type="range" min="0" value="0">
  <div class="jump" id="jumps"></div>
  <div class="hint">Keys: left/right arrow = one decision, shift+arrow = 10, space = play/pause. The screen is what the agent saw before acting at t.</div>
 </div>
 <div class="side">
  <table id="info"></table>
  <h1 style="margin-top:14px">Decisions around t</h1>
  <table class="ctx" id="ctx"></table>
  <details style="margin-top:14px"><summary style="cursor:pointer;font-weight:600">Settings and agent configuration</summary>
   <table id="settings" style="margin-top:6px"></table></details>
 </div>
</div>
<script>
const D = __DATA__;
const N = D.frames.length; let i = 0, timer = null;
const $ = id => document.getElementById(id);
$("title").textContent = D.title;
if (D.mismatches.length) $("warn").innerHTML = '<div class="warn">The replay differs from the recording at t = ' + D.mismatches.join(", ") + '. The frames may not show the recorded game.</div>';
$("slider").max = N - 1;
const DIRS = ["UP","RIGHT","LEFT","DOWN"];
function dangerCell(v){ return '<td class="' + (v==="2"?"d2":v==="1"?"d1":"") + '">' + v + '</td>'; }
function show(k){
  i = Math.max(0, Math.min(N-1, k)); const r = D.rows[i];
  $("screen").src = "data:image/png;base64," + D.frames[i]; $("slider").value = i;
  const vt = D.agent === "ppo" ? "Probability" : "Q-value";
  let h = '<tr><th>t</th><td>' + r.t + (r.lost !== "0" ? ' <span class="lost">life lost</span>' : '') + '</td></tr>';
  h += '<tr><th>Input / moves</th><td>' + r.action + ' &rarr; ' + r.moves + '</td></tr>';
  h += '<tr><th>Heading now / next</th><td>' + r.heading + ' / ' + r.heading_after + '</td></tr>';
  h += '<tr><th>Open</th><td>' + r.open.split("|").join(", ") + '</td></tr>';
  h += '<tr><th></th><td><table><tr><th></th>' + DIRS.map(d=>'<th>'+d+'</th>').join("") + '</tr>' +
       '<tr><th>Danger</th>' + DIRS.map(d=>dangerCell(r["danger_"+d])).join("") + '</tr>' +
       '<tr><th>' + vt + '</th>' + DIRS.map(d=>'<td' + (d===r.action?' style="font-weight:600"':'') + '>' + r["value_"+d] + '</td>').join("") + '</tr></table></td></tr>';
  h += '<tr><th>Certainty (movement)</th><td>' + r.certainty + '</td></tr>';
  h += '<tr><th>Nearest dangerous ghost</th><td>' + (r.nearest_danger_px === "-1" ? "none" : r.nearest_danger_px + " px") + '</td></tr>';
  h += '<tr><th>Dot / power / blue / fruit</th><td>' + [r.dot, r.power, r.blue, r.fruit].join(" / ") + '</td></tr>';
  h += '<tr><th>Points / score / lives</th><td>+' + r.points + ' / ' + r.score + ' / ' + r.lives + '</td></tr>';
  h += '<tr><th>Notes</th><td style="max-width:360px">' + (r.flags || "") + '</td></tr>';
  $("info").innerHTML = h;
  let c = '<tr><th>t</th><th>input</th><th>moves</th><th>after</th><th>open</th><th>danger U/R/L/D</th><th>cert.</th><th>ghost px</th><th>points</th><th>lost</th></tr>';
  for (let j = Math.max(0,i-4); j <= Math.min(N-1,i+4); j++){
    const q = D.rows[j];
    c += '<tr class="' + (j===i?"cur":"") + '"><td>' + q.t + '</td><td>' + q.action + '</td><td>' + q.moves + '</td><td>' + q.heading_after +
         '</td><td>' + q.open.split("|").map(x=>x[0]).join("") + '</td><td>' + DIRS.map(d=>q["danger_"+d]).join("/") + '</td><td>' + q.certainty +
         '</td><td>' + q.nearest_danger_px + '</td><td>' + q.points + '</td><td>' + q.lost + '</td></tr>';
  }
  $("ctx").innerHTML = c;
}
function jumpTo(t){ show(t - D.start); }
const j = $("jumps");
D.chosen.forEach(c => { const b = document.createElement("button"); b.textContent = c.label + " (t=" + c.t + ")"; b.onclick = () => jumpTo(c.t); j.appendChild(b); });
D.losses.forEach(t => { const b = document.createElement("button"); b.textContent = "Life lost t=" + t; b.onclick = () => jumpTo(t); j.appendChild(b); });
function stop(){ clearInterval(timer); timer = null; $("play").textContent = "Play"; }
function play(){ if (timer) return stop(); $("play").textContent = "Pause"; timer = setInterval(() => { if (i >= N-1) stop(); else show(i+1); }, +$("speed").value); }
$("first").onclick = () => show(0); $("last").onclick = () => show(N-1);
$("back").onclick = () => show(i-1); $("next").onclick = () => show(i+1);
$("play").onclick = play; $("speed").onchange = () => { if (timer) { stop(); play(); } };
$("slider").oninput = e => show(+e.target.value);
$("goto").onchange = e => jumpTo(+e.target.value);
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  if (e.key === "ArrowRight") show(i + (e.shiftKey ? 10 : 1));
  else if (e.key === "ArrowLeft") show(i - (e.shiftKey ? 10 : 1));
  else if (e.key === " ") { e.preventDefault(); play(); }
});
$("settings").innerHTML = Object.entries(D.settings).map(([k,v]) => '<tr><th>' + k + '</th><td>' + v + '</td></tr>').join("");
show(0);
</script></body></html>
"""

if __name__ == "__main__":
    main()
