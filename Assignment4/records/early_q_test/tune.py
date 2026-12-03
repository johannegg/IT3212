"""Tuning harness (copy of the Part 2 code, nothing written to the repo).
Same env, budget and step counting as Part 2. Tuning train seeds 100+, tuning games 30,000,000+ (held-out 10M never used)."""
import sys, os, json, time, numpy as np, torch
from collections import deque
from dataclasses import replace
from multiprocessing import Pool
from pacman_rl.env import PacmanTask, SETTINGS, N_STATES, RAM_FRIGHT_TIMER
from pacman_rl.experiment import action_mask, make_agent, DEFAULTS
from pacman_rl.agents import QLearning
TUNE_EVAL = 30_000_000
OPP = {0:3,3:0,1:2,2:1}
class QL(QLearning):
    def __init__(s, lam=0.0, cut=True, lastdir=False, **k):
        super().__init__(**k); s.lam, s.cut, s.e = lam, cut, {}
        if lastdir: s.q = np.zeros((N_STATES*5, 4))
    def upd(s, sid, a, r, n, term, nm, greedy):
        if s.lam == 0: return s.update(sid, a, r, n, term, nm)
        if s.cut and not greedy: s.e = {}
        d = (r if term else r + s.gamma*s.q[n][nm].max()) - s.q[sid, a]
        s.e[(sid, a)] = 1.0
        for k, v in list(s.e.items()):
            s.q[k] += s.alpha*d*v
            v *= s.gamma*s.lam
            if v < 0.01: del s.e[k]
            else: s.e[k] = v
        if term: s.e = {}
def run(job):
    name, hp, seed, budget, n_eval = job
    torch.set_num_threads(1); t0 = time.time()
    h = dict(alpha=0.1, gamma=0.99, eps_end=0.05, eps_decay_frac=0.5, lam=0.0, cut=True, nofreeze=False, lastdir=False); h.update(hp)
    task = PacmanTask(SETTINGS['B'])
    ag = QL(lam=h['lam'], cut=h['cut'], lastdir=h['lastdir'], alpha=h['alpha'], gamma=h['gamma'], eps_end=h['eps_end'], eps_decay_steps=int(h['eps_decay_frac']*budget), seed=seed)
    S = (lambda sid, last: sid*5+last) if h['lastdir'] else (lambda sid, last: sid)
    steps = ep = 0; tr = []
    def flush(x): ag.upd(*x[:7])
    while steps < budget:
        sid, obs, info = task.reset(seed*1_000_000+ep); steps += info['env_steps']; ep += 1; last = 4; Q = deque(); s = S(sid, last); ag.e = {}; n_learn=0
        while True:
            m = action_mask(obs); a = ag.act(s, steps, m)
            g = ag.q[s, a] >= ag.q[s][m].max() - 1e-12
            sid2, obs2, r, term, trunc, info = task.step(a); steps += 1; s2 = S(sid2, a)
            ram = task.ale.getRAM(); pos = (int(ram[10]), int(ram[16]))
            x = [s, a, r, s2, term, action_mask(obs2), g, pos]
            if h['nofreeze']:
                Q.append(x)
                if len(Q) > 26: flush(Q.popleft())
            else: flush(x)
            s, obs, last = s2, obs2, a
            if term or trunc or steps >= budget: break
        if h['nofreeze']:
            if info['outcome'] == 'failure':
                end = Q[-1][7]; k = 0
                while len(Q) > 1 and Q[-1][7] == end and Q[-2][7] == end: Q.pop(); k += 1
                Q[-1][4] = True
            while Q: flush(Q.popleft())
        if steps > budget-50_000: tr.append((info['outcome'] == 'success', info['dots_eaten']))
    # evaluation on tuning games, no learning
    out = []; rev = []
    for i in range(n_eval):
        sid, obs, info = task.reset(TUNE_EVAL+i); s = S(sid, 4); A = []; ret = 0
        while True:
            a = ag.greedy(s, action_mask(obs)); A.append(a)
            sid, obs, r, term, trunc, info = task.step(a); s = S(sid, a); ret += r
            if term or trunc: break
        out.append((info['outcome'] == 'success', info['dots_eaten'], ret, task.t, info['outcome'] == 'timeout'))
        rev.append(np.mean([OPP[A[j]] == A[j-1] for j in range(1, len(A))]))
    o = np.array(out, float).mean(0); task.close()
    return dict(name=name, hp=hp, algo='q', seed=seed, success=o[0], dots=o[1], ret=o[2], length=o[3], timeout=o[4], reversal=float(np.mean(rev)),
                train_success=float(np.mean([t[0] for t in tr])), train_dots=float(np.mean([t[1] for t in tr])), steps=steps, minutes=(time.time()-t0)/60)
if __name__ == '__main__':
    cfgs = json.load(open(sys.argv[1])); seeds = [int(x) for x in sys.argv[2].split(',')]; log = sys.argv[3]; w = int(sys.argv[4])
    budget = int(sys.argv[5]) if len(sys.argv) > 5 else 300_000; ne = int(sys.argv[6]) if len(sys.argv) > 6 else 100
    jobs = [(n, h, s, budget, ne) for s in seeds for n, h in cfgs.items()]
    with Pool(w, maxtasksperchild=1) as p:
        for r in p.imap_unordered(run, jobs, chunksize=1):
            r['when'] = time.strftime('%F %T'); open(log, 'a').write(json.dumps(r, default=float)+'\n'); print(r['name'], r['seed'], round(r['success'],3), round(r['dots'],1), round(r['minutes'],1), flush=True)
