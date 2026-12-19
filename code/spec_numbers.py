"""Numbers planned for Chapters 2 to 8 in research_notes/SPEC.md.

These are the foundation values the chapter writers start from. Each chapter script (chNN.py) must
recompute the numbers it prints; this file only proves the planned examples work. Runs in about 2 minutes on CPU.
Output saved to research_notes/spec_numbers_output.txt.
"""
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import battery as B  # noqa: E402

t0 = time.time()
p = B.load_prices(2019)
p20 = B.load_prices(2020)
opt, per_day = B.daily_optimum(p)
opt20, _ = B.daily_optimum(p20)
print(f"yardsticks: 2019 optimum {opt:,.2f}; 2020 Jan-Sep optimum {opt20:,.2f}")

# ---------------------------------------------------------------- Chapter 2: bandit arms = daily clock schedules
ARMS = {"A night to evening (03,04 -> 18,19)": ((3, 4), (18, 19)),
        "B night to morning (03,04 -> 07,08)": ((3, 4), (7, 8)),
        "C midday to evening (13,14 -> 18,19)": ((13, 14), (18, 19)),
        "D afternoon to late evening (14,15 -> 19,20)": ((14, 15), (19, 20)),
        "E night to midday (02,03 -> 11,12)": ((2, 3), (11, 12))}
R = np.array([B.evaluate(B.fixed_schedule(c, d), p)[1] for c, d in ARMS.values()])  # arms x days
print("\nCh2 arms (2019, per-day profit): mean, std, share of days > 0, year total")
for (name, _), row in zip(ARMS.items(), R):
    print(f"  {name:45s} {row.mean():8.2f} {row.std():7.2f} {np.mean(row > 0):5.2f} {row.sum():10,.0f}")
best = R.sum(1).max()
print(f"  best arm in hindsight earns {best:,.0f}; uniform split (A/B/n test) earns {R.mean(0).sum():,.0f}")


def run_bandit(kind, seed, eps=0.1, c=100.0, sigma=120.0):
    rng = np.random.default_rng(seed)
    order = rng.permutation(365)          # days arrive in random order; each day one arm is played
    k = R.shape[0]
    n, s = np.zeros(k), np.zeros(k)
    tot = 0.0
    for t, d in enumerate(order, 1):
        if kind == "eps":
            a = rng.integers(k) if (rng.random() < eps or n.min() == 0) else int(np.argmax(s / np.maximum(n, 1)))
        elif kind == "ucb":
            a = int(np.argmin(n)) if n.min() == 0 else int(np.argmax(s / n + c * np.sqrt(2 * np.log(t) / n)))
        elif kind == "ts":   # Gaussian Thompson sampling, known noise sigma, flat prior
            mu = s / np.maximum(n, 1)
            draw = rng.normal(mu, sigma / np.sqrt(np.maximum(n, 1e-9)))
            draw[n == 0] = np.inf
            a = int(np.argmax(draw))
        else:
            a = rng.integers(k)
        r = R[a, d]
        n[a] += 1
        s[a] += r
        tot += r
    return tot


for kind in ("uniform", "eps", "ucb", "ts"):
    v = np.array([run_bandit(kind, sd) for sd in range(200)])
    print(f"  {kind:8s} mean total {v.mean():10,.0f}  regret vs best arm {best - v.mean():9,.0f}  (200 seeds, sd {v.std():,.0f})")

# ---------------------------------------------------------------- Chapter 3: the 6-state regime MDP
mdp = B.regime_mdp(p)
np.set_printoptions(suppress=True, linewidth=140)
print(f"\nCh3 regime MDP: threshold (median) {mdp['threshold']:.2f}; mean price low {mdp['means'][0]:.2f}, "
      f"high {mdp['means'][1]:.2f}")
print("  regime transition matrix [[P(L|L), P(H|L)], [P(L|H), P(H|H)]]:", mdp["M"].round(4).tolist())
print("  rewards R[s, a] (rows: (0,L),(0,H),(5,L),(5,H),(10,L),(10,H); cols: charge, hold, discharge):")
print(mdp["R"].round(2))
V, Q, hist = B.value_iteration(mdp["P"], mdp["R"], 0.99)
print(f"  gamma 0.99: sweeps to converge (1e-9) {len(hist)-1}; V* =", V.round(2).tolist())
feas = np.array([[1, 1, 0], [1, 1, 0], [1, 1, 1], [1, 1, 1], [0, 1, 1], [0, 1, 1]], bool)
Qm = np.where(feas, Q, -np.inf)
print("  Q* (infeasible masked):"); print(np.where(feas, Q, np.nan).round(2))
print("  greedy policy:", [B.ACTIONS[a] for a in Qm.argmax(1)])
_, _, h3 = B.value_iteration(mdp["P"], mdp["R"], 0.99, sweeps=3)
for i, v in enumerate(h3):
    print(f"  sweep {i}: {v.round(2).tolist()}")
for g in (0.9, 0.95):
    Vg, Qg, _ = B.value_iteration(mdp["P"], mdp["R"], g)
    print(f"  gamma {g}: policy", [B.ACTIONS[a] for a in np.where(feas, Qg, -np.inf).argmax(1)])
thr = mdp["threshold"]
pol = lambda h, pr, soc, day: -1.0 if pr < thr else 1.0
print(f"  the MDP's policy applied to real 2019 hours: {B.evaluate(pol, p)[0]:,.0f} EUR (model error lesson)")

# ---------------------------------------------------------------- Chapter 4: tabular learning on real days
NB = 4
BINS = B.day_rank_bins(p, NB)


def learn(method, eps_n=50000, alpha=0.05, eps=0.3, seed=0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((3, 24, NB, 3))
    N = np.zeros_like(Q)
    for _ in range(eps_n):
        d = rng.integers(365)
        lvl, traj = 0, []
        s = (0, 0, BINS[d * 24])
        a = rng.integers(3) if rng.random() < eps else int(Q[s].argmax())
        for h in range(24):
            t = d * 24 + h
            r, soc = B.step_reward(p[t], lvl * B.STEP, B.U_OF_ACTION[a])
            l2 = int(round(soc / B.STEP))
            if h < 23:
                s2 = (l2, h + 1, BINS[t + 1])
                a2 = rng.integers(3) if rng.random() < eps else int(Q[s2].argmax())
            traj.append((s, a, r))
            if method == "q":
                Q[s + (a,)] += alpha * (r + (Q[s2].max() if h < 23 else 0.0) - Q[s + (a,)])
            elif method == "sarsa":
                Q[s + (a,)] += alpha * (r + (Q[s2 + (a2,)] if h < 23 else 0.0) - Q[s + (a,)])
            if h < 23:
                s, a, lvl = s2, a2, l2
        if method == "mc":
            G = 0.0
            for s_, a_, r_ in reversed(traj):
                G += r_
                N[s_ + (a_,)] += 1
                Q[s_ + (a_,)] += (G - Q[s_ + (a_,)]) / N[s_ + (a_,)]
    return Q


def greedy_profit(Q, prices):
    bins = B.day_rank_bins(prices, NB)
    tot = 0.0
    for d in range(len(prices) // 24):
        lvl = 0
        for h in range(24):
            t = d * 24 + h
            r, soc = B.step_reward(prices[t], lvl * B.STEP, B.U_OF_ACTION[int(Q[lvl, h, bins[t]].argmax())])
            tot += r
            lvl = int(round(soc / B.STEP))
    return tot


print("\nCh4 tabular, state (level, hour, day-rank bin of 4): 288 states; 50,000 random-day episodes, "
      "alpha 0.05 (MC: 1/N), eps 0.3")
for m in ("mc", "q", "sarsa"):
    for sd in (0, 1):
        Q = learn(m, seed=sd)
        print(f"  {m:5s} seed {sd}: 2019 {greedy_profit(Q, p):9,.0f} ({greedy_profit(Q, p)/opt:.1%})  "
              f"2020 {greedy_profit(Q, p20):9,.0f} ({greedy_profit(Q, p20)/opt20:.1%})")
Qe = learn("q", eps=0.1, seed=0)
print(f"  q with eps 0.1, seed 0: 2019 {greedy_profit(Qe, p):,.0f} (too little exploration: rarely reaches full charge)")

# ---------------------------------------------------------------- Chapter 5: hand numbers
print("\nCh5 hand examples (teaching values for the network outputs)")
r = 204.64
q_online, q_target = np.array([-40.0, 95.0, 120.0]), np.array([-35.0, 110.0, 90.0])
print(f"  DQN target   y = {r} + 0.99 * max(Q_target) = {r + 0.99 * q_target.max():.2f}")
a_star = int(q_online.argmax())
print(f"  Double DQN   a* = argmax Q_online = {B.ACTIONS[a_star]}; y = {r} + 0.99 * Q_target[a*] = "
      f"{r + 0.99 * q_target[a_star]:.2f}")
rng = np.random.default_rng(0)
z = rng.normal(0, 10, size=(200000, 3)).max(1)
print(f"  max of 3 noisy estimates (true values 0, noise sd 10): mean {z.mean():.2f}; exact 10 x 0.8463 = 8.46")

# ---------------------------------------------------------------- Chapter 6: hand numbers
print("\nCh6 hand examples")
theta = np.zeros(3)
pi = np.exp(theta) / np.exp(theta).sum()
G = 45.34
grad = -pi.copy(); grad[2] += 1.0
print(f"  softmax pi = {pi.round(4).tolist()}; grad log pi(discharge) = {grad.round(4).tolist()}")
for b in (0.0, 30.0):
    th = theta + 0.01 * (G - b) * grad
    pn = np.exp(th) / np.exp(th).sum()
    print(f"  baseline {b}: weight G-b = {G-b:.2f}; theta -> {th.round(4).tolist()}; pi -> {pn.round(4).tolist()}")
rews = np.array([-175.0, -125.0, 195.0, 239.0])
V = np.array([40.0, 120.0, 230.0, 220.0, 0.0])   # teaching critic values, terminal 0
gam, lam = 0.99, 0.95
delta = rews + gam * V[1:] - V[:-1]
adv = np.zeros(4); run = 0.0
for t in range(3, -1, -1):
    run = delta[t] + gam * lam * run
    adv[t] = run
print(f"  toy Plan A, critic V = {V.tolist()}: TD errors {delta.round(2).tolist()}; GAE(0.99, 0.95) {adv.round(2).tolist()}")
mc = np.array([B.discounted_return(rews[t:], gam) for t in range(4)]) - V[:-1]
print(f"  Monte Carlo advantages G_t - V {mc.round(2).tolist()}")

# ---------------------------------------------------------------- Chapter 7: hand numbers
print("\nCh7 hand examples, clip epsilon 0.2")
for p_old, p_new, A in ((0.50, 0.65, 15.34), (0.50, 0.35, -15.34), (0.50, 0.55, 15.34), (0.50, 0.65, -15.34)):
    ratio = p_new / p_old
    obj = min(ratio * A, np.clip(ratio, 0.8, 1.2) * A)
    print(f"  pi_old {p_old}, pi_new {p_new}, ratio {ratio:.2f}, A {A:+.2f}: unclipped {ratio*A:+.2f}, "
          f"clipped objective {obj:+.2f}")
g = np.array([1.0, 0.0, 0.0, 1.0])
print(f"  GRPO group [1,0,0,1]: population std -> {((g - g.mean())/g.std()).round(3).tolist()}; "
      f"sample std -> {((g - g.mean())/g.std(ddof=1)).round(3).tolist()}")
print(f"\ntotal runtime {time.time()-t0:.0f} s")
