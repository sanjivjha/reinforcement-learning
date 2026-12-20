"""Chapter 4. Learning from experience.
Companion code for 'Reinforcement Learning: Trial, Error, Reward'. Recomputes every number in Chapter 4 and draws Figures 4.1 to 4.3.
Data: SMARD (Bundesnetzagentur), DE_LU day-ahead prices (run code/get_data.py first).
Tabular Monte Carlo, SARSA, Q-learning and 6-step Q-learning on the 288-state battery table
(level, hour, rank of the hour's price within its day in 4 bins), 50,000 random 2024 days per run, 3 seeds,
each with a constant step and with a decaying (averaging) step.
The learning code is the reference implementation of spec_numbers.py (same random draws, same results);
rewards are looked up from a precomputed table instead of calling step_reward each step.
Episodes are 24 steps and undiscounted (gamma = 1). Runs in about 3 to 4 minutes on a laptop CPU."""
import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN, INK, LIGHT  # noqa: E402
import battery as B  # noqa: E402

T0 = time.time()
IMG = os.path.join(ROOT, "images")
apply()
p = B.load_prices(2024)
p25 = B.load_prices(2025)
opt, per_day = B.daily_optimum(p)
opt25, _ = B.daily_optimum(p25)
clock = B.fixed_schedule((12, 13), (18, 19))
cl24, _ = B.evaluate(clock, p)
cl25, _ = B.evaluate(clock, p25)
print(f"yardsticks: optimum 2024 {opt:,.2f}, 2025 Jan-Sep {opt25:,.2f}; clock 2024 {cl24:,.2f}, 2025 {cl25:,.2f}")
NB = 4
BINS = B.day_rank_bins(p, NB)
BINS25 = B.day_rank_bins(p25, NB)


def tables(prices):
    """Reward of each (hour index, level, action) and the next level, from battery.step_reward."""
    rt = np.zeros((len(prices), 3, 3))
    for t, pr in enumerate(prices):
        for l in range(3):
            for a in range(3):
                rt[t, l, a] = B.step_reward(pr, l * B.STEP, B.U_OF_ACTION[a])[0]
    l2 = np.array([[int(round(B.step_reward(0.0, l * B.STEP, B.U_OF_ACTION[a])[1] / B.STEP)) for a in range(3)]
                   for l in range(3)])
    return rt, l2


RT, L2 = tables(p)
RT25, _ = tables(p25)

# ---------------------------------------------------------------- 4.1 the tabular state
d = int((pd.Timestamp("2024-08-20") - pd.Timestamp("2024-01-01")).days)
day = p[24 * d:24 * (d + 1)]
rank = int(np.argsort(np.argsort(day, kind="stable"), kind="stable")[12])
print(f"4.1 states: 3 levels x 24 hours x {NB} bins = {3*24*NB}; Q table entries {3*24*NB*3}")
print(f"  20 Aug 2024 12:00: price {day[12]:.2f}, rank in day {rank} (0 = cheapest), bin {BINS[24*d+12]}; "
      f"18:00 price {day[18]:.2f} bin {BINS[24*d+18]}")
env = B.BatteryEnv(p, obs="tabular", bins="day", n_bins=NB)
o, _ = env.reset(options={"day": d})
for _ in range(12):
    o, *_ = env.step(1)
print(f"  BatteryEnv index at 12:00, empty: (0*24 + 12)*4 + {BINS[24*d+12]} = {o}")

# ---------------------------------------------------------------- 4.2-4.4 hand examples on the 4-hour toy
toy = B.ToyBattery()
rA, _ = toy.rollout((0, 0, 2, 2))
G = [sum(rA[k:]) for k in range(4)]
print(f"4.2 Plan A rewards {rA}; returns from each step (gamma 1): {G}")
rC, _ = toy.rollout((0, 1, 1, 2))
print(f"  second episode from the same first move (charge, hold, hold, discharge): rewards {rC}, G_0 = {sum(rC)}")
print(f"  every-visit MC with 1/N: Q((0 MWh, hour 1), charge) = 134 after one visit, then 134 + ({sum(rC)} - 134)/2 "
      f"= {134 + (sum(rC) - 134)/2:.1f}")
alpha = 0.1
Vt = np.zeros(5)   # toy states along Plan A: (0,h1), (5,h2), (10,h3), (5,h4), end
print(f"4.3 TD(0) on Plan A, alpha {alpha}, gamma 1, V starts at 0:")
for ep in (1, 2):
    for k in range(4):
        delta = rA[k] + Vt[k + 1] - Vt[k]
        Vt[k] += alpha * delta
        if ep == 1 or k == 0:
            print(f"  pass {ep}, step {k+1}: delta = {rA[k]:.0f} + {Vt[k+1]:.2f} - {Vt[k]-alpha*delta:.2f} = {delta:.2f}"
                  f" -> V = {Vt[k]:.2f}")
print(f"  after 2 passes V = {Vt[:4].round(2).tolist()}; true returns {G}")
Vt = np.zeros(5)
for ep in range(1, 200):
    for k in range(4):
        Vt[k] += alpha * (rA[k] + Vt[k + 1] - Vt[k])
    if Vt[0] > 0 and ep < 200:
        print(f"  V(start) first turns positive after {ep} passes ({Vt[0]:.2f}); after 100 passes it is "
              f"{(lambda v: v)(None) or ''}", end="")
        break
Vt = np.zeros(5)
for ep in range(100):
    for k in range(4):
        Vt[k] += alpha * (rA[k] + Vt[k + 1] - Vt[k])
print(f"{Vt[0]:.2f}")
q_next = {"hold": 200.0, "discharge": 434.0}   # teaching values for Q((10 MWh, hour 3), .)
r = -125.0
print(f"4.4 teaching values Q(s') = {q_next}; reward {r}; Q(s, a) = 0; alpha {alpha}")
print(f"  SARSA (next action hold, chosen by exploration): target {r + q_next['hold']:.0f}, "
      f"Q <- {alpha*(r + q_next['hold']):.1f}")
print(f"  Q-learning (max over next actions): target {r + max(q_next.values()):.0f}, "
      f"Q <- {alpha*(r + max(q_next.values())):.1f}")


# ---------------------------------------------------------------- 4.5 the learning code
def greedy_profit(Q, rt=RT, bins=BINS):
    n_days = len(bins) // 24
    tot = 0.0
    for dd in range(n_days):
        lvl = 0
        for h in range(24):
            t = dd * 24 + h
            a = int(Q[lvl, h, bins[t]].argmax())
            tot += rt[t, lvl, a]
            lvl = L2[lvl, a]
    return tot


RTL, BINL, L2L = RT.tolist(), BINS.tolist(), L2.tolist()


def _amax(q):
    """argmax of a 3-list, first index on ties (same rule as numpy.argmax)."""
    return q.index(max(q))


def learn(method, eps_n=50000, alpha=0.05, eps=0.3, seed=0, eps_end=None, n=6, ckpt=0, step=None):
    """method: 'mc' (every-visit), 'q', 'sarsa', 'nq' (n-step Q-learning, uncorrected).
    step: 'const' (alpha), '1/N' (plain running mean) or 'avg' (N^-0.7, an average that still forgets);
    default '1/N' for Monte Carlo and 'const' for the TD methods, the textbook settings.
    eps_end: if given, epsilon falls linearly from eps to eps_end over the run (an epsilon schedule).
    Same random draws and arithmetic as spec_numbers.learn; Q is held in Python lists for speed,
    state index (level * 24 + hour) * NB + bin, as in BatteryEnv.
    Returns Q and visit counts N as arrays of shape (3, 24, NB, 3), and [(episode, greedy 2024 profit)]."""
    rng = np.random.default_rng(seed)
    nS = 3 * 24 * NB
    Q = [[0.0, 0.0, 0.0] for _ in range(nS)]
    N = [[0, 0, 0] for _ in range(nS)]
    curve = []
    step = step or ("1/N" if method == "mc" else "const")
    power = {"1/N": 1.0, "avg": 0.7}.get(step)

    def lr(k):
        """Step size for the k-th update of one (state, action) pair."""
        return alpha if power is None else k ** -power
    for ep in range(eps_n):
        e = eps if eps_end is None else eps + (eps_end - eps) * ep / (eps_n - 1)
        dd = rng.integers(B.ND_TRAIN)
        lvl, traj = 0, []
        s = BINL[dd * 24]
        a = rng.integers(3) if rng.random() < e else _amax(Q[s])
        for h in range(24):
            t = dd * 24 + h
            r = RTL[t][lvl][a]
            l2 = L2L[lvl][a]
            if h < 23:
                s2 = (l2 * 24 + h + 1) * NB + BINL[t + 1]
                a2 = rng.integers(3) if rng.random() < e else _amax(Q[s2])
            traj.append((s, a, r))
            if method != "mc":
                N[s][a] += 1
            if method == "q":
                Q[s][a] += lr(N[s][a]) * (r + (max(Q[s2]) if h < 23 else 0.0) - Q[s][a])
            elif method == "sarsa":
                Q[s][a] += lr(N[s][a]) * (r + (Q[s2][a2] if h < 23 else 0.0) - Q[s][a])
            elif method == "nq" and h >= n - 1:
                st, at_, _ = traj[h - n + 1]
                Gn = sum(x[2] for x in traj[h - n + 1:]) + (max(Q[s2]) if h < 23 else 0.0)
                Q[st][at_] += lr(N[st][at_]) * (Gn - Q[st][at_])
            if h < 23:
                s, a, lvl = s2, a2, l2
        if method == "nq":   # the last n-1 steps: plain returns to the end of the day
            for tau in range(24 - n + 1, 24):
                st, at_, _ = traj[tau]
                Q[st][at_] += lr(N[st][at_]) * (sum(x[2] for x in traj[tau:]) - Q[st][at_])
        if method == "mc":
            Gm = 0.0
            for s_, a_, r_ in reversed(traj):
                Gm += r_
                N[s_][a_] += 1
                if power == 1.0:
                    Q[s_][a_] += (Gm - Q[s_][a_]) / N[s_][a_]
                else:
                    Q[s_][a_] += lr(N[s_][a_]) * (Gm - Q[s_][a_])
        if ckpt and (ep + 1) % ckpt == 0:
            curve.append((ep + 1, greedy_profit(np.array(Q).reshape(3, 24, NB, 3))))
    return np.array(Q).reshape(3, 24, NB, 3), np.array(N, float).reshape(3, 24, NB, 3), curve


SEEDS = (0, 1, 2)
runs = {}
NAMES = {"mc": "Monte Carlo", "nq": "6-step Q-learning", "q": "Q-learning", "sarsa": "SARSA"}


def train(tag, method, seeds=SEEDS, **kw):
    """Train one setting on every seed; store Q, visit counts, curve and greedy profit on 2024 and 2025."""
    for sd in seeds:
        Q, N, curve = learn(method, seed=sd, **kw)
        runs[(tag, sd)] = (Q, N, curve, greedy_profit(Q), greedy_profit(Q, RT25, BINS25))


def summary(tag, label=None):
    a24 = np.array([runs[(tag, sd)][3] for sd in SEEDS])
    a25 = np.array([runs[(tag, sd)][4] for sd in SEEDS])
    print(f"  {label or tag:22s} 2024 mean {a24.mean():7,.0f} ({a24.mean()/opt:.1%}), range {a24.min():,.0f} to "
          f"{a24.max():,.0f} ({a24.min()/opt:.1%} to {a24.max()/opt:.1%}); 2025 mean {a25.mean():7,.0f} "
          f"({a25.mean()/opt25:.1%}), range {a25.min():,.0f} to {a25.max():,.0f}")
    return a24, a25


print("4.5 textbook settings: 50,000 random 2024 days, eps 0.3, gamma 1; Monte Carlo step 1/N, TD methods alpha 0.05")
print(f"  50,000 days = {50000/B.ND_TRAIN:.0f} passes over the 366 days of 2024")
for m in ("mc", "q", "sarsa"):
    train(m, m, ckpt=2500 if m in ("mc", "q") else 0)
    for sd in SEEDS:
        g24, g25 = runs[(m, sd)][3:5]
        print(f"  {m:5s} seed {sd}: 2024 {g24:9,.0f} ({g24/opt:.1%})  2025 {g25:9,.0f} ({g25/opt25:.1%})")
for m in ("mc", "q", "sarsa"):
    summary(m)
print(f"  clock rule share: 2024 {cl24/opt:.1%}, 2025 {cl25/opt25:.1%}")
for m in ("mc", "q"):
    for sd in SEEDS:
        c = runs[(m, sd)][2]
        print(f"  curve {m} seed {sd}: after 5,000 {c[1][1]:,.0f}; 25,000 {c[9][1]:,.0f}; 50,000 {c[-1][1]:,.0f}")

# ---------------------------------------------------------------- 4.6 two causes: the step size and the bootstrap
# exact continuation values V_d[h, level] for every day, grouped by the tabular state they fall into
Vday = np.stack([B.dp_optimum(p[24 * k:24 * (k + 1)])[2] for k in range(B.ND_TRAIN)])   # (ND, 25, 3)
spreads, means = [], []
for h in range(24):
    for b in range(NB):
        idx = [k for k in range(B.ND_TRAIN) if BINS[24 * k + h] == b]
        if len(idx) < 2:
            continue
        for lv in range(3):
            v = Vday[idx, h, lv]
            spreads.append(v.std()); means.append(v.mean())
print(f"4.6 exact value of the same tabular state across 2024 days: mean sd {np.mean(spreads):.1f} EUR "
      f"vs mean value {np.mean(means):.1f}")
h, b, lv = 15, 0, 1
idx = [k for k in range(B.ND_TRAIN) if BINS[24 * k + h] == b]
v = Vday[idx, h, lv]
print(f"  example state (5 MWh, 15:00, cheapest quarter of the day): {len(idx)} days; exact value "
      f"min {v.min():.2f}, median {np.median(v):.2f}, max {v.max():.2f}")
print(f"  a constant step alpha weighs recent targets like an average of 2/alpha - 1 = {2/0.05 - 1:.0f} of them; "
      f"visits per (state, action) pair in 50,000 days, Monte Carlo seed 0: median "
      f"{np.median(runs[('mc', 0)][1][runs[('mc', 0)][1] > 0]):,.0f}")

# the grid: every method with a constant step (alpha 0.05) and with an averaging step (N^-0.7; plain 1/N for MC)
train("mc_c", "mc", step="const")
train("nq", "nq")
train("nq_a", "nq", step="avg")
train("q_a", "q", step="avg", ckpt=2500)
train("sarsa_a", "sarsa", step="avg")
print("  constant step alpha = 0.05:")
for tag in ("mc_c", "nq", "q", "sarsa"):
    summary(tag, NAMES[tag.split("_")[0]])
print("  averaging step (Monte Carlo 1/N; the others N^-0.7):")
for tag in ("mc", "nq_a", "q_a", "sarsa_a"):
    summary(tag, NAMES[tag.split("_")[0]])
train("q_1n", "q", step="1/N")
summary("q_1n", "Q-learning, plain 1/N")
# more experience: does averaged Q-learning close the gap if it sees twice as many days?
train("q_a100k", "q", step="avg", eps_n=100000)
summary("q_a100k", "Q-learning N^-0.7, 100,000 days")
# predicted start value vs what the greedy policy really earns per day
for tag in ("mc", "q_a"):
    Q = runs[(tag, 0)][0]
    pred = np.mean([Q[0, 0, BINS[24 * k]].max() for k in range(B.ND_TRAIN)])
    print(f"  {tag:5s} seed 0: predicted value of an empty battery at 00:00 {pred:7.2f} per day; greedy policy earns "
          f"{runs[(tag, 0)][3]/B.ND_TRAIN:6.2f} per day; exact optimum {opt/B.ND_TRAIN:.2f}")
# greedy actions per hour at level 5
for tag in ("mc", "q_a"):
    acts = runs[(tag, 0)][0][1].argmax(-1)   # (24, NB)
    print(f"  {tag} seed 0 greedy action at 5 MWh, bins cheapest to priciest (C/./D), hours 00 to 23: "
          + " ".join("".join("C.D"[x] for x in acts[hh]) for hh in range(24)))
    print(f"    cells that differ from discharge at 19:00 to 21:00: {int((acts[19:22] != 2).sum())} of 12")

# how often does the optimum itself sit at full charge?
lv_opt = []
for k in range(B.ND_TRAIN):
    _, acts_, _ = B.dp_optimum(p[24 * k:24 * (k + 1)])
    lv = 0
    for a in acts_:
        lv = L2[lv, a]
        lv_opt.append(lv)
print(f"  the exact optimum spends {np.mean(np.array(lv_opt) == 2):.1%} of hours at 10 MWh")

# ---------------------------------------------------------------- 4.7 exploration
print("4.7 exploration: eps 0.1 against 0.3, and eps falling linearly 1.0 -> 0.05")
train("q01", "q", eps=0.1)
train("mc01", "mc", eps=0.1)
train("mcsched", "mc", eps=1.0, eps_end=0.05)
train("mcsched_a", "mc", step="avg", eps=1.0, eps_end=0.05)
for tag, label in (("q", "Q-learning eps 0.3"), ("q01", "Q-learning eps 0.1"), ("mc", "Monte Carlo eps 0.3"),
                   ("mc01", "Monte Carlo eps 0.1"), ("mcsched", "MC 1/N, eps 1.0 -> 0.05"),
                   ("mcsched_a", "MC N^-0.7, eps 1.0 -> 0.05")):
    summary(tag, label)
    Nn = runs[(tag, 0)][1]
    print(f"      seed 0: share of training steps at 10 MWh {Nn[2].sum() / Nn.sum():.1%}; "
          f"2024 per seed {[round(runs[(tag, sd)][3]) for sd in SEEDS]}")
print(f"  with eps 0.1 and a greedy policy that holds, a random charge has chance 0.1 x 1/3 per hour; two in a "
      f"row (0.1 x 1/3)^2 = {(0.1/3)**2:.4f}")

# ---------------------------------------------------------------- figures
# Figure 4.1 learning curves
fig, ax = new_fig()
for m, col, lab in (("mc", BLUE, "Monte Carlo, step 1/N"), ("q", ORANGE, "Q-learning, α = 0.05")):
    for sd in SEEDS:
        c = np.array(runs[(m, sd)][2])
        ax.plot(c[:, 0] / 1000, c[:, 1] / 1000, color=col, alpha=0.9 if sd == 0 else 0.5, lw=2 if sd == 0 else 1.4,
                label=lab if sd == 0 else None)
for sd in SEEDS:
    c = np.array(runs[("q_a", sd)][2])
    ax.plot(c[:, 0] / 1000, c[:, 1] / 1000, color=INK, lw=1.4, ls=":", label="Q-learning, averaging step" if sd == 0 else None)
ax.axhline(opt / 1000, color=GREEN, ls="--", lw=1.5, label=f"exact optimum €{opt/1000:.1f}k")
ax.axhline(cl24 / 1000, color=GREY, ls="--", lw=1.5, label=f"clock rule €{cl24/1000:.1f}k")
ax.set_xlabel("Training days (thousands)"); ax.set_ylabel("Greedy policy profit on 2024 (thousand EUR)")
ax.legend(loc="upper right", ncol=2, fontsize=8.5)
ax.set_ylim(0, opt / 1000 * 1.05)
finish(fig, ax, "A constant step swings; an averaging step settles",
       "Greedy profit on all 366 days of 2024 every 2,500 training days; 3 seeds each",
       os.path.join(IMG, "ch04_fig_01.png"))
for sd in SEEDS:
    c = np.array(runs[("q_a", sd)][2])[:, 1]
    print(f"  curve q_a seed {sd}: after 5,000 {c[1]:,.0f}; 25,000 {c[9]:,.0f}; 50,000 {c[-1]:,.0f}; "
          f"range over the last 10 checkpoints {c[-10:].min():,.0f} to {c[-10:].max():,.0f}")
for sd in SEEDS:
    c = np.array(runs[("q", sd)][2])[:, 1]
    print(f"  curve q   seed {sd}: range over the last 10 checkpoints {c[-10:].min():,.0f} to {c[-10:].max():,.0f}")

# Figure 4.2 the step-size grid
fig, ax = new_fig()
order = [("Monte Carlo", "mc_c", "mc"), ("6-step Q", "nq", "nq_a"), ("Q-learning", "q", "q_a"), ("SARSA", "sarsa", "sarsa_a")]
x = np.arange(len(order))
w = 0.38
for j, (col, lab) in enumerate(((ORANGE, "constant step α = 0.05"), (BLUE, "averaging step"))):
    sh = np.array([[runs[(o[1 + j], sd)][3] / opt * 100 for sd in SEEDS] for o in order])
    ax.bar(x + (j - 0.5) * w, sh.mean(1), w, color=col, label=lab)
    ax.errorbar(x + (j - 0.5) * w, sh.mean(1), yerr=[sh.mean(1) - sh.min(1), sh.max(1) - sh.mean(1)], fmt="none",
                ecolor=INK, capsize=3, lw=1)
ax.axhline(cl24 / opt * 100, color=GREY, ls="--", lw=1.5, label="clock rule")
ax.set_xticks(x); ax.set_xticklabels([o[0] for o in order])
ax.set_ylabel("Share of the 2024 optimum (%)"); ax.set_ylim(0, 100)
ax.legend(loc="upper right")
finish(fig, ax, "The step rule sets the spread, the bootstrap sets the level",
       "Mean of 3 seeds (bars) and range (whiskers); 100% = exact optimum for 2024",
       os.path.join(IMG, "ch04_fig_02.png"))

# Figure 4.3 greedy action heatmaps at 5 MWh
fig, axs = plt.subplots(1, 2, figsize=(6.9, 4.6), sharey=True)
cmap = ListedColormap([BLUE, "#eeeeea", ORANGE])
for axx, (m, lab) in zip(axs, (("mc", "Monte Carlo"), ("q_a", "Q-learning, averaging step"))):
    Q = runs[(m, 0)][0]
    acts = Q[1].argmax(-1)
    unvisited = runs[(m, 0)][1][1].sum(-1) == 0
    shown = np.ma.masked_where(unvisited, acts.astype(float))
    cm = cmap.copy(); cm.set_bad("white")
    axx.imshow(shown, aspect="auto", cmap=cm, vmin=0, vmax=2, origin="upper", extent=(-0.5, NB - 0.5, 23.5, -0.5))
    axx.set_title(lab, fontsize=11)
    axx.set_xticks(range(NB)); axx.set_xticklabels(["cheapest\n¼", "2nd", "3rd", "priciest\n¼"], fontsize=8.5)
    axx.set_yticks(range(0, 24, 3)); axx.grid(False)
axs[0].set_ylabel("Hour (CET)")
finish(fig, axs[0], "Same table, same data, two different policies",
       "5 MWh stored · blue charge · gray hold · orange discharge · white unvisited",
       os.path.join(IMG, "ch04_fig_03.png"))
print("figures saved:", sorted(f for f in os.listdir(IMG) if f.startswith("ch04")))
print(f"total runtime {time.time()-T0:.0f} s")
