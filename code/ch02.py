"""Chapter 2. Bandits: learning which choice pays.
Companion code for 'Reinforcement Learning: Trial, Error, Reward'. Recomputes every number in Chapter 2 and draws Figures 2.1 to 2.3.
Data: SMARD (Bundesnetzagentur), DE_LU day-ahead prices (run code/get_data.py first).
Runs in about 20 seconds on a laptop CPU."""
import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN, PALETTE  # noqa: E402
import battery as B  # noqa: E402

IMG = os.path.join(ROOT, "images")
apply()
p = B.load_prices(2024)
opt, per_day = B.daily_optimum(p)
dates = pd.date_range("2024-01-01", periods=B.ND_TRAIN)

# ---------------------------------------------------------------- 2.1 five arms = five daily clock schedules
ARMS = {"A": ("midday to evening", (12, 13), (18, 19)),
        "B": ("night to evening", (3, 4), (18, 19)),
        "C": ("night to morning", (3, 4), (7, 8)),
        "D": ("afternoon to late evening", (14, 15), (19, 20)),
        "E": ("night to midday", (2, 3), (11, 12))}
NAMES = list(ARMS)
R = np.array([B.evaluate(B.fixed_schedule(c, d), p)[1] for _, c, d in ARMS.values()])  # arms x days
K = len(NAMES)
print("2.1 arms (2024 per-day profit): mean, sd, share of days > 0, year total")
for n, row in zip(NAMES, R):
    nm, c, d = ARMS[n]
    print(f"  {n} {nm:26s} charge {c} discharge {d}: mean {row.mean():7.2f} sd {row.std():7.2f} "
          f"share>0 {np.mean(row > 0):.2f} year {row.sum():10,.2f}")
best = R.sum(1).max()
ibest = int(R.sum(1).argmax())
print(f"  best arm {NAMES[ibest]} earns {best:,.2f}; uniform split earns {R.mean(0).sum():,.2f} in expectation")
print(f"  days on which A is the best of the five: {np.mean(R.argmax(0) == 0):.1%}; "
      f"days on which A loses money: {(R[0] < 0).sum()}")

ratio = R.std(1) / np.abs(R.mean(1))
print(f"  sd / |mean| per arm: {ratio.round(1).tolist()}; interquartile range per arm: "
      f"{(np.percentile(R, 75, 1) - np.percentile(R, 25, 1)).round(0).tolist()}")
print(f"  gap A minus each arm's mean: {(R[0].mean() - R.mean(1)).round(2).tolist()}; "
      f"A minus the mean of all five: {R[0].mean() - R.mean():.2f}; share of days arm E loses money {np.mean(R[4] < 0):.0%}")
# incremental mean by hand: first three days of 2024 on arm A
q, n = 0.0, 0
print("  incremental mean on arm A, first three days of 2024:")
for k in range(3):
    r = R[0, k]
    n += 1
    q_new = q + (r - q) / n
    print(f"    {dates[k].date()} reward {r:8.2f}: Q <- {q:.2f} + ({r:.2f} - {q:.2f})/{n} = {q_new:.2f}")
    q = q_new
print(f"    check: plain mean {R[0, :3].mean():.2f}; ratio to the arm's year mean {R[0, :3].mean()/R[0].mean():.1f}")


# ---------------------------------------------------------------- 2.2-2.4 the four strategies
def run_bandit(kind, seed, eps=0.1, c=400.0, sigma=500.0, m=10):
    """Days arrive in shuffled order; each day one arm is played. Same algorithm as spec_numbers.py.
    Returns total profit, the arm played each round, and per-round regret vs arm A on the same day."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(B.ND_TRAIN)
    n, s = np.zeros(K), np.zeros(K)
    arms = np.zeros(B.ND_TRAIN, int)
    tot = 0.0
    for t, d in enumerate(order, 1):
        if kind == "eps":
            a = rng.integers(K) if (rng.random() < eps or n.min() == 0) else int(np.argmax(s / np.maximum(n, 1)))
        elif kind == "ucb":
            a = int(np.argmin(n)) if n.min() == 0 else int(np.argmax(s / n + c * np.sqrt(2 * np.log(t) / n)))
        elif kind == "ts":
            mu = s / np.maximum(n, 1)
            draw = rng.normal(mu, sigma / np.sqrt(np.maximum(n, 1e-9)))
            draw[n == 0] = np.inf
            a = int(np.argmax(draw))
        elif kind == "etc":   # explore-then-commit: m rounds per arm in turn, then the test's winner for good
            if t == m * K + 1:
                commit = int(np.argmax(s / n))
            a = (t - 1) % K if t <= m * K else commit
        else:
            a = rng.integers(K)
        r = R[a, d]
        n[a] += 1
        s[a] += r
        tot += r
        arms[t - 1] = a
    regret = np.cumsum(R[ibest, order] - R[arms, order])
    return tot, arms, regret


SEEDS = range(200)
res = {}
for kind in ("uniform", "eps", "ucb", "ts"):
    out = [run_bandit(kind, sd) for sd in SEEDS]
    res[kind] = out
    tots = np.array([o[0] for o in out])
    shareA = np.mean([np.mean(o[1] == 0) for o in out])
    print(f"2.2-2.5 {kind:8s} mean total {tots.mean():10,.0f} regret {best - tots.mean():8,.0f} "
          f"(sd {tots.std():,.0f}; worst seed {tots.min():,.0f}); share of days on arm A {shareA:.1%}")
for kind in ("eps", "ucb", "ts"):
    tots = np.array([o[0] for o in res[kind]])
    print(f"  {kind}: mean total as share of arm A {tots.mean()/best:.1%}")
eps_reg = np.array([o[2][-1] for o in res["eps"]])
bad = eps_reg > 40000
print(f"  eps runs with regret > 40,000: {bad.sum()}; their share of days on A {np.mean([np.mean(o[1] == 0) for o, b in zip(res['eps'], bad) if b]):.1%}, "
      f"most-played arm in those runs: {np.bincount([np.bincount(o[1], minlength=K).argmax() for o, b in zip(res['eps'], bad) if b], minlength=K).tolist()}")
# epsilon sweep
for e in (0.05, 0.2, 0.3):
    t_ = np.array([run_bandit("eps", sd, eps=e)[0] for sd in SEEDS])
    print(f"  eps {e}: mean total {t_.mean():,.0f}")
for c in (100.0, 200.0, 800.0, 1.0):
    t_ = np.array([run_bandit("ucb", sd, c=c)[0] for sd in SEEDS])
    print(f"  ucb c={c}: mean total {t_.mean():,.0f}")

# UCB worked example: the state of seed 0 after 20 rounds
rng = np.random.default_rng(0)
order = rng.permutation(B.ND_TRAIN)
n, s = np.zeros(K), np.zeros(K)
for t, d in enumerate(order, 1):
    a = int(np.argmin(n)) if n.min() == 0 else int(np.argmax(s / n + 400 * np.sqrt(2 * np.log(t) / n)))
    if t == 21:
        mu = s / n
        bonus = 400 * np.sqrt(2 * np.log(t) / n)
        print(f"  UCB seed 0 at round t = {t}: counts {n.astype(int).tolist()}, means {mu.round(2).tolist()}")
        print(f"    bonus 400*sqrt(2 ln {t} / N) = {bonus.round(2).tolist()}; score {(mu + bonus).round(2).tolist()} "
              f"-> plays {NAMES[a]}; ln 21 = {np.log(21):.3f}")
        break
    n[a] += 1
    s[a] += R[a, d]

# Thompson worked example: belief widths
for nn in (1, 4, 10, 100):
    print(f"  Thompson belief sd after {nn} plays: 500/sqrt({nn}) = {500/np.sqrt(nn):.1f}")
# probability arm A's draw beats arm B's with given means/counts (from the seed-0 state above)
mu = s / np.maximum(n, 1)
print(f"  seed-0 state at t=21: P(draw A > draw B) under the Gaussian beliefs = "
      f"{__import__('scipy.stats', fromlist=['norm']).norm.cdf((mu[0]-mu[1]) / np.sqrt(500**2/n[0] + 500**2/n[1])):.2f}")

# ---------------------------------------------------------------- 2.5 the A/B test, and explore-then-commit
print(f"2.5 uniform split, expected: {R.mean(0).sum():,.2f}; regret {best - R.mean(0).sum():,.2f}")
for m in (5, 10, 20, 40):
    out = [run_bandit("etc", sd, m=m) for sd in SEEDS]
    tots = np.array([o[0] for o in out])
    picked = np.array([o[1][-1] for o in out])
    print(f"  explore-then-commit, {m} days per arm ({m*K} test days): mean total {tots.mean():,.0f}, "
          f"regret {best - tots.mean():,.0f}, commits to A in {np.mean(picked == 0):.0%} of seeds")
# how noisy is a 10-day mean? standard error of arm A vs gap to B
for m in (10, 20):
    se = np.sqrt((R[0].var() + R[1].var()) / m)
    print(f"  {m}-day test: standard error of (mean A - mean B) {se:.1f} against a true gap of "
          f"{R[0].mean()-R[1].mean():.2f}")

# ---------------------------------------------------------------- 2.6 when a bandit is not enough
oracle = R.max(0).sum()
print(f"2.6 best single arm {best:,.2f} = {best/opt:.1%} of the exact optimum {opt:,.2f}")
print(f"  best of the five schedules picked per day with hindsight: {oracle:,.2f} ({oracle/opt:.1%})")
# a simple context known a day ahead: is the day's cheapest hour between 10:00 and 16:00?
mins = p.reshape(-1, 24).argmin(1)
ctx = ((mins >= 10) & (mins <= 16)).astype(int)
ctx_best = sum(R[:, ctx == k].sum(1).max() for k in (0, 1))
print(f"  context 'cheapest hour 10-16' on {ctx.sum()} days; best arm per context: "
      f"{[NAMES[int(R[:, ctx == k].sum(1).argmax())] for k in (0, 1)]}; total {ctx_best:,.2f} ({ctx_best/opt:.1%})")
for k in (0, 1):
    print(f"    context {k}: arm totals {R[:, ctx == k].sum(1).round(0).tolist()}")

# ---------------------------------------------------------------- figures
# Figure 2.1 per-day profit of each arm
fig, ax = new_fig()
bp = ax.boxplot([R[i] for i in range(K)], orientation="horizontal", widths=0.55, patch_artist=True, showfliers=True,
                flierprops=dict(marker=".", ms=3, color=GREY, alpha=0.5), medianprops=dict(color="black"))
for i, b in enumerate(bp["boxes"]):
    b.set(facecolor=BLUE if i == 0 else "#dde6f6", edgecolor=GREY)
ax.scatter(R.mean(1), np.arange(1, K + 1), color=ORANGE, zorder=5, label="mean", s=30)
ax.axvline(0, color=GREY, lw=1)
ax.set_yticks(np.arange(1, K + 1))
ax.set_yticklabels([f"{n}: {ARMS[n][0]}" for n in NAMES])
ax.invert_yaxis()
ax.set_xlabel("Profit per day (EUR)")
ax.set_xlim(-1500, 2500)
ax.legend(loc="lower right")
finish(fig, ax, "One arm is best on average, none is safe on a day",
       "Per-day profit of five clock schedules, DE_LU 2024 (x-axis cut at −1,500 and 2,500)",
       os.path.join(IMG, "ch02_fig_01.png"))

# Figure 2.2 cumulative regret
fig, ax = new_fig()
t = np.arange(1, B.ND_TRAIN + 1)
for kind, col, lab in (("uniform", GREY, "uniform split (A/B/n test)"), ("eps", ORANGE, "ε-greedy, ε = 0.1"),
                       ("ts", GREEN, "Thompson sampling"), ("ucb", BLUE, "UCB, c = 400")):
    reg = np.array([o[2] for o in res[kind]])
    med = np.median(reg, 0)
    ax.plot(t, med / 1000, color=col, label=lab)
    if kind != "uniform":
        ax.fill_between(t, np.percentile(reg, 25, 0) / 1000, np.percentile(reg, 75, 0) / 1000, color=col, alpha=0.12)
ax.set_xlabel("Day played (shuffled 2024 days)")
ax.set_ylabel("Cumulative regret (thousand EUR)")
ax.legend(loc="upper left")
finish(fig, ax, "Bandits stop paying for exploration; a uniform test never does",
       "Median regret against arm A over 200 seeds; bands show the middle 50%",
       os.path.join(IMG, "ch02_fig_02.png"))

# Figure 2.3 share of days on arm A, by 30-day block
fig, ax = new_fig()
blocks = np.arange(0, B.ND_TRAIN, 30)
mid = np.array([b + min(30, B.ND_TRAIN - b) / 2 for b in blocks])
for kind, col, lab in (("eps", ORANGE, "ε-greedy, ε = 0.1"), ("ts", GREEN, "Thompson sampling"),
                       ("ucb", BLUE, "UCB, c = 400")):
    arms_k = np.array([o[1] for o in res[kind]])
    share = [np.mean(arms_k[:, b:b + 30] == 0) * 100 for b in blocks]
    ax.plot(mid, share, color=col, marker="o", ms=4, label=lab)
ax.axhline(20, color=GREY, lw=1.5, ls="--", label="uniform split (20%)")
ax.set_xlabel("Day played (center of each 30-day block)")
ax.set_ylabel("Share of days on arm A (%)")
ax.set_ylim(0, 100)
ax.legend(loc="lower right")
finish(fig, ax, "All three bandits move their days onto the best arm",
       "Share of plays on arm A in each 30-day block, mean of 200 seeds",
       os.path.join(IMG, "ch02_fig_03.png"))
for kind in ("uniform", "eps", "ucb", "ts"):
    med = np.median(np.array([o[2] for o in res[kind]]), 0)
    print(f"  {kind}: median regret slope, days 100-366: {(med[B.ND_TRAIN - 1]-med[99])/(B.ND_TRAIN - 100):.1f} EUR per day")
arms_ucb = np.array([o[1] for o in res["ucb"]])
for kind in ("eps", "ucb", "ts"):
    reg = np.array([o[2][-1] for o in res[kind]])
    print(f"  {kind}: median final regret {np.median(reg):,.0f}, mean {reg.mean():,.0f}, "
          f"seeds with regret above 40,000: {np.sum(reg > 40000)}")
first30 = arms_ucb[:, :30]
last = arms_ucb[:, 300:]
print(f"figures: UCB share on A in days 1-30 {np.mean(first30 == 0):.0%}, days 301-366 {np.mean(last == 0):.0%}")
print("figures saved:", sorted(f for f in os.listdir(IMG) if f.startswith("ch02")))
