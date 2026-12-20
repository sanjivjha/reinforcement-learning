"""Chapter 5. Deep value learning.
Companion code for 'Reinforcement Learning: Trial, Error, Reward'. Recomputes every number in Chapter 5 and draws Figures 5.1 to 5.4.
Data: SMARD (Bundesnetzagentur), DE_LU day-ahead prices (run code/get_data.py first).
Runs in about 3 minutes on a 2-core laptop CPU (16 short DQN runs in two processes)."""
import os
import sys
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate, stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN, INK, MUTED, LIGHT  # noqa: E402
import battery as B  # noqa: E402
import vecbattery as VB  # noqa: E402
import agents as AG  # noqa: E402

IMG = os.path.join(ROOT, "images")
OUT = os.path.join(ROOT, "code", "out")
os.makedirs(OUT, exist_ok=True)
apply()
T0 = time.time()
YS = VB.yardsticks()
OPT24, OPT25 = YS[2024]["opt"], YS[2025]["opt"]
print(f"yardsticks: optimum 2024 {OPT24:,.2f}, 2025 {OPT25:,.2f}; clock 2024 {YS[2024]['clock']:,.2f}, "
      f"2025 {YS[2025]['clock']:,.2f}")
print("vectorized battery matches BatteryEnv(obs='features'):", VB.check_against_env(AG.P24))

# ---------------------------------------------------------------- 5.1 from a table to a function
o = AG.V24.obs([232], 12, np.zeros(1))[0]
print("\n5.1 features at 12:00 on 20 Aug 2024, empty battery:", o.round(4).tolist())
print(f"  day mean {AG.V24.mean[232]:.2f}, min {AG.V24.min[232]:.2f}, max {AG.V24.max[232]:.2f}")
net = AG.mlp(3)
sizes = [(6, 64), (64, 64), (64, 3)]
print("  weights per layer (in x out + bias):", [i * o_ + o_ for i, o_ in sizes], "total", AG.n_weights(net))
print(f"  tabular Q of Chapter 4: 288 states x 3 actions = {288 * 3} numbers")

# Figure 5.1: the network
fig, ax = new_fig(h=4.2)
ax.axis("off"); ax.grid(False)
ax.set_xlim(-0.6, 4.2); ax.set_ylim(-0.7, 6.4)
layers = [("6 features", ["stored/10", "sin hour", "cos hour", "price/100", "day mean/100", "price position"]),
          ("64 units", None), ("64 units", None), ("Q per action", ["Q(s, charge)", "Q(s, hold)", "Q(s, discharge)"])]
xs = [0.3, 1.5, 2.5, 3.5]
pos = []
for (title, labels), x in zip(layers, xs):
    n = len(labels) if labels else 7
    ys = np.linspace(5.4, 0.2, n) if n > 3 else np.array([4.2, 2.8, 1.4])
    pts = []
    for k, y in enumerate(ys):
        dots = labels is None and k == 3
        if not dots:
            ax.scatter([x], [y], s=260, color=BLUE if labels is None else (ORANGE if x > 3 else GREEN), zorder=3)
            pts.append((x, y))
        else:
            ax.text(x, y, "...", ha="center", va="center", fontsize=16, color=MUTED)
        if labels:
            ax.text(x - 0.28 if x < 1 else x + 0.28, y, labels[k], ha="right" if x < 1 else "left", va="center",
                    fontsize=9, color=INK)
    pos.append(pts)
    ax.text(x, 6.15, title, ha="center", fontsize=10, color=INK, fontweight="bold")
for a_, b_ in zip(pos[:-1], pos[1:]):
    for (x1, y1) in a_:
        for (x2, y2) in b_:
            ax.plot([x1 + 0.17, x2 - 0.17], [y1, y2], color=LIGHT, lw=0.5, zorder=0)
finish(fig, ax, "4,803 weights replace the 864-cell table",
       "Q network for the battery: two hidden layers of 64 units (ReLU)",
       os.path.join(IMG, "ch05_fig_01.png"))

# ---------------------------------------------------------------- 5.2 / 5.4 the DQN and Double DQN targets
r = 673.76   # the 18:00 discharge of section 1.1
q_online, q_target = np.array([500.0, 630.0, 670.0]), np.array([520.0, 680.0, 640.0])   # teaching values
y_dqn = r + 0.99 * q_target.max()
a_star = int(q_online.argmax())
y_ddqn = r + 0.99 * q_target[a_star]
print(f"\n5.2 DQN target y = {r} + 0.99 x {q_target.max():.0f} = {y_dqn:.2f}; if Q(s,a;w) = 1320, "
      f"error {y_dqn - 1320:.2f}, squared {(y_dqn - 1320) ** 2:.1f}")
print(f"5.4 Double DQN: online argmax = {B.ACTIONS[a_star]}; y = {r} + 0.99 x {q_target[a_star]:.0f} = {y_ddqn:.2f}")

# ---------------------------------------------------------------- 5.4 overestimation: E[max of n noisy zeros]


def e_max_std_normal(n):
    f = lambda x: x * n * stats.norm.pdf(x) * stats.norm.cdf(x) ** (n - 1)
    return integrate.quad(f, -12, 12)[0]


rng = np.random.default_rng(0)
z = rng.normal(0, 10, size=(200000, 3))
print(f"\n5.4 three actions, true value 0, noise sd 10: exact E[max] = {10 * e_max_std_normal(3):.2f}; "
      f"simulated {z.max(1).mean():.2f}")
z2 = rng.normal(0, 10, size=(200000, 3))
dbl = z2[np.arange(len(z)), z.argmax(1)]
print(f"  double estimator (pick with set A, value with independent set B): {dbl.mean():.2f}")
ns = np.arange(1, 11)
bias = np.array([10 * e_max_std_normal(n) for n in ns])
print("  E[max] for n = 1..10 actions:", bias.round(2).tolist())
fig, ax = new_fig()
ax.plot(ns, bias, color=ORANGE, marker="o", label="max of n estimates (DQN target)")
dsim = []
for n in ns:
    a1 = rng.normal(0, 10, size=(50000, n)); a2 = rng.normal(0, 10, size=(50000, n))
    dsim.append(a2[np.arange(50000), a1.argmax(1)].mean())
ax.plot(ns, dsim, color=BLUE, marker="o", label="pick with one set, value with another (Double)")
ax.axhline(0, color=GREY, lw=1)
ax.set_xlabel("number of actions n"); ax.set_ylabel("bias of the target (EUR)")
ax.legend(loc="center right", fontsize=9.5)
ax.annotate("8.46 with 3 actions", (3, bias[2]), xytext=(4.3, 5.5), arrowprops=dict(arrowstyle="->", color=GREY))
finish(fig, ax, "The max of noisy estimates is biased upward",
       "Every action truly worth 0, each estimate off by noise with sd EUR 10", os.path.join(IMG, "ch05_fig_03.png"))

# ---------------------------------------------------------------- 5.5 the deadly triad: Baird's counterexample
# Sutton & Barto (2018), section 11.2: 7 states, 8 weights, reward 0 everywhere, gamma 0.99.
# Behavior: dashed (to one of states 1-6 at random) with prob 6/7, solid (to state 7) with prob 1/7.
# Target policy: always solid. Semi-gradient off-policy TD(0) with importance ratio rho = pi/b.
# Each of the three legs is then removed in turn: monte_carlo, tabular, on_policy.
X = np.zeros((7, 8))
for i in range(6):
    X[i, i], X[i, 7] = 2.0, 1.0
X[6, 6], X[6, 7] = 1.0, 2.0


def baird(kind, steps=1000, alpha=0.01, gamma=0.99, seed=0):
    rng_ = np.random.default_rng(seed)
    feats = X if kind != "tabular" else np.eye(7, 8)
    w = np.array([1, 1, 1, 1, 1, 1, 10, 1], float) if kind != "tabular" else np.array([1, 1, 1, 1, 1, 1, 10, 0.])
    s = int(rng_.integers(7))
    norms = [np.linalg.norm(w)]
    for _ in range(steps):
        solid = kind == "on_policy" or rng_.random() < 1 / 7     # on_policy: the data follows the target policy
        s2 = 6 if solid else int(rng_.integers(6))
        rho = 1.0 if kind == "on_policy" else (7.0 if solid else 0.0)
        if kind == "monte_carlo":       # no bootstrapping: the target is the true return, 0
            target = 0.0
        else:
            target = 0.0 + gamma * feats[s2] @ w
        w = w + alpha * rho * (target - feats[s] @ w) * feats[s]
        s = s2
        norms.append(np.linalg.norm(w))
    return np.array(norms), w


runs = {k: baird(k) for k in ("off_policy_td", "monte_carlo", "tabular", "on_policy")}
for k, (nm, w) in runs.items():
    print(f"\n5.5 Baird {k}: |w| start {nm[0]:.2f}, after 100 {nm[100]:.2f}, 500 {nm[500]:.2f}, "
          f"1000 steps {nm[-1]:.2f}; w = {w.round(1).tolist()}")
long_norms, long_w = baird("tabular", steps=100_000)       # the table does converge, slowly: watch it past the plot
print(f"\n5.5 Baird tabular, 100,000 steps: |w| peaks at {long_norms.max():.2f} (step {long_norms.argmax():,}), "
      f"then falls to {long_norms[10_000]:.2f} after 10,000 and {long_norms[-1]:.2f} after 100,000")
fig, ax = new_fig()
lab = {"off_policy_td": "all three: features + bootstrapping + off-policy",
       "monte_carlo": "no bootstrapping (Monte Carlo target)",
       "tabular": "no function approximation (one weight per state)",
       "on_policy": "no off-policy data (follow the target policy)"}
for k, c in zip(runs, (ORANGE, BLUE, GREEN, GREY)):
    ax.plot(runs[k][0], color=c, label=lab[k])
ax.set_yscale("log"); ax.set_xlabel("update step"); ax.set_ylabel("size of the weight vector |w|")
ax.legend(loc="upper left", fontsize=9)
finish(fig, ax, "Remove any one leg of the triad and the weights stay bounded",
       "Baird's counterexample: every true value is 0; alpha 0.01, gamma 0.99",
       os.path.join(IMG, "ch05_fig_04.png"))

# ---------------------------------------------------------------- 5.6 DQN on the battery
SEEDS = (0, 1, 2)
variants = {"DQN": dict(), "Double DQN": dict(double=True), "no target network": dict(target=False),
            "no replay": dict(replay=False)}
jobs = [("train_dqn", dict(seed=s, **kw)) for kw in variants.values() for s in SEEDS]
t = time.time()
res = AG.run_many(jobs)
print(f"\n5.6 DQN runs: {len(jobs)} runs in {time.time() - t:.0f} s (2 processes); each: 300 batches of 64 days "
      f"= 19,200 training days, {res[0]['grad_steps']:,} gradient steps, buffer 100,000, batch 256, target copied "
      f"every 250 steps, epsilon 1 -> 0.05 over the first half, rewards / 100, gamma 0.99")
summary = {}
for i, name in enumerate(variants):
    rr = res[3 * i:3 * i + 3]
    y24 = np.array([x["y2024"] for x in rr]); y25 = np.array([x["y2025"] for x in rr])
    summary[name] = dict(y2024=y24.tolist(), y2025=y25.tolist(), curves=[x["curve"] for x in rr],
                         start_check=[x["start_check"] for x in rr], seconds=[x["seconds"] for x in rr])
    print(f"  {name:18s} 2024 {', '.join(f'{v:,.0f}' for v in y24)}  mean {y24.mean():,.0f} ({y24.mean() / OPT24:.1%}), "
          f"min-max {y24.min() / OPT24:.1%}-{y24.max() / OPT24:.1%} | 2025 mean {y25.mean():,.0f} ({y25.mean() / OPT25:.1%}) "
          f"| {np.mean(summary[name]['seconds']):.0f} s per run")
    if name in ("DQN", "Double DQN"):
        sc = np.array(summary[name]["start_check"])
        print(f"    predicted max Q(s0) mean EUR {sc[:, 0].mean():.1f} vs discounted return earned {sc[:, 1].mean():.1f} "
              f"(per seed: {[tuple(np.round(x, 1)) for x in sc]})")
    if name in ("no target network",):
        worst = min(min(c[1] for c in cv) for cv in summary[name]["curves"])
        print(f"    worst greedy score during training {worst:,.0f}")

# SB3 DQN as an independent check (same features env, rewards / 100)
import gymnasium as gym  # noqa: E402


def sb3_dqn(seed, steps=60000):
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import DQN

    class Scale(gym.RewardWrapper):
        def reward(self, r):
            return r / 100.0
    t_ = time.time()
    env = Scale(B.BatteryEnv(B.load_prices(2024), obs="features"))
    m = DQN("MlpPolicy", env, learning_rate=1e-3, buffer_size=100000, learning_starts=1000, batch_size=256,
            target_update_interval=1000, exploration_fraction=0.5, train_freq=4, seed=seed,
            policy_kwargs=dict(net_arch=[64, 64]), verbose=0)
    m.learn(steps)
    act = lambda o_, h, soc: VB.U[m.predict(o_, deterministic=True)[0]]
    return VB.run_policy(AG.V24, act)[0], VB.run_policy(AG.V25, act)[0], time.time() - t_


import multiprocessing as mp  # noqa: E402
with mp.get_context("fork").Pool(2) as pool:
    sb = pool.map(sb3_dqn, SEEDS)
sb24 = np.array([x[0] for x in sb]); sb25 = np.array([x[1] for x in sb])
print(f"  SB3 2.9.2 DQN, 60,000 steps (2,500 days), train_freq 4, target every 1,000: 2024 "
      f"{', '.join(f'{v:,.0f}' for v in sb24)} mean {sb24.mean():,.0f} ({sb24.mean() / OPT24:.1%}); 2025 mean "
      f"{sb25.mean():,.0f} ({sb25.mean() / OPT25:.1%}); {np.mean([x[2] for x in sb]):.0f} s per run")
summary["SB3 DQN"] = dict(y2024=sb24.tolist(), y2025=sb25.tolist())

fig, ax = new_fig()
for name, c in (("DQN", BLUE), ("Double DQN", GREEN), ("no target network", ORANGE)):
    cv = summary[name]["curves"]
    xs_ = np.array([d for d, _ in cv[0]])
    ys_ = np.array([[v for _, v in c_] for c_ in cv]) / 1000
    ax.plot(xs_, np.median(ys_, 0), color=c, label=f"{name} (median of 3 seeds)")
    ax.fill_between(xs_, ys_.min(0), ys_.max(0), color=c, alpha=0.15, lw=0)
ax.axhline(OPT24 / 1000, color=INK, lw=1.2, ls="--"); ax.text(15000, OPT24 / 1000 * 1.015, f"exact optimum {OPT24 / 1000:.1f}", fontsize=9)
ax.axhline(YS[2024]["clock"] / 1000, color=GREY, lw=1.2, ls=":")
ax.text(15000, YS[2024]["clock"] / 1000 * 0.94, f"clock rule {YS[2024]['clock'] / 1000:.1f}", fontsize=9, color=GREY)
ax.set_ylim(-60, OPT24 / 1000 * 1.08)
ax.set_xlabel("training days seen"); ax.set_ylabel("greedy policy profit on 2024 (k EUR)")
ax.legend(loc="lower left", fontsize=9)
finish(fig, ax, "Without a frozen target, DQN falls apart",
       "Greedy profit on all 366 days of 2024 during training; band = min to max of 3 seeds",
       os.path.join(IMG, "ch05_fig_02.png"))

with open(os.path.join(OUT, "ch05_results.json"), "w") as f:
    json.dump({k: {kk: vv for kk, vv in v.items() if kk in ("y2024", "y2025")} for k, v in summary.items()}, f)
print(f"\ntotal runtime {time.time() - T0:.0f} s")
