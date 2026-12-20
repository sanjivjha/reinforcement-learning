"""Chapter 6. Policy gradients.
Companion code for 'Reinforcement Learning: Trial, Error, Reward'. Recomputes every number in Chapter 6 and draws Figures 6.1 to 6.4.
Data: SMARD (Bundesnetzagentur), DE_LU day-ahead prices (run code/get_data.py first).
Runs in about 2 minutes on a 2-core laptop CPU (15 short training runs in two processes)."""
import os
import sys
import json
import time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN, INK, MUTED  # noqa: E402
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
CLK24, CLK25 = YS[2024]["clock"], YS[2025]["clock"]


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


_d = B.load_prices(2024).reshape(-1, 24)
print(f"2024 prices: {(_d < 0).sum()} negative hours, {(_d[:, 10:17] < 0).sum()} of them between 10:00 and 16:59; "
      f"days with a price at or below zero between 11:00 and 15:59: {(_d[:, 11:16].min(1) <= 0).sum()}")

# ---------------------------------------------------------------- 6.1 / 6.2 / 6.3 one update by hand
theta = np.zeros(3)
pi0 = softmax(theta)
G = 5.5766                    # the pair of hours of section 1.1 (-116.10 + 673.76 = 557.66 EUR), in units of EUR 100
grad = -pi0.copy(); grad[2] += 1.0
print(f"6.1 theta {theta.tolist()} -> pi {pi0.round(4).tolist()}")
print(f"  add 1 to the discharge logit: pi {softmax(np.array([0.0, 0.0, 1.0])).round(3).tolist()}")
print(f"6.2 grad log pi(discharge) = {grad.round(4).tolist()}; G = {G}, alpha = 0.1")
after = {}
for b in (0.0, 4.0):
    th = theta + 0.1 * (G - b) * grad
    after[b] = softmax(th)
    print(f"  baseline {b:4.1f}: weight G - b = {G - b:.2f}; theta -> {th.round(4).tolist()}; pi -> {after[b].round(4).tolist()}")
th_neg = theta + 0.1 * (-3.0) * grad
print(f"  a return of -3 (EUR -300) instead: pi(discharge) -> {softmax(th_neg)[2]:.4f}")

fig, ax = new_fig(h=4.2)
labels = ["charge", "hold", "discharge"]
w = 0.26
for k, (name, pr, c) in enumerate((("before (theta = 0)", pi0, GREY), ("after, no baseline (weight 5.58)", after[0.0], BLUE),
                                   ("after, baseline 4 (weight 1.58)", after[4.0], GREEN))):
    bars = ax.bar(np.arange(3) + (k - 1) * w, pr, w, color=c, label=name)
    for bb, v in zip(bars, pr):
        ax.text(bb.get_x() + w / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8.5)
ax.set_xticks(range(3)); ax.set_xticklabels(labels); ax.set_ylabel("probability"); ax.set_ylim(0, 0.52)
ax.legend(loc="upper left", fontsize=9)
finish(fig, ax, "One step moves probability toward the action that paid",
       "Softmax policy, alpha 0.1, after a discharge that returned 5.58 (EUR 557.66 / 100)", os.path.join(IMG, "ch06_fig_01.png"))

# ---------------------------------------------------------------- 6.4 / 6.5 TD errors and GAE on the toy
rews = np.array([-175.0, -125.0, 195.0, 239.0])         # Plan A of section 1.2
V = np.array([40.0, 120.0, 230.0, 220.0, 0.0])          # teaching critic values, terminal 0
gam = 0.99
for lam in (0.0, 0.95, 1.0):
    adv, delta = AG.gae(rews[:, None], V[:, None], gamma=gam, lam=lam)
    print(f"6.5 lambda {lam}: GAE {adv[:, 0].round(2).tolist()}")
print(f"6.4 TD errors {delta[:, 0].round(2).tolist()}; first: -175 + 0.99 x 120 - 40 = {-175 + 0.99 * 120 - 40:.2f}")
mc = np.array([B.discounted_return(rews[t:], gam) for t in range(4)]) - V[:-1]
print(f"  Monte Carlo G_t - V(s_t) {mc.round(2).tolist()}")
d0 = delta[:, 0]
print(f"  GAE(0.95) at t=0 by hand: {d0[0]:.2f} + 0.9405 x {d0[1]:.2f} + 0.9405^2 x {d0[2]:.2f} + 0.9405^3 x {d0[3]:.2f}"
      f" = {d0[0] + 0.9405 * d0[1] + 0.9405 ** 2 * d0[2] + 0.9405 ** 3 * d0[3]:.2f}")

fig, ax = new_fig(h=4.0)
ls = np.arange(0, 24)
for lam, c in ((0.0, ORANGE), (0.95, BLUE), (1.0, GREEN)):
    ax.plot(ls, (gam * lam) ** ls, color=c, marker="o", ms=3.5, label=f"lambda = {lam:g}")
ax.set_xlabel("l, steps ahead of t"); ax.set_ylabel("weight (gamma x lambda)^l")
ax.legend(loc="center right")
finish(fig, ax, "Lambda sets how far ahead the advantage looks",
       "GAE weights, gamma 0.99: lambda 0 = TD error, lambda 1 = Monte Carlo",
       os.path.join(IMG, "ch06_fig_03.png"))

# ---------------------------------------------------------------- 6.3 variance with and without a baseline
torch.manual_seed(0)
rng = np.random.default_rng(0)
pi_net = AG.mlp(3)
N = 2000
O, A, M, R = AG.rollout_discrete(pi_net, N, rng)
Gt = AG.returns_to_go(R)                                     # EUR, gamma 0.99
O2, A2, M2, R2 = AG.rollout_discrete(pi_net, N, rng)         # independent batch for the baseline
b_t = AG.returns_to_go(R2).mean(1, keepdims=True)            # mean return-to-go at each hour
with torch.no_grad():
    P = torch.softmax(pi_net(torch.from_numpy(O.reshape(-1, 6))) + torch.from_numpy(M.reshape(-1, 3)), 1).numpy()
P = P.reshape(24, N, 3)
score = (A == 2).astype(float) - P[:, :, 2]                  # d log pi(a_t|s_t) / d (output bias of discharge)
g_none = (Gt * score).sum(0)
g_base = ((Gt - b_t) * score).sum(0)
print(f"\n6.3 one-day gradient estimates at the random starting policy, {N} days (component: discharge output bias)")
print(f"  mean return of a day under this policy {R.sum(0).mean():.1f} EUR; baseline b_t at 00:00 {b_t[0, 0]:.1f}")
print(f"  no baseline: mean {g_none.mean():.1f}, sd {g_none.std():.1f}; hour-mean baseline: mean {g_base.mean():.1f}, "
      f"sd {g_base.std():.1f}; variance ratio {g_none.var() / g_base.var():.1f}x")
se = lambda x: x.std() / np.sqrt(len(x))
print(f"  standard errors of the means: {se(g_none):.1f} and {se(g_base):.1f}")
fig, ax = new_fig()
bins = np.linspace(np.percentile(g_none, 0.5), np.percentile(g_none, 99.5), 60)
ax.hist(g_none, bins=bins, color=ORANGE, alpha=0.55, label=f"no baseline (sd {g_none.std():.0f})")
ax.hist(g_base, bins=bins, color=BLUE, alpha=0.55, label=f"hour-mean baseline (sd {g_base.std():.0f})")
ax.axvline(g_none.mean(), color=ORANGE, lw=1.2); ax.axvline(g_base.mean(), color=BLUE, lw=1.2, ls="--")
ax.set_xlabel("one-day gradient estimate (EUR x score)"); ax.set_ylabel("days")
ax.legend(loc="upper left", fontsize=9)
finish(fig, ax, f"Same average, {g_none.var() / g_base.var():.1f} times less variance",
       f"One parameter's REINFORCE gradient from {N:,} single 2024 days",
       os.path.join(IMG, "ch06_fig_02.png"))

# ---------------------------------------------------------------- 6.6 on the battery
SEEDS = (0, 1, 2)
runs = {"REINFORCE + baseline, from scratch": ("train_reinforce", dict(baseline="hour_mean")),
        "actor-critic (GAE), from scratch": ("train_a2c", dict()),
        "REINFORCE, warm start": ("train_reinforce", dict(baseline="none", warm=True)),
        "REINFORCE + baseline, warm start": ("train_reinforce", dict(baseline="hour_mean", warm=True)),
        "actor-critic (GAE), warm start": ("train_a2c", dict(warm=True, critic_warmup=100))}
jobs = [(fn, dict(seed=s, **kw)) for fn, kw in runs.values() for s in SEEDS]
t = time.time()
res = AG.run_many(jobs)
print(f"\n6.6 {len(jobs)} runs in {time.time() - t:.0f} s (2 processes). Each: 400 updates x 64 sampled days "
      f"= 25,600 training days, Adam lr 1e-3, entropy bonus 0.01, rewards / 100, gamma 0.99; GAE lambda 0.95; "
      f"warm start = 300 supervised steps imitating the clock rule (soft labels 0.8), critic fitted for 100 batches "
      f"before the actor-critic starts")
summary = {}
for i, name in enumerate(runs):
    rr = res[3 * i:3 * i + 3]
    y24 = np.array([x["y2024"] for x in rr]); y25 = np.array([x["y2025"] for x in rr])
    summary[name] = dict(y2024=y24.tolist(), y2025=y25.tolist(), curves=[x["curve"] for x in rr],
                         hold=[x["hold_share"] for x in rr], start=[x["curve"][0][1] for x in rr])
    if "from scratch" in name:
        c0 = dict((int(d_), v_) for d_, v_ in rr[0]["curve"])
        print(f"    {name}, seed 0, greedy profit at 1,600 / 4,800 / 6,400 / 12,800 training days: "
              f"{', '.join(f'{c0.get(k_, float('nan')):,.0f}' for k_ in (1600, 4800, 6400, 12800))}")
    print(f"  {name:36s} start {summary[name]['start'][0]:>9,.0f} | 2024 {', '.join(f'{v:,.0f}' for v in y24)} "
          f"mean {y24.mean():,.0f} ({y24.mean() / OPT24:.1%}) | 2025 {', '.join(f'{v:,.0f}' for v in y25)} "
          f"mean {y25.mean():,.0f} ({y25.mean() / OPT25:.1%})")
    if "scratch" in name:
        h = np.array(summary[name]["hold"])
        print(f"    share of hold actions in the sampled batch, updates 1/20/40/60/100 (seed mean): "
              f"{[round(float(h[:, k].mean()), 3) for k in (0, 19, 39, 59, 99)]}")
print(f"  clock rule 2024 {CLK24:,.0f} ({CLK24 / OPT24:.1%}), 2025 {CLK25:,.0f} ({CLK25 / OPT25:.1%})")

fig, ax = new_fig()
for name, c in (("REINFORCE, warm start", ORANGE), ("REINFORCE + baseline, warm start", BLUE),
                ("actor-critic (GAE), warm start", GREEN), ("REINFORCE + baseline, from scratch", GREY)):
    cv = summary[name]["curves"]
    xs_ = np.array([d for d, _ in cv[0]])
    ys_ = np.array([[v for _, v in c_] for c_ in cv]) / 1000
    ax.plot(xs_, np.median(ys_, 0), color=c, label=name, lw=2.0 if c != GREY else 1.6)
    ax.fill_between(xs_, ys_.min(0), ys_.max(0), color=c, alpha=0.12, lw=0)
ax.axhline(OPT24 / 1000, color=INK, lw=1.2, ls="--"); ax.text(500, OPT24 / 1000 * 1.015, f"exact optimum {OPT24 / 1000:.1f}", fontsize=9)
ax.axhline(CLK24 / 1000, color=GREY, lw=1.0, ls=":")
ax.set_ylim(-10, OPT24 / 1000 * 1.08)
ax.set_xlabel("training days seen"); ax.set_ylabel("greedy policy profit on 2024 (k EUR)")
ax.legend(loc="upper right", fontsize=8.5)
finish(fig, ax, "From scratch or from the clock rule, every run stalls near 66%",
       "Greedy profit on 2024 during training, median of 3 seeds; dotted line = clock rule",
       os.path.join(IMG, "ch06_fig_04.png"))

with open(os.path.join(OUT, "ch06_results.json"), "w") as f:
    json.dump({k: {kk: vv for kk, vv in v.items() if kk in ("y2024", "y2025")} for k, v in summary.items()}, f)
print(f"\ntotal runtime {time.time() - T0:.0f} s")
