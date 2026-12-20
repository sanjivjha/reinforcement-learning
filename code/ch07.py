"""Chapter 7. PPO and trust regions.
Companion code for 'Reinforcement Learning: Trial, Error, Reward'. Recomputes every number in Chapter 7 and draws Figures 7.1 to 7.3.
Data: SMARD (Bundesnetzagentur), DE_LU day-ahead prices (run code/get_data.py first).
Runs in about 4 minutes on a 2-core laptop CPU (15 short training runs in two processes)."""
import os
import sys
import json
import time
import inspect
import numpy as np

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
CLK24 = YS[2024]["clock"]

# ---------------------------------------------------------------- 7.1 a step that is too large
th = 1.0 * 5.5766 * np.array([-1 / 3, -1 / 3, 2 / 3])        # the REINFORCE step of section 6.2 with alpha 1.0
pi_big = np.exp(th) / np.exp(th).sum()
print(f"7.1 alpha 1.0 instead of 0.1: theta {th.round(4).tolist()}, pi {pi_big.round(4).tolist()}, "
      f"ratio for discharge {pi_big[2] / (1 / 3):.2f}")

# ---------------------------------------------------------------- 7.2 the ratio and the clip, by hand
EPS = 0.2
print("7.2 clipped surrogate, epsilon_clip 0.2")
for p_old, p_new, A in ((0.50, 0.65, 1.58), (0.50, 0.35, -1.58), (0.50, 0.55, 1.58), (0.50, 0.65, -1.58),
                        (0.50, 0.35, 1.58)):
    rho = p_new / p_old
    unc, clp = rho * A, np.clip(rho, 1 - EPS, 1 + EPS) * A
    obj = min(unc, clp)
    print(f"  pi_old {p_old:.2f} -> pi_new {p_new:.2f}: ratio {rho:.2f}, A {A:+.2f}: unclipped {unc:+.2f}, "
          f"clipped term {clp:+.2f}, objective min = {obj:+.2f}, gradient {'zero' if obj == clp and obj != unc else 'flows'}")

fig, axes = new_fig(1, 2, h=4.0, sharey=False)
rr = np.linspace(0.4, 1.6, 400)
for ax, A, c in ((axes[0], 1.0, BLUE), (axes[1], -1.0, ORANGE)):
    ax.plot(rr, rr * A, color=GREY, lw=1.2, ls="--", label="unclipped  rho A")
    ax.plot(rr, np.minimum(rr * A, np.clip(rr, 1 - EPS, 1 + EPS) * A), color=c, label="PPO objective")
    ax.axvline(1 - EPS, color=MUTED, lw=0.8, ls=":"); ax.axvline(1 + EPS, color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("ratio rho = pi_new / pi_old")
    ax.set_title(f"advantage {'> 0' if A > 0 else '< 0'}", fontsize=11, color=INK)
    ax.legend(loc="upper left", fontsize=8.5)
axes[0].set_ylabel("objective per sample (A = +1 or -1)")
finish(fig, axes[0], "The clip caps what one batch can teach",
       "The clipped surrogate min(rho A, clip(rho, 0.8, 1.2) A); flat parts carry zero gradient",
       os.path.join(IMG, "ch07_fig_01.png"))

# ---------------------------------------------------------------- 7.3 SB3 defaults, read from the installed code
import stable_baselines3 as sb3  # noqa: E402
from stable_baselines3 import PPO, SAC  # noqa: E402
keep = ("learning_rate", "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "clip_range", "ent_coef",
        "vf_coef", "max_grad_norm", "normalize_advantage")
d = {k: v.default for k, v in inspect.signature(PPO.__init__).parameters.items() if k in keep}
print(f"\n7.3 Stable-Baselines3 {sb3.__version__} PPO defaults: {d}")
print(f"  one rollout of 2,048 steps = {2048 / 24:.1f} battery days; {d['n_epochs']} epochs x {2048 // 64} minibatches "
      f"= {d['n_epochs'] * 2048 // 64} gradient steps per rollout")

# ---------------------------------------------------------------- 7.4 / 7.5 training runs
SEEDS = (0, 1, 2)
runs = {"PPO, 128 days per iteration": ("train_ppo", dict(n_env=128, iters=80, record_ratio=True)),
        "PPO, 64 days per iteration": ("train_ppo", dict(n_env=64, iters=120, record_ratio=True)),
        "PPO, continuous actions": ("train_ppo", dict(continuous=True, n_env=128, iters=80)),
        "SAC, continuous actions": ("train_sac", dict(batches=320, eval_every=32))}
jobs = [(fn, dict(seed=s, **kw)) for fn, kw in runs.values() for s in SEEDS]


def sb3_ppo(seed, steps=120000):
    import torch
    import gymnasium as gym
    from stable_baselines3.common.env_util import make_vec_env
    torch.set_num_threads(1)

    class Scale(gym.RewardWrapper):
        def reward(self, r):
            return r / 100.0
    t_ = time.time()
    env = make_vec_env(lambda: Scale(B.BatteryEnv(B.load_prices(2024), obs="features")), n_envs=8, seed=seed)
    m = PPO("MlpPolicy", env, n_steps=384, batch_size=256, n_epochs=10, ent_coef=0.01, learning_rate=1e-3,
            seed=seed, policy_kwargs=dict(net_arch=[64, 64]), verbose=0)
    m.learn(steps)
    act = lambda o_, h, soc: VB.U[m.predict(o_, deterministic=True)[0]]
    return dict(y2024=VB.run_policy(AG.V24, act)[0], y2025=VB.run_policy(AG.V25, act)[0], seconds=time.time() - t_)


def job(j):
    return sb3_ppo(j[1]) if j[0] == "sb3" else AG._job(j)


import multiprocessing as mp  # noqa: E402
t = time.time()
with mp.get_context("fork").Pool(2) as pool:
    res = pool.map(job, jobs + [("sb3", s) for s in SEEDS])
print(f"\n7.4 {len(res)} runs in {time.time() - t:.0f} s (2 processes). Own PPO: clip 0.2, 4 epochs of minibatches of 256, "
      f"Adam lr 1e-3, GAE lambda 0.95, advantages normalized per batch, entropy bonus 0.01, rewards / 100, gamma 0.99, "
      f"10,240 (128 x 80) or 7,680 (64 x 120) training days. SAC: 320 batches of 32 days = 10,240 days, one gradient "
      f"step per hour, buffer 100,000, batch 256, tau 0.005, automatic entropy weight")
summary = {}
names = list(runs) + ["SB3 PPO (8 envs, rewards / 100)"]
for i, name in enumerate(names):
    rr_ = res[3 * i:3 * i + 3]
    y24 = np.array([x["y2024"] for x in rr_]); y25 = np.array([x["y2025"] for x in rr_])
    summary[name] = dict(y2024=y24.tolist(), y2025=y25.tolist(), curves=[x.get("curve") for x in rr_],
                         seconds=[x["seconds"] for x in rr_], ratio=[x.get("ratio_log") for x in rr_],
                         alphas=[x.get("alphas") for x in rr_])
    print(f"  {name:32s} 2024 {', '.join(f'{v:,.0f}' for v in y24)} mean {y24.mean():,.0f} ({y24.mean() / OPT24:.1%}) "
          f"| 2025 {', '.join(f'{v:,.0f}' for v in y25)} mean {y25.mean():,.0f} ({y25.mean() / OPT25:.1%}) "
          f"| {np.mean(summary[name]['seconds']):.0f} s per run")
    if summary[name]["ratio"][0]:
        rl = np.array(summary[name]["ratio"])     # seeds x iterations x (clipped share, mean |rho - 1|)
        print(f"    share of samples outside [0.8, 1.2]: first 10 iterations {rl[:, :10, 0].mean():.1%}, "
              f"last 10 {rl[:, -10:, 0].mean():.1%}; mean |rho - 1| {rl[:, :10, 1].mean():.3f} -> {rl[:, -10:, 1].mean():.3f}")
    if summary[name]["alphas"][0]:
        print(f"    SAC entropy weight alpha at the end: {[round(a[-1], 4) for a in summary[name]['alphas']]}")
print(f"  SB3 settings: n_envs 8, n_steps 384 (3,072 steps per rollout), batch 256, 10 epochs, lr 1e-3, ent_coef 0.01, "
      f"120,000 steps = 5,000 days")

# continuous optimum by MILP: same as the discrete one
t = time.time()
milp = sum(B.milp_optimum_day(AG.P24[24 * k:24 * (k + 1)])[0] for k in range(B.ND_TRAIN))
print(f"\n7.5 continuous battery, exact optimum by MILP (HiGHS) over 366 days: {milp:,.2f} EUR in {time.time() - t:.1f} s; "
      f"discrete optimum {OPT24:,.2f}")

# Figure 7.2: PPO learning curves
fig, ax = new_fig()
for name, c in (("PPO, 128 days per iteration", BLUE), ("PPO, 64 days per iteration", ORANGE)):
    for k, cv in enumerate(summary[name]["curves"]):
        xs_ = [d_ for d_, _ in cv]; ys_ = [v / 1000 for _, v in cv]
        ax.plot(xs_, ys_, color=c, lw=1.8, alpha=0.9, label=name if k == 0 else None)
ax.axhline(OPT24 / 1000, color=INK, lw=1.2, ls="--"); ax.text(200, OPT24 / 1000 * 1.015, f"exact optimum {OPT24 / 1000:.1f}", fontsize=9)
ax.axhline(CLK24 / 1000, color=GREY, lw=1.0, ls=":"); ax.text(200, CLK24 / 1000 * 1.015, f"clock rule {CLK24 / 1000:.1f}", fontsize=9, color=GREY)
ax.set_ylim(-10, OPT24 / 1000 * 1.08)
ax.set_xlabel("training days seen"); ax.set_ylabel("greedy policy profit on 2024 (k EUR)")
ax.legend(loc="lower right", fontsize=9)
finish(fig, ax, "Bigger batches carried PPO past the plateau",
       "Own PPO on the battery, 3 seeds per setting (one line each)", os.path.join(IMG, "ch07_fig_02.png"))

# Figure 7.3: continuous control
fig, ax = new_fig()
for name, c in (("SAC, continuous actions", GREEN), ("PPO, continuous actions", BLUE)):
    cv = summary[name]["curves"]
    xs_ = np.array([d_ for d_, _ in cv[0]]); ys_ = np.array([[v for _, v in c_] for c_ in cv]) / 1000
    ax.plot(xs_, np.median(ys_, 0), color=c, label=f"{name} (median of 3)")
    ax.fill_between(xs_, ys_.min(0), ys_.max(0), color=c, alpha=0.15, lw=0)
disc = np.array(summary["PPO, 128 days per iteration"]["y2024"]).mean() / 1000
ax.axhline(disc, color=ORANGE, lw=1.2, ls="-."); ax.text(200, disc * 1.015, f"discrete PPO, final mean {disc:.1f}", fontsize=9, color=ORANGE)
ax.axhline(milp / 1000, color=INK, lw=1.2, ls="--"); ax.text(200, milp / 1000 * 1.015, f"continuous optimum (MILP) {milp / 1000:.1f}", fontsize=9)
ax.set_ylim(-10, OPT24 / 1000 * 1.08)
ax.set_xlabel("training days seen"); ax.set_ylabel("deterministic policy profit on 2024 (k EUR)")
ax.legend(loc="lower right", fontsize=9)
finish(fig, ax, "Continuous actions buy nothing here",
       "Battery with any power in [-5, 5] MW; band = min to max of 3 seeds", os.path.join(IMG, "ch07_fig_03.png"))

with open(os.path.join(OUT, "ch07_results.json"), "w") as f:
    json.dump({k: {kk: vv for kk, vv in v.items() if kk in ("y2024", "y2025")} for k, v in summary.items()}, f)
print(f"\ntotal runtime {time.time() - T0:.0f} s")
