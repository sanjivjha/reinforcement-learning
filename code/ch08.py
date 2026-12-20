"""Chapter 8. RL in practice.
Companion code for 'Reinforcement Learning: Trial, Error, Reward'. Recomputes every number in Chapter 8 and draws Figures 8.1 to 8.3.
Data: SMARD (Bundesnetzagentur), DE_LU day-ahead prices (run code/get_data.py first).
Runs in about 3 minutes on a 2-core laptop CPU. Reads code/out/ch05..ch07_results.json if present
(written by ch05.py to ch07.py) to place the three-seed deep agents on Figures 8.1 and 8.3."""
import os
import sys
import json
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN, INK, MUTED, PALETTE  # noqa: E402
import battery as B  # noqa: E402
import vecbattery as VB  # noqa: E402
import tabular as TB  # noqa: E402
import agents as AG  # noqa: E402

IMG = os.path.join(ROOT, "images")
OUT = os.path.join(ROOT, "code", "out")
apply()
T0 = time.time()
P24, P25 = B.load_prices(2024), B.load_prices(2025)
t = time.time()
OPT24, per_day24 = B.daily_optimum(P24)
t_opt = time.time() - t
OPT25, per_day25 = B.daily_optimum(P25)
CLK24 = B.evaluate(B.fixed_schedule((12, 13), (18, 19)), P24)[0]
CLK25 = B.evaluate(B.fixed_schedule((12, 13), (18, 19)), P25)[0]
print(f"exact optimum 2024 {OPT24:,.2f} EUR (366 daily dynamic programs in {t_opt:.2f} s), 2025 {OPT25:,.2f}; "
      f"clock rule {CLK24:,.2f} / {CLK25:,.2f}")

# ---------------------------------------------------------------- 8.1 reward design: three rewards, one battery


def plan_day(prices, train_reward):
    """Exact best plan for one day under a training reward train_reward(p, lvl, a, lvl2, h) (backward induction).
    Returns the actions. The real money is then computed with battery.step_reward."""
    T = len(prices)
    V = np.zeros((T + 1, B.N_SOC))
    best = np.zeros((T, B.N_SOC), int)
    for h in range(T - 1, -1, -1):
        for lvl in range(B.N_SOC):
            q = []
            for a in range(3):
                _, soc2 = B.step_reward(prices[h], lvl * B.STEP, B.U_OF_ACTION[a])
                l2 = int(round(soc2 / B.STEP))
                q.append(train_reward(prices[h], lvl, a, l2, h) + V[h + 1, l2])
            q = np.array(q)
            best[h, lvl] = 1 if q[1] >= q.max() - 1e-9 else int(np.argmax(q))
            V[h, lvl] = q[best[h, lvl]]
    lvl, acts = 0, []
    for h in range(T):
        acts.append(best[h, lvl])
        _, soc2 = B.step_reward(prices[h], lvl * B.STEP, B.U_OF_ACTION[best[h, lvl]])
        lvl = int(round(soc2 / B.STEP))
    return acts


def year_under(train_reward, prices=P24):
    money, trained, cycles = 0.0, 0.0, 0
    for d in range(len(prices) // 24):
        day = prices[24 * d:24 * (d + 1)]
        lvl = 0
        for h, a in enumerate(plan_day(day, train_reward)):
            r, soc2 = B.step_reward(day[h], lvl * B.STEP, B.U_OF_ACTION[a])
            l2 = int(round(soc2 / B.STEP))
            trained += train_reward(day[h], lvl, a, l2, h)
            money += r
            cycles += int(l2 < lvl)
            lvl = l2
    return money, trained, cycles / 2


def profit(p, lvl, a, l2, h):
    return B.step_reward(p, lvl * B.STEP, B.U_OF_ACTION[a])[0]


def sold_mwh(p, lvl, a, l2, h):               # a throughput target: MWh delivered to the grid
    return B.ETA * B.STEP * (lvl - l2) if l2 < lvl else 0.0


def reserve_bonus(p, lvl, a, l2, h):          # "keep energy in reserve": EUR 10 per MWh stored after each hour
    return profit(p, lvl, a, l2, h) + 10.0 * l2 * B.STEP


K = 20.0                                      # potential: EUR 20 per MWh stored; terminal potential 0


def potential_shaped(p, lvl, a, l2, h):
    phi_next = 0.0 if h == 23 else K * l2 * B.STEP
    return profit(p, lvl, a, l2, h) + phi_next - K * lvl * B.STEP


print("\n8.1 the same exact planner under four training rewards (2024, real money in EUR)")
for name, fn in (("profit (the true reward)", profit), ("MWh sold (throughput target)", sold_mwh),
                 ("profit + EUR 10 per stored MWh per hour", reserve_bonus),
                 ("profit + potential-based shaping, EUR 20/MWh", potential_shaped)):
    m, tr, cyc = year_under(fn)
    print(f"  {name:44s} real money {m:>12,.2f}  training reward {tr:>12,.2f}  (bonus part {tr - m:>12,.2f})  "
          f"full cycles {cyc:,.0f}")

# ---------------------------------------------------------------- 8.2 evaluating honestly: 10 seeds
SEEDS = list(range(10))
jobs = [(m, s) for m in ("mc", "q", "sarsa") for s in SEEDS]


def tab_job(j):
    m, s = j
    Q = TB.learn(m, seed=s)
    return TB.greedy_profit(Q, P24), TB.greedy_profit(Q, P25)


import multiprocessing as mp  # noqa: E402
t = time.time()
with mp.get_context("fork").Pool(2) as pool:
    tab = pool.map(tab_job, jobs)
print(f"\n8.2 tabular agents of Chapter 4, 10 seeds each (50,000 random-day episodes, eps 0.3, alpha 0.05 or 1/N): "
      f"{len(jobs)} runs in {time.time() - t:.0f} s")
res = {}
for i, m in enumerate(("mc", "q", "sarsa")):
    y24 = np.array([x[0] for x in tab[10 * i:10 * i + 10]]) / OPT24
    y25 = np.array([x[1] for x in tab[10 * i:10 * i + 10]]) / OPT25
    res[m] = (y24, y25)
    lo, hi = VB.bootstrap_ci(y24, VB.iqm)
    lo3, hi3 = VB.bootstrap_ci(y24[:3], np.mean)
    lo10, hi10 = VB.bootstrap_ci(y24, np.mean)
    print(f"  {m:5s} 2024 share of optimum per seed {np.round(y24 * 100, 1).tolist()}")
    print(f"        mean {y24.mean():.1%} [95% CI {lo10:.1%}, {hi10:.1%}], median {np.median(y24):.1%}, "
          f"IQM {VB.iqm(y24):.1%} [{lo:.1%}, {hi:.1%}], min {y24.min():.1%}, max {y24.max():.1%}; "
          f"seeds 0-2 only: mean {y24[:3].mean():.1%} [{lo3:.1%}, {hi3:.1%}]")
    print(f"        2025: mean {y25.mean():.1%}, IQM {VB.iqm(y25):.1%} {VB.bootstrap_ci(y25, VB.iqm)}")
diff = res["mc"][0][:, None] - res["q"][0][None, :]
print(f"  P(a random MC seed beats a random Q-learning seed) = {(diff > 0).mean():.2f}")
for tau in (0.3, 0.5, 0.6):
    print(f"  performance profile at {tau:.0%} of optimum: share of runs above: "
          + ", ".join(f"{m} {np.mean(res[m][0] > tau):.0%}" for m in res))

# the PPO of section 7.4 again, ten seeds at each batch size (seeds 0 to 2 are the runs of Chapter 7)
ppo_cfg = {"PPO, 128 days": dict(n_env=128, iters=80), "PPO, 64 days": dict(n_env=64, iters=120)}
t = time.time()
ppo_runs = AG.run_many([("train_ppo", dict(seed=s, **kw)) for kw in ppo_cfg.values() for s in SEEDS])
print(f"  PPO of section 7.4, 10 seeds at each batch size: {len(ppo_runs)} runs in {time.time() - t:.0f} s")
ppo = {}
for i, name in enumerate(ppo_cfg):
    y24 = np.array([x["y2024"] for x in ppo_runs[10 * i:10 * i + 10]]) / OPT24
    y25 = np.array([x["y2025"] for x in ppo_runs[10 * i:10 * i + 10]]) / OPT25
    ppo[name] = (y24, y25)
    lo, hi = VB.bootstrap_ci(y24, VB.iqm)
    lo10, hi10 = VB.bootstrap_ci(y24, np.mean)
    print(f"  {name} per iteration, 2024 share of optimum per seed {np.round(y24 * 100, 1).tolist()}")
    print(f"        mean {y24.mean():.1%} [95% CI {lo10:.1%}, {hi10:.1%}], IQM {VB.iqm(y24):.1%} [{lo:.1%}, {hi:.1%}], "
          f"min {y24.min():.1%}, max {y24.max():.1%}; runs at zero {int((y24 <= 0).sum())}, below 50% {int((y24 < 0.5).sum())}; "
          f"seeds 0-2 only: mean {y24[:3].mean():.1%}")
    print(f"        2025: mean {y25.mean():.1%}, IQM {VB.iqm(y25):.1%}, min {y25.min():.1%}, max {y25.max():.1%}")

deep = {}
for ch in ("ch05", "ch06", "ch07"):
    fp = os.path.join(OUT, f"{ch}_results.json")
    if os.path.exists(fp):
        deep.update(json.load(open(fp)))
pick = {"DQN": "DQN", "Double DQN": "Double DQN", "A2C, warm start": "actor-critic (GAE), warm start",
        "SAC": "SAC, continuous actions"}
fig, ax = new_fig(h=5.2)
rows = [("MC (tabular)", res["mc"][0]), ("Q-learning (tabular)", res["q"][0]), ("SARSA (tabular)", res["sarsa"][0]),
        ("PPO, 128 days per iteration", ppo["PPO, 128 days"][0]), ("PPO, 64 days per iteration", ppo["PPO, 64 days"][0])]
N10 = len(rows)
for lab, key in pick.items():
    if key in deep:
        rows.append((f"{lab} (3 seeds)", np.array(deep[key]["y2024"]) / OPT24))
for k, (lab, y) in enumerate(rows):
    m_ = VB.iqm(y) if len(y) >= 4 else float(np.mean(y))
    lo, hi = VB.bootstrap_ci(y, VB.iqm if len(y) >= 4 else np.mean)
    c = BLUE if k < N10 else ORANGE
    ax.plot([lo * 100, hi * 100], [k, k], color=c, lw=6, alpha=0.35, solid_capstyle="butt")
    ax.plot(m_ * 100, k, "o", color=c)
    ax.plot(y * 100, np.full(len(y), k) + 0.22, "|", color=GREY, ms=7)
    print(f"  fig 8.1 row {lab}: {'IQM' if len(y) >= 4 else 'mean'} {m_:.1%} [{lo:.1%}, {hi:.1%}]")
ax.axvline(CLK24 / OPT24 * 100, color=GREY, ls=":", lw=1); ax.text(CLK24 / OPT24 * 100 + 0.5, -0.75, "clock rule", fontsize=9, color=GREY)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r_[0] for r_ in rows], fontsize=9)
ax.invert_yaxis(); ax.set_xlabel("profit on 2024, % of the exact optimum"); ax.set_xlim(-5, 100)
ax.grid(axis="y", visible=False)
finish(fig, ax, "Ten seeds give an interval you can act on; three seeds rarely do",
       "Blue: 10 seeds (IQM); orange: 3 seeds (mean); bar: 95% interval",
       os.path.join(IMG, "ch08_fig_01.png"))

# ---------------------------------------------------------------- 8.3 offline RL on logged data
CLOCK_ACT = {12: 0, 13: 0, 18: 2, 19: 2}


def log_year(eps_b, seed):
    """One year of logs: the clock rule with a share eps_b of random actions, every 2024 day once."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(B.ND_TRAIN):
        lvl = 0
        for h in range(24):
            t_ = 24 * d + h
            a = CLOCK_ACT.get(h, 1)
            if rng.random() < eps_b:
                a = int(rng.integers(3))
            l2 = TB.L24[t_, lvl, a]
            rows.append((lvl, h, TB.BINS24[t_], a, TB.R24[t_, lvl, a], l2, TB.BINS24[t_ + 1] if h < 23 else 0, h == 23))
            lvl = l2
    return np.array(rows, float)


def offline_q(D, beta=0.0, sweeps=24):
    """Fitted Q iteration on the log, tabular. beta = 0: naive (unseen actions keep Q = 0).
    beta > 0: conservative: Q(s, a) = average target - beta / sqrt(N(s, a)) for logged pairs, and actions
    never logged in a state are ruled out (Q = -1e6). Rewards in EUR."""
    l, h, b, a = [D[:, i].astype(int) for i in range(4)]
    r, l2, b2, done = D[:, 4], D[:, 5].astype(int), D[:, 6].astype(int), D[:, 7] > 0
    s = (l * 24 + h) * TB.NB + b
    s2 = (l2 * 24 + np.minimum(h + 1, 23)) * TB.NB + b2
    C = np.zeros((288, 3)); np.add.at(C, (s, a), 1)
    seen = C > 0
    floor = 0.0 if beta == 0 else -1e6
    Q = np.where(seen, 0.0, floor)
    for _ in range(sweeps):                    # 24 sweeps settle a 24-step episode exactly
        y = r + np.where(done, 0.0, Q[s2].max(1))
        S = np.zeros((288, 3)); np.add.at(S, (s, a), y)
        Q = np.where(seen, S / np.maximum(C, 1) - beta / np.sqrt(np.maximum(C, 1)), floor)
    return Q.reshape(B.N_SOC, 24, TB.NB, 3), seen.mean()


def predicted(Q):
    return float(sum(Q[0, 0, TB.BINS24[24 * d]].max() for d in range(B.ND_TRAIN)))


BETA = 300.0
print(f"\n8.3 offline RL: logs = clock rule with random actions, one pass over the 366 days of 2024 (8,784 rows); "
      f"conservative beta = EUR {BETA:.0f}")
cover = (0.05, 0.1, 0.2, 0.5, 1.0)
off = {k: [] for k in ("behavior", "naive_pred", "cons_pred", "naive_24", "naive_25", "cons_24", "cons_25", "seen")}
for eb in cover:
    rows = {k: [] for k in off}
    for sd in range(3):
        D = log_year(eb, sd)
        Qn, seen = offline_q(D)
        Qc, _ = offline_q(D, beta=BETA)
        rows["behavior"].append(D[:, 4].sum()); rows["seen"].append(seen)
        rows["naive_pred"].append(predicted(Qn)); rows["cons_pred"].append(predicted(Qc))
        rows["naive_24"].append(TB.greedy_profit(Qn, P24)); rows["naive_25"].append(TB.greedy_profit(Qn, P25))
        rows["cons_24"].append(TB.greedy_profit(Qc, P24)); rows["cons_25"].append(TB.greedy_profit(Qc, P25))
    for k in off:
        off[k].append(float(np.mean(rows[k])))
    print(f"  random share {eb:.0%}: (state, action) pairs logged {np.mean(rows['seen']):.0%}; logged profit "
          f"{np.mean(rows['behavior']):,.0f}; naive predicts {np.mean(rows['naive_pred']):,.0f}, earns 2024 "
          f"{np.mean(rows['naive_24']):,.0f} (seeds {[round(x) for x in rows['naive_24']]}), 2025 {np.mean(rows['naive_25']):,.0f}; "
          f"conservative earns 2024 {np.mean(rows['cons_24']):,.0f} (seeds {[round(x) for x in rows['cons_24']]}), "
          f"2025 {np.mean(rows['cons_25']):,.0f}; conservative predicts {np.mean(rows['cons_pred']):,.0f}")
fig, ax = new_fig()
xx = np.arange(len(cover))
ax.plot(xx, np.array(off["naive_pred"]) / 1000, color=ORANGE, marker="o", ls="--", label="naive: value it predicts")
ax.plot(xx, np.array(off["naive_24"]) / 1000, color=ORANGE, marker="o", label="naive: profit it earns")
ax.plot(xx, np.array(off["cons_24"]) / 1000, color=BLUE, marker="o", label="conservative: profit it earns")
ax.axhline(CLK24 / 1000, color=GREY, ls=":", lw=1); ax.text(0, CLK24 / 1000 * 1.02, f"clock rule {CLK24 / 1000:.1f}", fontsize=9, color=GREY)
ax.axhline(OPT24 / 1000, color=INK, ls="--", lw=1); ax.text(0, OPT24 / 1000 * 1.02, f"optimum {OPT24 / 1000:.1f}", fontsize=9)
ax.set_xticks(xx); ax.set_xticklabels([f"{c:.0%}" for c in cover])
ax.set_xlabel("share of random actions in the logged clock rule"); ax.set_ylabel("2024, k EUR (mean of 3 logs)")
ax.legend(loc="upper left", fontsize=9)
finish(fig, ax, "The naive agent believes in profits it never makes",
       "Tabular Q from one year of logged decisions, then run greedily on 2024", os.path.join(IMG, "ch08_fig_02.png"))

# ---------------------------------------------------------------- 8.4 tools: versions on this machine
import gymnasium  # noqa: E402
import stable_baselines3  # noqa: E402
import torch  # noqa: E402
print(f"\n8.4 versions here: gymnasium {gymnasium.__version__}, stable-baselines3 {stable_baselines3.__version__}, "
      f"torch {torch.__version__}, numpy {np.__version__}")

# ---------------------------------------------------------------- 8.5 when an optimizer wins: planning with a forecast


def forecast(days_before):
    """Price forecast for the next day: the mean of the last 7 days, hour by hour (fewer at the start of the file)."""
    return days_before[-7:].mean(0)


def plan_with_forecast(prices, history, mode):
    """Battery run on real prices by a planner that sees only a forecast of the hours ahead (battery.dp_optimum).
    mode "once":         plan the whole day from the forecast before it starts, then follow the plan.
    mode "hourly":       MPC. Each hour the current price is known; the rest of the day is the forecast as it stood
                         in the morning. Solve the rest of the day from the current charge level, do the first action.
    mode "hourly_shift": MPC with a forecast update. As "hourly", but the forecast for the rest of the day is first
                         shifted by the error just observed (the current price minus its forecast)."""
    days = prices.reshape(-1, 24)
    past = list(history.reshape(-1, 24))
    total = 0.0
    st = dict(buy=[], sell=[], idle_days=0, unsold=0)
    for day in days:
        fc = forecast(np.array(past))
        lvl, trades = 0, 0
        plan = B.dp_optimum(fc)[1] if mode == "once" else None
        for h in range(24):
            if mode == "once":
                a = plan[h]
            else:
                rest = fc[h + 1:] + (day[h] - fc[h] if mode == "hourly_shift" else 0.0)
                a = B.dp_optimum(np.r_[day[h], rest], start_soc=lvl)[1][0]
            r, soc = B.step_reward(day[h], lvl * B.STEP, B.U_OF_ACTION[a])
            total += r
            l2 = int(round(soc / B.STEP))
            if l2 != lvl:
                st["buy" if l2 > lvl else "sell"].append(day[h])
                trades += 1
            lvl = l2
        st["idle_days"] += trades == 0
        st["unsold"] += lvl
        past.append(day)
    STATS[(mode, len(prices))] = st
    return total


# History before each test period: the last 7 days of December 2023 for 2024, the last 28 days of 2024 for 2025.
import pandas as pd  # noqa: E402
hist24 = pd.read_csv(os.path.join(ROOT, "data", "de_lu_2023_dec.csv")).price.to_numpy(dtype=float)
hist25 = P24[-24 * 28:]
plans, STATS = {}, {}
MODES = {"once": "plan once per day", "hourly": "MPC, forecast not updated", "hourly_shift": "MPC, forecast shifted each hour"}
t = time.time()
for mode in MODES:
    plans[mode] = (plan_with_forecast(P24, hist24, mode), plan_with_forecast(P25, hist25, mode))
t_plan = time.time() - t
print("\n8.5 planning with a forecast (prices not known in advance): mean of the last 7 days, hour by hour; "
      "exact planner battery.dp_optimum")
for mode, (a24, a25) in plans.items():
    st = STATS[(mode, len(P24))]
    print(f"  {MODES[mode]:32s} 2024 {a24:>9,.0f} ({a24 / OPT24:.1%})  2025 {a25:>9,.0f} ({a25 / OPT25:.1%}) | 2024: "
          f"{len(st['buy'])} charge hours at mean {np.mean(st['buy']):.2f}, {len(st['sell'])} discharge hours at mean "
          f"{np.mean(st['sell']):.2f} EUR/MWh; days with no trade {st['idle_days']}; 5 MWh blocks left unsold {st['unsold']}")
print(f"  all three variants, both periods: {t_plan:.0f} s")
D24 = P24.reshape(-1, 24)
FC = np.array([forecast(D24[:d]) for d in range(7, B.ND_TRAIN)])
err = FC - D24[7:]
level = err.mean(1, keepdims=True)                       # one number per day: the forecast's error in the day's mean
print(f"  forecast error, 2024 (from 8 Jan): mean absolute error {np.abs(err).mean():.2f} EUR/MWh; error in the day's "
      f"mean price {np.abs(level).mean():.2f}; error left after removing it (the shape) {np.abs(err - level).mean():.2f}; "
      f"mean daily spread (max - min) of the forecast {np.ptp(FC, axis=1).mean():.2f} against "
      f"{np.ptp(D24[7:], axis=1).mean():.2f} for real days")
print(f"  day-ahead prices known (the setting of Chapters 4 to 7): the planner is the optimum, {OPT24:,.0f} / {OPT25:,.0f}")
open24, open25 = plans["once"]
naive24, naive25 = plans["hourly"]
mpc24, mpc25 = plans["hourly_shift"]

fig, ax = new_fig(h=5.0)
bars = [("exact planner, prices known", OPT24, OPT25, INK)]
for lab, key in (("PPO (3 seeds, prices known)", "PPO, 128 days per iteration"), ("DQN (3 seeds, prices known)", "DQN")):
    if key in deep:
        bars.append((lab, np.mean(deep[key]["y2024"]), np.mean(deep[key]["y2025"]), BLUE))
bars.append(("MC tabular (10 seeds)", res["mc"][0].mean() * OPT24, res["mc"][1].mean() * OPT25, BLUE))
bars.append(("MPC, forecast shifted each hour", mpc24, mpc25, GREEN))
bars.append(("plan once from the forecast", open24, open25, GREEN))
bars.append(("clock rule", CLK24, CLK25, GREY))
bars.append(("MPC, forecast not updated", naive24, naive25, ORANGE))
w = 0.38
for k, (lab, a24, a25, c) in enumerate(bars):
    ax.barh(k - w / 2, a24 / 1000, w, color=c, alpha=0.9)
    ax.barh(k + w / 2, a25 / 1000, w, color=c, alpha=0.45)
    ax.text(a24 / 1000 + 3, k - w / 2, f"{a24 / OPT24:.0%}", va="center", fontsize=8.5)
    ax.text(a25 / 1000 + 3, k + w / 2, f"{a25 / OPT25:.0%}", va="center", fontsize=8.5, color=MUTED)
    print(f"  fig 8.3 {lab}: 2024 {a24:,.0f} ({a24 / OPT24:.1%}), 2025 {a25:,.0f} ({a25 / OPT25:.1%})")
ax.set_yticks(range(len(bars))); ax.set_yticklabels([b[0] for b in bars], fontsize=9); ax.invert_yaxis()
ax.set_xlabel("profit, k EUR (dark 2024, light 2025); labels: share of optimum")
ax.grid(axis="y", visible=False)
finish(fig, ax, "Even with only a forecast, a planner beats every agent",
       "Blue: agents that saw the prices; green, orange: planners with a forecast", os.path.join(IMG, "ch08_fig_03.png"))
with open(os.path.join(OUT, "ch08_results.json"), "w") as f:
    json.dump({"mc": [float(x) for x in res["mc"][0]], "q": [float(x) for x in res["q"][0]],
               "sarsa": [float(x) for x in res["sarsa"][0]], "ppo128": [float(x) for x in ppo["PPO, 128 days"][0]],
               "ppo64": [float(x) for x in ppo["PPO, 64 days"][0]], "plan_week": open24 / OPT24,
               "mpc_week": mpc24 / OPT24, "mpc_week_not_updated": naive24 / OPT24, "clock": CLK24 / OPT24}, f)
print(f"\ntotal runtime {time.time() - T0:.0f} s")
