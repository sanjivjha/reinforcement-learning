"""Chapter 3. Values and the Bellman equation.
Companion code for 'Reinforcement Learning: Trial, Error, Reward'. Recomputes every number in Chapter 3 and draws Figures 3.1 to 3.4.
Data: SMARD (Bundesnetzagentur), DE_LU day-ahead prices (run code/get_data.py first).
Runs in about 5 seconds on a laptop CPU."""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN, INK, PALETTE  # noqa: E402
import battery as B  # noqa: E402

IMG = os.path.join(ROOT, "images")
apply()
np.set_printoptions(suppress=True, linewidth=140)
p = B.load_prices(2024)
opt, per_day = B.daily_optimum(p)
GAMMA = 0.99
LABELS = ["(0,L)", "(0,H)", "(5,L)", "(5,H)", "(10,L)", "(10,H)"]
FEAS = np.array([[1, 1, 0], [1, 1, 0], [1, 1, 1], [1, 1, 1], [0, 1, 1], [0, 1, 1]], bool)

# ---------------------------------------------------------------- 3.1 the regime MDP
mdp = B.regime_mdp(p)
P, R, M = mdp["P"], mdp["R"], mdp["M"]
thr = mdp["threshold"]
print(f"3.1 threshold (2024 median) {thr:.2f}; mean price low {mdp['means'][0]:.2f}, high {mdp['means'][1]:.2f}")
print(f"  regime transitions: P(L->L) {M[0,0]:.4f}, P(L->H) {M[0,1]:.4f}, P(H->L) {M[1,0]:.4f}, P(H->H) {M[1,1]:.4f}")
g = (p >= thr).astype(int)
runs = np.diff(np.flatnonzero(np.diff(np.r_[-1, g, -1]) != 0))
print(f"  mean length of a run in one regime {runs.mean():.2f} hours (model: 1/0.105 = {1/M[0,1]:.2f})")
print(f"  regime switches per day, 2024 mean {np.abs(np.diff(g)).sum()/B.ND_TRAIN:.2f}")
print("  R[s, a] (charge, hold, discharge):")
for lab, row in zip(LABELS, R):
    print(f"    {lab:7s} {row.round(2).tolist()}")
print(f"  P[(5,L), charge, :] = {P[2, 0].round(4).tolist()}")


# ---------------------------------------------------------------- 3.2 evaluating a fixed policy
def policy_eval(pi):
    """Solve V = R_pi + gamma P_pi V exactly (6 linear equations)."""
    Rp = R[np.arange(6), pi]
    Pp = P[np.arange(6), pi]
    return np.linalg.solve(np.eye(6) - GAMMA * Pp, Rp)


hold = np.ones(6, int)
print("3.2 always hold: V =", policy_eval(hold).round(2).tolist())
half = np.array([0, 1, 1, 2, 1, 2])   # charge only when empty and low; discharge whenever high and not empty
Vh = policy_eval(half)
print("  'half battery' policy", [B.ACTIONS[a] for a in half], "V =", Vh.round(2).tolist())
s = 3   # (5,H) discharges to (0, .)
rhs = R[s, 2] + GAMMA * (M[1, 0] * Vh[0] + M[1, 1] * Vh[1])
print(f"  inner average (5,H): {M[1,0] * Vh[0] + M[1,1] * Vh[1]:.2f}")
print(f"  check (5,H): {R[s,2]:.2f} + 0.99 x ({M[1,0]:.3f} x {Vh[0]:.2f} + {M[1,1]:.3f} x {Vh[1]:.2f}) = {rhs:.2f}")
s = 0   # (0,L) charges to (5, .)
rhs0 = R[0, 0] + GAMMA * (M[0, 0] * Vh[2] + M[0, 1] * Vh[3])
print(f"  check (0,L): {R[0,0]:.2f} + 0.99 x ({M[0,0]:.4f} x {Vh[2]:.2f} + {M[0,1]:.4f} x {Vh[3]:.2f}) = {rhs0:.2f}")

# ---------------------------------------------------------------- 3.3 value iteration
V, Q, hist = B.value_iteration(P, R, GAMMA)
H = np.array(hist)
print(f"3.3 value iteration, gamma {GAMMA}: sweeps to converge (max change < 1e-9) {len(hist)-1}")
for i in range(4):
    print(f"  sweep {i}: {H[i].round(2).tolist()}")
V1 = H[1]
cont = M[0, 0] * V1[4] + M[0, 1] * V1[5]
print(f"  sweep 2, state (5,L): charge {R[2,0]:.2f} + 0.99 x ({M[0,0]:.4f} x {V1[4]:.2f} + {M[0,1]:.4f} x {V1[5]:.2f}) "
      f"= {R[2,0] + GAMMA*cont:.2f}")
contH = M[0, 0] * V1[2] + M[0, 1] * V1[3]
print(f"    hold 0 + 0.99 x ({M[0,0]:.4f} x {V1[2]:.2f} + {M[0,1]:.4f} x {V1[3]:.2f}) = {GAMMA*contH:.2f}; "
      f"discharge {R[2,2]:.2f} + 0.99 x 0 = {R[2,2]:.2f}  -> max {H[2][2]:.2f}")
print("  V* =", V.round(2).tolist())
err = np.abs(H - V).max(1)
print(f"  max error after 100, 500, 1000 sweeps: {err[100]:.2f}, {err[500]:.4f}, {err[1000]:.6f}")
print(f"  bound: 0.99^k shrink; 0.99^100 = {0.99**100:.3f}")
pols = [tuple(np.where(FEAS, R + GAMMA * P @ h, -np.inf).argmax(1)) for h in hist]
last_change = max(i for i in range(1, len(pols)) if pols[i] != pols[i - 1])
first_charge = min(i for i in range(1, len(pols)) if pols[i][0] == 0)
print(f"  greedy action in (0,L) first becomes charge with the values after sweep {first_charge}; "
      f"in (5,L) after sweep {min(i for i in range(1, len(pols)) if pols[i][2] == 0)}")
print(f"  greedy policy from the sweep-k values stops changing after sweep {last_change}")

# ---------------------------------------------------------------- 3.4 the policy from Q
Qm = np.where(FEAS, Q, -np.inf)
print("3.4 Q* (charge, hold, discharge; infeasible = nan):")
for lab, row in zip(LABELS, np.where(FEAS, Q, np.nan)):
    print(f"    {lab:7s} {row.round(2).tolist()}")
pistar = Qm.argmax(1)
print("  greedy policy:", [B.ACTIONS[a] for a in pistar])
print(f"  gap Q*(0,L) charge - hold = {Q[0,0]-Q[0,1]:.2f}; Q*(5,L) charge - hold = {Q[2,0]-Q[2,1]:.2f}")
for gg in (0.9, 0.95):
    Vg, Qg, hg = B.value_iteration(P, R, gg)
    print(f"  gamma {gg}: policy {[B.ACTIONS[a] for a in np.where(FEAS, Qg, -np.inf).argmax(1)]}; "
          f"Q(0,L) charge {Qg[0,0]:.2f} vs hold {Qg[0,1]:.2f}; V = {Vg.round(2).tolist()}")

# ---------------------------------------------------------------- 3.5 policy iteration
pi = hold.copy()
it = 0
print("3.5 policy iteration from 'always hold':")
while True:
    Vp = policy_eval(pi)
    new = np.where(FEAS, R + GAMMA * P @ Vp, -np.inf).argmax(1)
    # keep the current action on ties
    keep = np.isclose((R + GAMMA * P @ Vp)[np.arange(6), pi], (R + GAMMA * P @ Vp)[np.arange(6), new])
    new = np.where(keep, pi, new)
    it += 1
    print(f"  iteration {it}: evaluate -> V = {Vp.round(2).tolist()}; improve -> {[B.ACTIONS[a] for a in new]}")
    if np.array_equal(new, pi):
        break
    pi = new
print(f"  converged in {it} iterations (the last one only confirms); same as value iteration: "
      f"{np.array_equal(pi, pistar)}; V equal to V*: {np.allclose(policy_eval(pi), V)}")

# ---------------------------------------------------------------- 3.6 finite horizon: the real day
DAY = pd.Timestamp("2024-08-20")
d = int((DAY - pd.Timestamp("2024-01-01")).days)
day = p[24 * d:24 * (d + 1)]
v, acts, Vt = B.dp_optimum(day)
print(f"3.6 {DAY.date()}: V_0(empty) = {v:.2f}; V table shape {Vt.shape}")
for h in (0, 6, 12, 14, 18, 19, 20, 23, 24):
    print(f"  hour {h:2d}: V(0) {Vt[h,0]:7.2f}  V(5) {Vt[h,1]:7.2f}  V(10) {Vt[h,2]:7.2f}"
          + (f"   price {day[h]:.2f}" if h < 24 else ""))
h = 19
qs = [B.step_reward(day[h], 5.0, u)[0] + Vt[h + 1, int(round(B.step_reward(day[h], 5.0, u)[1] / 5))]
      for u in B.U_OF_ACTION]
print(f"  hour 19, 5 MWh stored: Q = charge {qs[0]:.2f}, hold {qs[1]:.2f}, discharge {qs[2]:.2f}")
h = 6
qs6 = [B.step_reward(day[h], 10.0, u)[0] + Vt[h + 1, int(round(B.step_reward(day[h], 10.0, u)[1] / 5))]
       for u in B.U_OF_ACTION]
print(f"  hour 6, 10 MWh stored: Q = charge (acts as hold) {qs6[0]:.2f}, hold {qs6[1]:.2f}, discharge {qs6[2]:.2f}")
print(f"  value of a full battery at 00:00 over an empty one: {Vt[0,2]-Vt[0,0]:.2f}")

# ---------------------------------------------------------------- 3.7 the model is wrong
pol = lambda h, pr, soc, day_: -1.0 if pr < thr else 1.0   # the greedy policy of 3.4, applied to real hours
tot, days_reg = B.evaluate(pol, p)
clock_tot, clock_days = B.evaluate(B.fixed_schedule((12, 13), (18, 19)), p)
buys, sells, nb, ns = 0.0, 0.0, 0, 0
for k in range(B.ND_TRAIN):
    soc = 0.0
    for hh in range(24):
        pr = p[24 * k + hh]
        u = pol(hh, pr, soc, None)
        _, s2 = B.step_reward(pr, soc, u)
        if s2 > soc:
            buys += pr; nb += 1
        elif s2 < soc:
            sells += pr; ns += 1
        soc = s2
print(f"3.7 regime policy on real 2024 hours: {tot:,.2f} EUR; days with a loss {(days_reg < 0).sum()}")
_m = pd.Series(days_reg, index=pd.date_range("2024-01-01", periods=B.ND_TRAIN)).resample("MS").sum()
print("  regime policy profit by month:", [f"{x:,.0f}" for x in _m.tolist()])
print(f"  Jan-Apr {_m.iloc[0:4].sum():,.0f}; May-Nov {_m.iloc[4:11].sum():,.0f}; Dec {_m.iloc[11]:,.0f}")
print(f"  charge hours {nb}, discharge hours {ns} ({ns/B.ND_TRAIN:.1f} per day); mean buy price {buys/nb:.2f}, "
      f"mean sell price {sells/ns:.2f}")
print(f"  break-even sell price for a buy at {buys/nb:.2f}: {(5*buys/nb + 50)/4.4:.2f}")
print(f"  model's assumed cycle: buy at {mdp['means'][0]:.2f}, sell at {mdp['means'][1]:.2f}: "
      f"{R[0,0]:.2f} + {R[3,2]:.2f} = {R[0,0] + R[3,2]:.2f} EUR per 5 MWh cycle")
# energy left at midnight: bought, never sold (the MDP has no midnight)
strand_mwh, strand_cost, trade = 0.0, 0.0, 0.0
for k in range(B.ND_TRAIN):
    soc, lots = 0.0, []
    for hh in range(24):
        pr = p[24 * k + hh]
        r, s2 = B.step_reward(pr, soc, pol(hh, pr, soc, None))
        if s2 > soc:
            lots.append(r)
        elif s2 < soc:
            trade += r + lots.pop(0)
        soc = s2
    strand_mwh += soc
    strand_cost += sum(lots)
print(f"  energy left in the battery at midnight over the year: {strand_mwh:,.0f} MWh, bought for {strand_cost:,.2f} EUR")
print(f"  completed cycles (buy then sell, first in first out) net {trade:,.2f} EUR; check sum {trade+strand_cost:,.2f}")
print(f"  completed cycles per discharge hour (5 MWh sold): {trade / ns:.2f} EUR, against the model's {(-5 * mdp['means'][0] - 25) + (4.4 * mdp['means'][1] - 25):.2f}")
soc, yr = 0.0, 0.0
for pr in p:
    r, soc = B.step_reward(pr, soc, pol(0, pr, soc, None))
    yr += r
yr_opt, _, _ = B.dp_optimum(p)
print(f"  same policy as one 8,784-hour episode (energy carries over midnight): {yr:,.2f} EUR "
      f"(carry-over optimum {yr_opt:,.2f})")
print(f"  real per-cycle result: {tot/(ns):.2f} EUR per discharge hour")
print(f"  optimum {opt:,.2f}; clock {clock_tot:,.2f}; regime policy per day {tot/B.ND_TRAIN:.2f}, per week {tot/B.ND_TRAIN*7:,.2f}")
# the same Bellman machinery with the real day's prices = dp_optimum, so the method is exact; the model was not.

# ---------------------------------------------------------------- figures
# Figure 3.1 the 6-state MDP
fig, ax = plt.subplots(figsize=(6.9, 4.4))
ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
xs = {0: 1.6, 1: 5.0, 2: 8.4}
ys = {0: 1.4, 1: 4.2}
for lvl in range(3):
    for k in range(2):
        sidx = 2 * lvl + k
        x, y = xs[lvl], ys[k]
        col = BLUE if pistar[sidx] == 0 else (ORANGE if pistar[sidx] == 2 else GREY)
        ax.add_patch(FancyBboxPatch((x - 0.8, y - 0.42), 1.6, 0.84, boxstyle="round,pad=0.05", fc="white",
                                    ec=col, lw=2.2))
        ax.text(x, y + 0.12, f"{5*lvl} MWh, {'low' if k == 0 else 'high'}", ha="center", va="center", fontsize=10,
                color=INK)
        ax.text(x, y - 0.2, f"V* = {V[sidx]:.0f}", ha="center", va="center", fontsize=9.5, color=GREY)
kw = dict(arrowstyle="-|>", mutation_scale=13, lw=1.6)
for k in range(2):
    y = ys[k]
    for lvl in range(2):
        ax.add_patch(FancyArrowPatch((xs[lvl] + 0.85, y + 0.18), (xs[lvl + 1] - 0.85, y + 0.18), color=BLUE, **kw))
        ax.add_patch(FancyArrowPatch((xs[lvl + 1] - 0.85, y - 0.18), (xs[lvl] + 0.85, y - 0.18), color=ORANGE, **kw))
    ax.text(3.3, y + 0.32, f"{R[2*0+k,0]:.0f}", ha="center", fontsize=9, color=BLUE)
    ax.text(3.3, y - 0.52, f"+{R[2+k,2]:.0f}", ha="center", fontsize=9, color=ORANGE)
    ax.text(6.7, y + 0.32, f"{R[2+k,0]:.0f}", ha="center", fontsize=9, color=BLUE)
    ax.text(6.7, y - 0.52, f"+{R[4+k,2]:.0f}", ha="center", fontsize=9, color=ORANGE)
for lvl in range(3):
    ax.add_patch(FancyArrowPatch((xs[lvl], ys[0] + 0.5), (xs[lvl], ys[1] - 0.5), arrowstyle="<|-|>",
                                 mutation_scale=11, lw=1.2, color=GREY, linestyle="--"))
ax.text(xs[0] + 0.1, 2.8, f"regime switches\nwith P = {M[0,1]:.3f}", fontsize=9, color=GREY, va="center")
ax.text(5.0, 0.25, "blue: charge (reward)   orange: discharge (reward)   box edge: action in the optimal policy",
        ha="center", fontsize=9, color=GREY)
finish(fig, ax, "Six states are enough to write the battery as an MDP",
       "Charge level × price regime; rewards in EUR use each regime's mean 2024 price",
       os.path.join(IMG, "ch03_fig_01.png"))

# Figure 3.2 value over sweeps
fig, ax = new_fig()
k = np.arange(len(H))
for i, (lab, col) in enumerate(zip(LABELS, [BLUE, BLUE, ORANGE, ORANGE, GREEN, GREEN])):
    ax.plot(k[1:], H[1:, i], color=col, ls="-" if i % 2 else "--", lw=2, label=lab.strip("()").replace(",", " MWh, ").replace("L", "low").replace("H", "high"))
ax.set_xscale("log")
ax.axvline(last_change, color=GREY, lw=1, ls=":")
ax.text(last_change * 1.1, 255, f"policy final\nafter sweep {last_change}", fontsize=9, color=GREY)
ax.set_xlabel("Sweep (log scale)"); ax.set_ylabel("V(s) (EUR, discounted)")
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.36), ncol=2, fontsize=8.5)
finish(fig, ax, "The policy settles long before the values do",
       f"Value iteration on the regime MDP, γ = 0.99; dashed = low regime, solid = high",
       os.path.join(IMG, "ch03_fig_02.png"))

# Figure 3.3 V table for the real day
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.9, 4.8), sharex=True, gridspec_kw={"height_ratios": [1, 1.3]})
a1.plot(range(24), day, color=GREY, marker="o", ms=3)
a1.set_ylabel("Price")
im = a2.imshow(Vt[:24].T, aspect="auto", origin="lower", cmap="Blues", extent=(-0.5, 23.5, -0.5, 2.5))
for hh in range(0, 24, 3):
    for lv in range(3):
        a2.text(hh, lv, f"{Vt[hh, lv]:.0f}", ha="center", va="center", fontsize=8,
                color="white" if Vt[hh, lv] > 180 else INK)
a2.set_yticks([0, 1, 2]); a2.set_yticklabels(["0 MWh", "5 MWh", "10 MWh"]); a2.grid(False)
a2.set_xlabel("Hour (CET)"); a2.set_xticks(range(0, 24, 3))
finish(fig, a1, "A full battery loses value as its selling hours pass",
       "V_t(level) by backward induction, DE_LU 20 August 2024 (EUR still to earn)",
       os.path.join(IMG, "ch03_fig_03.png"))

# Figure 3.4 cumulative profit of the regime policy
dates = pd.date_range("2024-01-01", periods=B.ND_TRAIN)
fig, ax = new_fig()
ax.plot(dates, np.cumsum(per_day) / 1000, color=BLUE, label=f"exact optimum, €{opt/1000:.1f}k")
ax.plot(dates, np.cumsum(clock_days) / 1000, color=GREY, label=f"clock rule, €{clock_tot/1000:.1f}k")
ax.plot(dates, np.cumsum(days_reg) / 1000, color=ORANGE, label=f"regime MDP policy, −€{-tot/1000:.1f}k")
ax.set_ylabel("Cumulative profit (thousand EUR)"); ax.legend(loc="lower left")
import matplotlib.dates as mdates
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
finish(fig, ax, "An exact answer to the wrong model loses money for months",
       "The regime MDP's optimal policy run on real 2024 hours, one-day episodes",
       os.path.join(IMG, "ch03_fig_04.png"))
print("figures saved:", sorted(f for f in os.listdir(IMG) if f.startswith("ch03")))
