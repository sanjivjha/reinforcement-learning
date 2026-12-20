"""Chapter 1. The reward loop.
Companion code for 'Reinforcement Learning: Trial, Error, Reward'. Recomputes every number in Chapter 1 and draws Figures 1.1 to 1.4.
Data: SMARD (Bundesnetzagentur), DE_LU day-ahead prices (run code/get_data.py first).
Runs in about 5 seconds on a laptop CPU."""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN, INK, MUTED  # noqa: E402
import battery as B  # noqa: E402

IMG = os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)
apply()

# ---------------------------------------------------------------- the data and the battery
df = B.load_frame(2024)
p = df.price.to_numpy()
print(f"hours {len(p)}, days {len(p)//24}; price mean {p.mean():.2f}, median {np.median(p):.2f}, "
      f"min {p.min():.2f}, max {p.max():.2f} EUR/MWh; negative hours {(p < 0).sum()}")
print(f"battery: {B.E_MAX:.0f} MWh, {B.P_MAX:.0f} MW, round trip {B.ETA:.0%}, wear EUR {B.WEAR:.0f}/MWh moved")
for a, u in zip(B.ACTIONS, B.U_OF_ACTION):
    print(f"  {a:9s}: reward at price p = {B.step_reward(1.0, 5.0, u)[0] - B.step_reward(0.0, 5.0, u)[0]:+.1f} p "
          f"{B.step_reward(0.0, 5.0, u)[0]:+.0f}")

# ---------------------------------------------------------------- 1.1 one step of the loop (a real hour)
DAY = pd.Timestamp("2024-08-20")
d = int((DAY - pd.Timestamp("2024-01-01")).days)
day = p[24 * d:24 * (d + 1)]
print(f"\n1.1 day {DAY.date()} ({DAY.day_name()}), index {d}; prices:", day.round(2).tolist())
h = 12
r, soc = B.step_reward(day[h], 0.0, -1.0)
print(f"  hour {h:02d}:00 price {day[h]:.2f}: charge from empty -> reward {r:.2f} EUR, charge level {soc:.0f} MWh")
h2 = 18
r2, soc2 = B.step_reward(day[h2], 5.0, 1.0)
print(f"  hour {h2:02d}:00 price {day[h2]:.2f}: discharge 5 MWh -> sells {B.ETA*5:.1f} MWh, reward {r2:.2f} EUR")
print(f"  a 5 MWh cycle bought at {day[h]:.2f} pays only if the selling price exceeds "
      f"(5 x {day[h]:.2f} + 50) / 4.4 = {(5*day[h] + 50)/4.4:.2f} EUR/MWh; at 30: {(5*30 + 50)/4.4:.2f}")
print(f"  the pair of hours nets {r + r2:.2f} EUR")
print(f"  2024 hours above {(5*day[h] + 50)/4.4:.2f}: {(p > (5*day[h] + 50)/4.4).mean():.1%}")
pm = p.mean()
print(f"  bought at the 2024 mean price {pm:.2f}, break-even sell price (5 x {pm:.2f} + 50) / 4.4 = {(5*pm + 50)/4.4:.2f}; "
      f"hours above it {(p > (5*pm + 50)/4.4).mean():.1%}")

# ---------------------------------------------------------------- 1.2 / 1.3 the 4-hour toy and the discount
print("\n1.2 toy prices", B.TOY_PRICES, "| action sequences", 3 ** 4)
toy = B.ToyBattery()
plans = {"charge, charge, discharge, discharge": (0, 0, 2, 2),
         "hold, charge, hold, discharge": (1, 0, 1, 2),
         "hold, hold, hold, hold": (1, 1, 1, 1)}
for name, seq in plans.items():
    rs, socs = toy.rollout(seq)
    gs = {g: B.discounted_return(rs, g) for g in (1.0, 0.9, 0.5)}
    print(f"  {name:38s} rewards {[round(x, 2) for x in rs]} levels {socs} "
          + " ".join(f"G(gamma={g})={v:.2f}" for g, v in gs.items()))
for g in (1.0, 0.9, 0.5):
    best = B.enumerate_toy(g)
    top = [b for b in best if abs(b[0] - best[0][0]) < 1e-9]
    print(f"  best return with gamma={g}: {best[0][0]:.2f}, by", [tuple(B.ACTIONS[a] for a in t[1]) for t in top][:3])
print("  0.9 * 0.9 =", round(0.9 ** 2, 4), "| 0.9^3 =", round(0.9 ** 3, 4), "| 0.5^3 =", 0.5 ** 3)
for g in (0.99, 0.9, 0.5):
    print(f"  weight of a reward 23 hours ahead, gamma={g}: {g**23:.3f}; 1/(1-gamma) = {1/(1-g):.0f} steps")

# ---------------------------------------------------------------- 1.4 the best plan for one real day
print(f"\n1.4 action sequences in a 24-hour day: 3^24 = {3**24:,}")
print(f"  0.9^15 = {0.9**15:.3f}")
prof = p.reshape(-1, 24).mean(0)
print("  2024 mean price by hour:", prof.round(1).tolist())
print(f"  morning peak hour {prof[:12].argmax()} ({prof[:12].max():.1f}), evening peak hour {12+prof[12:].argmax()} "
      f"({prof[12:].max():.1f}), midday low hour {10+prof[10:17].argmin()} ({prof[10:17].min():.1f})")
v, acts, V = B.dp_optimum(day)
rs, socs, s = [], [], 0.0
for hh, a in enumerate(acts):
    r_, s = B.step_reward(day[hh], s, B.U_OF_ACTION[a])
    rs.append(r_)
    socs.append(s)
print(f"\n1.4 optimum for {DAY.date()}: {v:.2f} EUR; plan", "".join("C.D"[a] for a in acts))
for hh in range(24):
    if acts[hh] != 1:
        print(f"  {hh:02d}:00 {B.ACTIONS[acts[hh]]:9s} price {day[hh]:6.2f} reward {rs[hh]:8.2f} level after {socs[hh]:.0f}")
print(f"  night cycle (hours < 12) {sum(rs[:12]):.2f} EUR, midday cycle {sum(rs[12:]):.2f} EUR; clock share of day optimum "
      f"{B.evaluate(B.fixed_schedule((12, 13), (18, 19)), day)[0] / v:.1%}")
print(f"  bought {sum(1 for a in acts if a == 0)*5} MWh, sold {sum(1 for a in acts if a == 2)*4.4:.1f} MWh, "
      f"wear {sum(1 for a in acts if a != 1)*25} EUR")
clock = B.fixed_schedule((12, 13), (18, 19))
cl_tot, _ = B.evaluate(clock, day)
print(f"  clock rule on this day (charge 12-14, discharge 18-20): {cl_tot:.2f} EUR")

# ---------------------------------------------------------------- 1.5 a year
opt, per_day = B.daily_optimum(p)
yr, _, _ = B.dp_optimum(p)
cl_year, cl_days = B.evaluate(clock, p)
dates = pd.date_range("2024-01-01", periods=B.ND_TRAIN)
print(f"\n1.5 2024 optimum, daily episodes from empty: {opt:,.2f} EUR ({opt/B.E_MAX:,.0f} EUR per MWh of capacity)")
print(f"  with energy carried over midnight (one 8,784-hour episode): {yr:,.2f} EUR")
print(f"  per day: mean {per_day.mean():.2f}, median {np.median(per_day):.2f}, max {per_day.max():.2f} on "
      f"{dates[per_day.argmax()].date()}, days with no profitable trade {(per_day < 1e-9).sum()}")
top = np.sort(per_day)[::-1]
print(f"  best 10% of days ({int(0.1*B.ND_TRAIN)}) earn {top[:int(0.1*B.ND_TRAIN)].sum()/opt:.1%} of the year")
print(f"  clock rule: {cl_year:,.2f} EUR = {cl_year/opt:.1%} of optimum; days it loses money {(cl_days < 0).sum()}")
print(f"  clock rule beats... days where it matches optimum within 1 EUR: {(np.abs(cl_days - per_day) < 1).sum()}")
dmax = int(per_day.argmax())
print(f"  best day is a {dates[dmax].day_name()}")
dmin_hour = p.reshape(-1, 24).argmin(1)
for lo, hi, nm in ((0, 60, "Jan-Feb"), (60, 182, "Mar-Jun"), (182, 274, "Jul-Sep"), (274, 366, "Oct-Dec")):
    hrs_ = dmin_hour[lo:hi]
    print(f"  {nm}: share of days whose cheapest hour is 10:00-16:00 {np.mean((hrs_ >= 10) & (hrs_ <= 16)):.0%}, "
          f"at 03:00-04:00 {np.mean((hrs_ >= 3) & (hrs_ <= 4)):.0%}; clock rule profit {cl_days[lo:hi].sum():,.0f}")
cum = np.cumsum(cl_days)
i0, i1 = int(np.argmax(cum[:120])), 120 + int(np.argmin(cum[120:180]))
print(f"  clock rule cumulative peaks {cum[i0]:,.0f} on {dates[i0].date()} and falls to {cum[i1]:,.0f} on {dates[i1].date()}")
dd = p[24 * dmax:24 * (dmax + 1)]
print(f"  best day prices min {dd.min():.2f} max {dd.max():.2f}, negative hours {(dd < 0).sum()}")
# which hours does the optimum use?
ch = np.zeros(24)
dc = np.zeros(24)
for k in range(B.ND_TRAIN):
    _, a_, _ = B.dp_optimum(p[24 * k:24 * (k + 1)])
    for hh, a in enumerate(a_):
        ch[hh] += a == 0
        dc[hh] += a == 2
print("  most used charge hours", np.argsort(ch)[::-1][:4].tolist(), "discharge hours", np.argsort(dc)[::-1][:4].tolist())
print(f"  charge actions per year {int(ch.sum())}, discharge {int(dc.sum())}, full cycles {dc.sum()/2:.0f}")

p25 = B.load_prices(2025)
opt25, _ = B.daily_optimum(p25)
cl25, _ = B.evaluate(clock, p25)
print(f"  2025 Jan-Sep: optimum {opt25:,.2f}, clock {cl25:,.2f} ({cl25/opt25:.1%})")

# ---------------------------------------------------------------- 1.6 the reward is the specification
opt0, _ = B.daily_optimum(p, wear=0.0)
tot_true = 0.0
cyc0 = 0
for k in range(B.ND_TRAIN):
    _, a_, _ = B.dp_optimum(p[24 * k:24 * (k + 1)], wear=0.0)
    s = 0.0
    for hh, a in enumerate(a_):
        r_, s = B.step_reward(p[24 * k + hh], s, B.U_OF_ACTION[a])
        tot_true += r_
        cyc0 += a == 2
print(f"\n1.6 wear left out of the reward: plan 'earns' {opt0:,.2f} EUR on paper; charged real wear it makes "
      f"{tot_true:,.2f} EUR; discharge hours {cyc0} vs {int(dc.sum())} ({cyc0/dc.sum()-1:.1%} more); ratio to optimum {tot_true/opt:.3f}; "
      f"shortfall {opt - tot_true:,.2f} EUR")
import time
t = time.time()
B.daily_optimum(p)
print(f"  exact optimum for the year computed in {time.time()-t:.2f} s")

# ---------------------------------------------------------------- figures
# Figure 1.1 the loop
fig, ax = plt.subplots(figsize=(6.9, 3.9))
ax.set_xlim(0, 10); ax.set_ylim(0.1, 4.2); ax.axis("off")


def box(x, y, w, hgt, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, hgt, boxstyle="round,pad=0.08", fc="white", ec=color, lw=2))
    ax.text(x + w / 2, y + hgt / 2, text, ha="center", va="center", fontsize=11, color=INK)


box(0.4, 1.4, 3.0, 1.6, "Agent\n(the operator's policy π)", BLUE)
box(6.6, 1.4, 3.0, 1.6, "Environment\n(battery + market)", ORANGE)
kw = dict(arrowstyle="-|>", mutation_scale=16, lw=1.8, color=GREY)
ax.add_patch(FancyArrowPatch((3.5, 2.75), (6.5, 2.75), connectionstyle="arc3,rad=-0.25", **kw))
ax.add_patch(FancyArrowPatch((6.5, 1.65), (3.5, 1.65), connectionstyle="arc3,rad=-0.25", **kw))
ax.text(5.0, 3.75, "action a: charge, hold or discharge", ha="center", fontsize=10.5, color=INK)
ax.text(5.0, 0.45, "next state s′ (charge level, hour, price)\nand reward r (EUR this hour)", ha="center",
        fontsize=10.5, color=INK)
finish(fig, ax, "Act, observe, get paid, repeat", "One turn of the loop is one hour of battery operation",
       os.path.join(IMG, "ch01_fig_01.png"))

# Figure 1.2 discount weights
fig, ax = new_fig()
k = np.arange(24)
for g, c in ((1.0, GREY), (0.99, BLUE), (0.9, ORANGE), (0.5, GREEN)):
    ax.plot(k, g ** k, color=c, marker="o", ms=3, label=f"γ = {g}")
ax.set_xlabel("Hours ahead (k)"); ax.set_ylabel("Weight γᵏ on that hour's reward")
ax.legend(loc="center right")
finish(fig, ax, "The discount sets how far ahead the agent looks",
       "Weight of a reward k hours ahead, γᵏ, for four discount factors", os.path.join(IMG, "ch01_fig_02.png"))

# Figure 1.3 the real day
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.9, 5.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
hrs = np.arange(24)
a1.plot(hrs, day, color=GREY, marker="o", ms=3)
for hh, a in enumerate(acts):
    if a == 0:
        a1.plot(hh, day[hh], "o", color=BLUE, ms=10)
    if a == 2:
        a1.plot(hh, day[hh], "o", color=ORANGE, ms=10)
a1.plot([], [], "o", color=BLUE, label="charge"); a1.plot([], [], "o", color=ORANGE, label="discharge")
a1.legend(loc="upper left"); a1.set_ylabel("Price (EUR/MWh)")
a2.step(np.arange(25), [0] + socs, where="pre", color=BLUE)
a2.set_ylabel("Stored (MWh)"); a2.set_xlabel("Hour (CET)"); a2.set_yticks([0, 5, 10]); a2.set_xticks(range(0, 25, 3))
finish(fig, a1, f"The best plan for one summer day earns €{v:,.2f}",
       "DE_LU day-ahead prices, Tuesday 20 August 2024, and the exact optimum", os.path.join(IMG, "ch01_fig_03.png"))

# Figure 1.4 cumulative profit over the year
fig, ax = new_fig()
ax.plot(dates, np.cumsum(per_day) / 1000, color=BLUE, label=f"exact optimum, €{opt/1000:.1f}k")
ax.plot(dates, np.cumsum(cl_days) / 1000, color=ORANGE, label=f"clock rule, €{cl_year/1000:.1f}k")
ax.plot(dates, np.zeros(B.ND_TRAIN), color=GREY, label="do nothing, €0")
ax.set_ylabel("Cumulative profit (thousand EUR)"); ax.legend(loc="upper left")
import matplotlib.dates as mdates
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
finish(fig, ax, f"A fixed clock rule earns {cl_year/opt:.0%} of what is possible",
       "10 MWh / 5 MW battery on DE_LU day-ahead prices, 2024, one-day episodes", os.path.join(IMG, "ch01_fig_04.png"))
print("\nfigures saved:", sorted(f for f in os.listdir(IMG) if f.startswith("ch01")))
