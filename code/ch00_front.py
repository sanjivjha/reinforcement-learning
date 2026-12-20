"""Front and back matter figures for 'Reinforcement Learning: Trial, Error, Reward'.
Draws the chapter map in Start here (images/start_fig_01.png) and the back-cover chart (images/backcover.png).
The back-cover chart reads code/out/ch05..ch08_results.json, written by code/ch05.py to code/ch08.py.
Run:  python code/ch00_front.py"""
import os
import sys
import json
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN, INK  # noqa: E402

IMG = os.path.join(ROOT, "images", "")
OUT = os.path.join(ROOT, "code", "out")
apply()

# ---------------------------------------------------------------- the chapter map
CH = [("1  The reward loop", "Agent, state, action,\nreward, return", "the exact yardstick"),
      ("2  Bandits", "One choice, no state:\nexplore or exploit", "regret"),
      ("3  Values, Bellman", "V and Q with a model:\nvalue iteration", "exact, given the model"),
      ("4  Learning from\nexperience", "Monte Carlo, TD,\nSARSA, Q-learning", "a table of 864 numbers"),
      ("5  Deep value\nlearning", "DQN: replay, target\nnetwork, Double DQN", "4,803 weights"),
      ("6  Policy gradients", "REINFORCE, baseline,\nactor-critic, GAE", "the gradient LLMs use"),
      ("7  PPO and trust\nregions", "Clipped ratio,\nSAC for continuous", "the default today"),
      ("8  RL in practice", "Rewards, seeds, logs,\ntools, when not to", "go or no-go")]
fig, ax = plt.subplots(figsize=(6.9, 4.6))
ax.axis("off"); ax.grid(False)
ax.set_xlim(0, 100); ax.set_ylim(0, 70)
w, h = 22, 24
xs = [1.5, 26.5, 51.5, 76.5]
y_top, y_bot = 38, 6
pos = [(x, y_top) for x in xs] + [(x, y_bot) for x in reversed(xs)]
colors = [BLUE] * 4 + [GREEN] * 3 + [ORANGE]
for (title, body, foot), (x, y), c in zip(CH, pos, colors):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.6", fc=c, ec="none"))
    ax.text(x + w / 2, y + h - 4.2, title, ha="center", va="center", color="white", fontsize=8.6, fontweight="bold",
            linespacing=1.1)
    ax.text(x + w / 2, y + h / 2 - 1.8, body, ha="center", va="center", color="white", fontsize=7.4, linespacing=1.2)
    ax.text(x + w / 2, y + 2.6, foot, ha="center", va="center", color="white", fontsize=7.2, style="italic")
arr = dict(arrowstyle="-|>", mutation_scale=11, color=GREY, lw=1.5)
for k in range(3):
    ax.add_patch(FancyArrowPatch((pos[k][0] + w + 0.6, y_top + h / 2), (pos[k + 1][0] - 0.6, y_top + h / 2), **arr))
ax.add_patch(FancyArrowPatch((xs[3] + w / 2, y_top - 0.8), (xs[3] + w / 2, y_bot + h + 0.8), **arr))
for k in range(4, 7):
    ax.add_patch(FancyArrowPatch((pos[k][0] - 0.6, y_bot + h / 2), (pos[k + 1][0] + w + 0.6, y_bot + h / 2), **arr))
ax.text(1.5, 67.5, "Foundations: tables and exact models", fontsize=9.5, color=BLUE, va="center")
ax.text(1.5, 2.0, "Networks and modern methods (green); practice and when not to use RL (orange)", fontsize=9.0,
        color=GREY, va="center")
fig.savefig(IMG + "start_fig_01.png", bbox_inches="tight")
plt.close(fig)
print("start_fig_01.png written")

# ---------------------------------------------------------------- the back-cover chart
res = {}
for ch in ("ch05", "ch06", "ch07"):
    fp = os.path.join(OUT, f"{ch}_results.json")
    if os.path.exists(fp):
        res.update(json.load(open(fp)))
c8 = json.load(open(os.path.join(OUT, "ch08_results.json")))
import battery as B  # noqa: E402
OPT24 = B.daily_optimum(B.load_prices(2024))[0]
mean = lambda k: sum(res[k]["y2024"]) / len(res[k]["y2024"]) / OPT24
rows = [("Clock rule", c8["clock"], GREY), ("Tabular Q-learning", sum(c8["q"]) / 10, BLUE),
        ("Tabular Monte Carlo", sum(c8["mc"]) / 10, BLUE), ("Actor-critic, warm start", mean("actor-critic (GAE), warm start"), BLUE),
        ("Soft actor-critic", mean("SAC, continuous actions"), BLUE), ("DQN", mean("DQN"), BLUE),
        ("Double DQN", mean("Double DQN"), BLUE), ("PPO", sum(c8["ppo128"]) / 10, BLUE),
        ("Exact planner, prices known", 1.0, INK)]
rows.sort(key=lambda r: r[1])
fig, ax = new_fig(h=4.4)
for k, (lab, v, c) in enumerate(rows):
    ax.barh(k, v * 100, color=c, height=0.62)
    ax.text(v * 100 + 1, k, f"{v:.0%}", va="center", fontsize=9)
    print(f"  {lab}: {v:.1%}")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=9)
ax.set_xlim(0, 112); ax.set_xlabel(f"% of the 2024 optimum, EUR {OPT24:,.0f} (mean of 3 or 10 runs)")
ax.grid(axis="y", visible=False)
finish(fig, ax, "One battery, one yardstick", "Grid battery on 2024 DE_LU day-ahead prices", IMG + "backcover.png")
print("backcover.png written")
