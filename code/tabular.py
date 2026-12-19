"""Fast tabular learners for Chapter 8 (the Chapter 4 agents, re-run with 10 seeds, and offline RL).

learn() reproduces spec_numbers.learn exactly (same random-number calls, same updates) but looks up
precomputed rewards instead of calling battery.step_reward, so one 50,000-episode run takes about 2 s.
State: (charge level 0/1/2, hour, day-rank bin of 4), 288 states, as BatteryEnv(obs="tabular", bins="day").
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import battery as B  # noqa: E402

NB = 4


def tables(prices):
    """Reward and next level for every hour t, level l, action a (rewards in EUR)."""
    prices = np.asarray(prices, float)
    T = len(prices)
    R = np.zeros((T, B.N_SOC, 3))
    L2 = np.zeros((T, B.N_SOC, 3), int)
    for t in range(T):
        for lvl in range(B.N_SOC):
            for a in range(3):
                r, soc = B.step_reward(prices[t], lvl * B.STEP, B.U_OF_ACTION[a])
                R[t, lvl, a] = r
                L2[t, lvl, a] = int(round(soc / B.STEP))
    return R, L2


P19 = B.load_prices(2019)
R19, L19 = tables(P19)
BINS19 = B.day_rank_bins(P19, NB)


def learn(method, eps_n=50000, alpha=0.05, eps=0.3, seed=0, prices_tables=(R19, L19, BINS19)):
    """Monte Carlo ('mc', every-visit, step 1/N), Q-learning ('q') or SARSA ('sarsa') on random 2019 days."""
    Rt, Lt, bins = prices_tables
    Rl, Ll, bl = Rt.tolist(), Lt.tolist(), bins.tolist()
    n_days = len(bins) // 24
    rng = np.random.default_rng(seed)
    Q = [[[[0.0, 0.0, 0.0] for _ in range(NB)] for _ in range(24)] for _ in range(B.N_SOC)]
    N = [[[[0, 0, 0] for _ in range(NB)] for _ in range(24)] for _ in range(B.N_SOC)]

    def argmax(q):
        return 0 if (q[0] >= q[1] and q[0] >= q[2]) else (1 if q[1] >= q[2] else 2)

    for _ in range(eps_n):
        d = int(rng.integers(n_days))
        lvl = 0
        b0 = bl[d * 24]
        q0 = Q[0][0][b0]
        a = int(rng.integers(3)) if rng.random() < eps else argmax(q0)
        traj = []
        s = (0, 0, b0)
        for h in range(24):
            t = d * 24 + h
            r = Rl[t][lvl][a]
            l2 = Ll[t][lvl][a]
            qs = Q[s[0]][s[1]][s[2]]
            if h < 23:
                s2 = (l2, h + 1, bl[t + 1])
                qs2 = Q[l2][h + 1][s2[2]]
                a2 = int(rng.integers(3)) if rng.random() < eps else argmax(qs2)
            traj.append((s, a, r))
            if method == "q":
                qs[a] += alpha * (r + (max(qs2) if h < 23 else 0.0) - qs[a])
            elif method == "sarsa":
                qs[a] += alpha * (r + (qs2[a2] if h < 23 else 0.0) - qs[a])
            if h < 23:
                s, a, lvl = s2, a2, l2
        if method == "mc":
            G = 0.0
            for s_, a_, r_ in reversed(traj):
                G += r_
                n = N[s_[0]][s_[1]][s_[2]]
                n[a_] += 1
                q = Q[s_[0]][s_[1]][s_[2]]
                q[a_] += (G - q[a_]) / n[a_]
    return np.array(Q)


def greedy_profit(Q, prices, start_level=0):
    """Total EUR of the greedy policy on every day of prices (ties: the first action, as np.argmax)."""
    prices = np.asarray(prices, float)
    bins = B.day_rank_bins(prices, NB)
    tot = 0.0
    for d in range(len(prices) // 24):
        lvl = start_level
        for h in range(24):
            t = d * 24 + h
            r, soc = B.step_reward(prices[t], lvl * B.STEP, B.U_OF_ACTION[int(Q[lvl, h, bins[t]].argmax())])
            tot += r
            lvl = int(round(soc / B.STEP))
    return tot
