"""The grid battery: single source of truth for the running example of 'Reinforcement Learning: Trial, Error, Reward'.

Every chapter imports from here. Do not copy these constants into chapter scripts.

The battery (teaching parameters, round and realistic for a 2-hour lithium-ion unit):
  capacity E_MAX = 10 MWh, power P_MAX = 5 MW, so one full-power hour moves STEP = 5 MWh.
  round-trip efficiency 88%: charging buys x MWh from the grid and stores x MWh;
  discharging removes x MWh from storage and sells 0.88 x MWh to the grid (all loss on the way out).
  wear: EUR 5 per MWh moved in or out of storage (so EUR 25 per full-power hour, either direction).
Prices: DE_LU day-ahead, EUR/MWh, hourly, fixed CET clock (see get_data.py).

Reward of one hour, with x_in MWh charged, x_out MWh discharged, price p:
    r = p * (ETA * x_out - x_in) - WEAR * (x_in + x_out)
Full-power cases:  charge  r = -5p - 25;   hold  r = 0;   discharge  r = 4.4p - 25.

Action conventions
  discrete: 0 = charge, 1 = hold, 2 = discharge  (the u values -1, 0, +1)
  continuous: u in [-1, 1], power = 5u MW; u < 0 charges, u > 0 discharges.
Infeasible requests are clipped: charging a full battery or discharging an empty one acts as hold.

Contents
  load_prices(year)          hourly prices as a numpy array (2024: 8,784 values; 2025: 6,552)
  step_reward(p, soc, u)     one-hour physics: returns (reward, new_soc)
  ToyBattery                 4-hour hand-checkable version (teaching prices)
  enumerate_toy()            all 81 action sequences of the toy, with returns
  BatteryEnv                 Gymnasium env (discrete or continuous; day or year episodes; tabular or feature obs)
  dp_optimum(prices, ...)    exact optimum of the discrete battery by dynamic programming
  milp_optimum_day(prices)   exact optimum of the continuous battery for one day (scipy.optimize.milp, HiGHS)
  regime_mdp(prices)         the 6-state low/high price MDP used for value iteration (Chapter 3)
  evaluate(policy, prices)   run a policy function over daily episodes and total the profit
"""
import os
import numpy as np

E_MAX = 10.0      # MWh stored energy at full charge
P_MAX = 5.0       # MW
STEP = 5.0        # MWh moved in one full-power hour
ETA = 0.88        # round-trip efficiency, applied on discharge
WEAR = 5.0        # EUR per MWh moved in or out of storage
N_SOC = 3         # discrete charge levels: 0, 5, 10 MWh
ACTIONS = ("charge", "hold", "discharge")
U_OF_ACTION = (-1.0, 0.0, 1.0)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

# Teaching prices for the 4-hour toy (EUR/MWh). Invented, labeled as such in the text.
TOY_PRICES = (30.0, 20.0, 50.0, 60.0)

ND_TRAIN = 366   # days in the training year, 2024 (a leap year)


def load_prices(year=2024):
    """Hourly DE_LU day-ahead prices, EUR/MWh, fixed CET clock, 24 per day."""
    import pandas as pd
    name = {2024: "de_lu_2024.csv", 2025: "de_lu_2025_q1q3.csv"}[year]
    return pd.read_csv(os.path.join(DATA, name)).price.to_numpy(dtype=float)


def load_frame(year=2024):
    import pandas as pd
    name = {2024: "de_lu_2024.csv", 2025: "de_lu_2025_q1q3.csv"}[year]
    return pd.read_csv(os.path.join(DATA, name), parse_dates=["cet_time"])


def step_reward(p, soc, u, wear=WEAR):
    """One hour. p price EUR/MWh, soc MWh stored, u in [-1, 1]. Returns (reward EUR, new soc MWh)."""
    u = float(np.clip(u, -1.0, 1.0))
    if u < 0:
        x_in, x_out = min(-u * STEP, E_MAX - soc), 0.0
    else:
        x_in, x_out = 0.0, min(u * STEP, soc)
    r = p * (ETA * x_out - x_in) - wear * (x_in + x_out)
    return float(r), float(soc + x_in - x_out)


def discounted_return(rewards, gamma):
    """G_0 = r_1 + gamma r_2 + gamma^2 r_3 + ..."""
    return float(sum(gamma ** k * r for k, r in enumerate(rewards)))


# ----------------------------------------------------------------------------- toy
class ToyBattery:
    """Four hours, teaching prices, starts empty. Small enough to enumerate every policy by hand."""

    def __init__(self, prices=TOY_PRICES):
        self.prices = tuple(prices)

    def rollout(self, actions):
        """actions: sequence of 0/1/2. Returns per-hour rewards and the charge level after each hour."""
        soc, rs, socs = 0.0, [], []
        for p, a in zip(self.prices, actions):
            r, soc = step_reward(p, soc, U_OF_ACTION[a])
            rs.append(r)
            socs.append(soc)
        return rs, socs


def enumerate_toy(gamma=1.0, prices=TOY_PRICES):
    """All 3^4 = 81 action sequences of the toy with their discounted returns, best first."""
    import itertools
    toy = ToyBattery(prices)
    out = []
    for seq in itertools.product(range(3), repeat=len(prices)):
        rs, socs = toy.rollout(seq)
        out.append((discounted_return(rs, gamma), seq, rs, socs))
    out.sort(key=lambda t: -t[0])
    return out


# ----------------------------------------------------------------------------- exact optimum
def dp_optimum(prices, start_soc=0, gamma=1.0, terminal_value=None, wear=WEAR):
    """Exact optimum of the discrete battery (charge levels 0/5/10 MWh) over a price sequence.

    Backward induction: V_t(s) = max_a [ r(p_t, s, a) + gamma V_{t+1}(s') ], V_T = terminal_value (zeros).
    Returns (optimal return from start_soc, list of optimal actions, V table of shape (T+1, 3)).
    """
    prices = np.asarray(prices, dtype=float)
    T = len(prices)
    V = np.zeros((T + 1, N_SOC)) if terminal_value is None else np.vstack(
        [np.zeros((T, N_SOC)), np.asarray(terminal_value, float)[None]])
    best = np.zeros((T, N_SOC), dtype=int)
    for t in range(T - 1, -1, -1):
        for s in range(N_SOC):
            q = []
            for a in range(3):
                r, s2 = step_reward(prices[t], s * STEP, U_OF_ACTION[a], wear)
                q.append(r + gamma * V[t + 1, int(round(s2 / STEP))])
            q = np.array(q)
            best[t, s] = 1 if q[1] >= q.max() - 1e-9 else int(np.argmax(q))   # ties go to hold
            V[t, s] = q[best[t, s]]
    s, acts = start_soc, []
    for t in range(T):
        a = best[t, s]
        acts.append(int(a))
        _, s2 = step_reward(prices[t], s * STEP, U_OF_ACTION[a], wear)
        s = int(round(s2 / STEP))
    return float(V[0, start_soc]), acts, V


def daily_optimum(prices, wear=WEAR):
    """Sum over days of the per-day optimum (each day starts empty; energy left at midnight is worth 0)."""
    prices = np.asarray(prices, float)
    per_day = np.array([dp_optimum(prices[d * 24:(d + 1) * 24], wear=wear)[0] for d in range(len(prices) // 24)])
    return float(per_day.sum()), per_day


def milp_optimum_day(prices):
    """Exact optimum of the continuous battery (any power in [-5, 5] MW, any charge level) for one day.

    Variables per hour: x_in, x_out in [0, 5] MWh, soc in [0, 10], binary z (1 = charging hour) so the
    battery cannot charge and discharge in the same hour, matching the env. Starts empty.
    """
    from scipy.optimize import milp, LinearConstraint, Bounds
    p = np.asarray(prices, float)
    T = len(p)
    n = 4 * T   # [x_in(T), x_out(T), soc(T), z(T)]
    c = np.concatenate([p + WEAR, -(ETA * p) + WEAR, np.zeros(T), np.zeros(T)])  # minimize cost
    A, lo, hi = [], [], []
    for t in range(T):
        row = np.zeros(n)
        row[2 * T + t] = 1.0
        row[t] = -1.0
        row[T + t] = 1.0
        if t > 0:
            row[2 * T + t - 1] = -1.0
        A.append(row); lo.append(0.0); hi.append(0.0)        # soc_t = soc_{t-1} + x_in - x_out
        r1 = np.zeros(n); r1[t] = 1.0; r1[3 * T + t] = -STEP
        A.append(r1); lo.append(-np.inf); hi.append(0.0)       # x_in <= 5 z
        r2 = np.zeros(n); r2[T + t] = 1.0; r2[3 * T + t] = STEP
        A.append(r2); lo.append(-np.inf); hi.append(STEP)      # x_out <= 5 (1 - z)
    ub = np.concatenate([np.full(T, STEP), np.full(T, STEP), np.full(T, E_MAX), np.ones(T)])
    integrality = np.concatenate([np.zeros(3 * T), np.ones(T)])
    res = milp(c, constraints=LinearConstraint(np.array(A), lo, hi), bounds=Bounds(np.zeros(n), ub),
               integrality=integrality)
    assert res.status == 0, res.message
    x = res.x
    return float(-res.fun), x[:T] - x[T:2 * T]   # profit, net charge per hour (+ charge, - discharge)


# ----------------------------------------------------------------------------- Chapter 3 MDP
def regime_mdp(prices, threshold=None):
    """A 6-state MDP: charge level (0, 5, 10 MWh) x price regime (low, high).

    Regime = low if the hourly price is below the threshold (default: the year's median).
    Transition between regimes estimated from consecutive hours; reward uses the regime's mean price.
    Returns dict with threshold, mean prices, the 2x2 regime transition matrix, and P[s, a, s'], R[s, a].
    State index s = 2 * level + regime.
    """
    p = np.asarray(prices, float)
    thr = float(np.median(p)) if threshold is None else threshold
    g = (p >= thr).astype(int)
    means = np.array([p[g == 0].mean(), p[g == 1].mean()])
    M = np.zeros((2, 2))
    for a, b in zip(g[:-1], g[1:]):
        M[a, b] += 1
    M = M / M.sum(1, keepdims=True)
    nS = 2 * N_SOC
    P = np.zeros((nS, 3, nS))
    R = np.zeros((nS, 3))
    for lvl in range(N_SOC):
        for k in range(2):
            s = 2 * lvl + k
            for a in range(3):
                r, soc2 = step_reward(means[k], lvl * STEP, U_OF_ACTION[a])
                lvl2 = int(round(soc2 / STEP))
                R[s, a] = r
                for k2 in range(2):
                    P[s, a, 2 * lvl2 + k2] += M[k, k2]
    return dict(threshold=thr, means=means, M=M, P=P, R=R)


def value_iteration(P, R, gamma, sweeps=None, tol=1e-9):
    """Synchronous value iteration. Returns V, Q, the list of V after each sweep."""
    V = np.zeros(P.shape[0])
    hist = [V.copy()]
    k = 0
    while True:
        Q = R + gamma * P @ V
        V2 = Q.max(1)
        hist.append(V2.copy())
        k += 1
        done = (sweeps is not None and k >= sweeps) or (sweeps is None and np.max(np.abs(V2 - V)) < tol)
        V = V2
        if done:
            return V, R + gamma * P @ V, hist


# ----------------------------------------------------------------------------- Gymnasium env
def price_edges(prices, n_bins=4):
    """Quantile edges for the tabular price feature (default quartiles of the given prices)."""
    return np.quantile(np.asarray(prices, float), np.linspace(0, 1, n_bins + 1)[1:-1])


try:
    import gymnasium as gym
    from gymnasium import spaces

    class BatteryEnv(gym.Env):
        """Grid battery on hourly day-ahead prices.

        prices      1-D array, length a multiple of 24.
        episode     "day" (24 steps from an empty battery; day picked at random, or by reset(options={"day": d}))
                    or "year" (all hours in one episode, from an empty battery).
        continuous  False: Discrete(3) actions 0 charge, 1 hold, 2 discharge.  True: Box(-1, 1) power fraction u.
        obs         "tabular": Discrete index of (level 0..2, hour 0..23, price bin 0..n_bins-1)
                               = (level * 24 + hour) * n_bins + bin; only with continuous=False.
                               bins="day" (default): bin = the hour's price rank within its own day,
                               cut into n_bins equal groups (rank 0-5 -> 0, ..., 18-23 -> 3 for n_bins=4).
                               bins="year": bin = quantile of the price among all prices (edges).
                    "features": Box float32 [soc/10, sin(2 pi h/24), cos(2 pi h/24), p/100,
                               day mean/100, (p - day min)/(day max - day min)].
                    Day-ahead prices for the whole day are public before it starts, so day statistics
                    are fair inputs.
        Reward: EUR for the hour (see module docstring). info holds price, soc, x_in, x_out.
        """
        metadata = {"render_modes": []}

        def __init__(self, prices=None, episode="day", continuous=False, obs="tabular",
                     n_bins=4, edges=None, bins="day"):
            super().__init__()
            self.prices = load_prices(2024) if prices is None else np.asarray(prices, float)
            assert len(self.prices) % 24 == 0
            self.n_days = len(self.prices) // 24
            self.episode, self.continuous, self.obs_mode, self.n_bins = episode, continuous, obs, n_bins
            self.bins = bins
            # rank of each hour's price within its own day (0 = cheapest hour, 23 = dearest)
            self.day_rank = np.argsort(np.argsort(self.prices.reshape(-1, 24), axis=1, kind="stable"),
                                       axis=1).reshape(-1)
            self.edges = price_edges(self.prices, n_bins) if edges is None else np.asarray(edges)
            d = self.prices.reshape(-1, 24)
            self.day_mean, self.day_min, self.day_max = d.mean(1), d.min(1), d.max(1)
            if continuous:
                assert obs == "features", "continuous actions need feature observations"
                self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
            else:
                self.action_space = spaces.Discrete(3)
            if obs == "tabular":
                self.observation_space = spaces.Discrete(N_SOC * 24 * n_bins)
            else:
                lo = np.array([0, -1, -1, -10, -10, 0], np.float32)
                self.observation_space = spaces.Box(lo, -lo + np.array([1, 0, 0, 0, 0, 1], np.float32), dtype=np.float32)
            self.t0 = self.t = 0
            self.soc = 0.0

        def _obs(self):
            p = self.prices[self.t]
            h = self.t % 24
            if self.obs_mode == "tabular":
                lvl = int(round(self.soc / STEP))
                if self.bins == "day":
                    b = int(self.day_rank[self.t]) * self.n_bins // 24
                else:
                    b = int(np.searchsorted(self.edges, p, side="right"))
                return (lvl * 24 + h) * self.n_bins + b
            day = self.t // 24
            span = max(self.day_max[day] - self.day_min[day], 1e-6)
            return np.array([self.soc / E_MAX, np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
                             p / 100.0, self.day_mean[day] / 100.0, (p - self.day_min[day]) / span],
                            dtype=np.float32)

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            self.soc = 0.0
            if self.episode == "year":
                self.t0 = 0
            else:
                day = (options or {}).get("day")
                if day is None:
                    day = int(self.np_random.integers(self.n_days))
                self.t0 = 24 * day
            self.t = self.t0
            self.T = len(self.prices) if self.episode == "year" else 24
            return self._obs(), {"price": self.prices[self.t], "soc": self.soc}

        def step(self, action):
            u = float(np.asarray(action).reshape(-1)[0]) if self.continuous else U_OF_ACTION[int(action)]
            p = self.prices[self.t]
            soc0 = self.soc
            r, self.soc = step_reward(p, self.soc, u)
            info = {"price": p, "soc": self.soc, "x_in": max(self.soc - soc0, 0.0),
                    "x_out": max(soc0 - self.soc, 0.0)}
            self.t += 1
            terminated = (self.t - self.t0) >= self.T
            obs = self._obs() if not terminated else self._obs_terminal()
            return obs, float(r), terminated, False, info

        def _obs_terminal(self):
            t = self.t
            self.t = t - 1          # reuse the last hour's features; the value of a terminal state is 0
            o = self._obs()
            self.t = t
            return o

    def make_env(**kw):
        return BatteryEnv(**kw)

except ImportError:  # gymnasium missing: the rest of the module still works
    BatteryEnv = None


# ----------------------------------------------------------------------------- evaluation
def day_rank_bins(prices, n_bins=4):
    """Per-hour bin of the price's rank within its day (same rule as BatteryEnv tabular bins='day')."""
    d = np.asarray(prices, float).reshape(-1, 24)
    return (np.argsort(np.argsort(d, axis=1, kind="stable"), axis=1) * n_bins // 24).reshape(-1)


def evaluate(policy, prices, start_soc=0.0):
    """Run policy(t, hour, price, soc, day_prices) -> u in [-1, 1] over each day (start empty).

    Returns total profit EUR and the per-day profits.
    """
    prices = np.asarray(prices, float)
    days = prices.reshape(-1, 24)
    out = []
    for dp_ in days:
        soc, tot = start_soc, 0.0
        for h in range(24):
            u = policy(h, dp_[h], soc, dp_)
            r, soc = step_reward(dp_[h], soc, u)
            tot += r
        out.append(tot)
    out = np.array(out)
    return float(out.sum()), out


def fixed_schedule(charge_hours, discharge_hours):
    """A clock rule: charge at full power in charge_hours, discharge in discharge_hours, else hold."""
    ch, dh = set(charge_hours), set(discharge_hours)

    def pol(h, p, soc, day):
        return -1.0 if h in ch else (1.0 if h in dh else 0.0)
    return pol


if __name__ == "__main__":
    p = load_prices(2024)
    tot, per_day = daily_optimum(p)
    yr, _, _ = dp_optimum(p)
    print(f"2024: {len(p)} hours; daily-episode optimum EUR {tot:,.0f}; year optimum with carry-over EUR {yr:,.0f}")
    env = BatteryEnv()
    from gymnasium.utils.env_checker import check_env
    check_env(BatteryEnv(obs="features"), skip_render_check=True)
    check_env(BatteryEnv(obs="features", continuous=True), skip_render_check=True)
    print("gymnasium check_env passed")
