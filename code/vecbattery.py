"""Vectorized battery for Chapters 5 to 8 of 'Reinforcement Learning: Trial, Error, Reward'.

The same physics and the same six features as battery.BatteryEnv(obs="features"), but many days are
stepped at once with numpy, so a deep RL agent trains in seconds on a laptop CPU instead of minutes.
All constants and the reward come from battery.py; nothing is redefined here. check_against_env() proves
that features and rewards match BatteryEnv exactly on a real day.

Contents
  VecDays(prices)                 days x 24 prices with the per-day statistics the features use
  VecDays.obs(days, h, soc)       (n, 6) float32 features, as BatteryEnv._obs
  VecDays.step(days, h, soc, u)   rewards (EUR) and new charge levels for arrays of days and actions u in [-1, 1]
  run_policy(vd, act_fn)          run a deterministic policy on every day at once; total EUR and per-day EUR
  yardsticks()                    exact optimum and clock rule for 2024 and 2025 Jan-Sep
  iqm(x), bootstrap_ci(x)         interquartile mean and a percentile bootstrap interval
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import battery as B  # noqa: E402

U = np.array(B.U_OF_ACTION)          # discrete action index -> u


class VecDays:
    def __init__(self, prices):
        self.P = np.asarray(prices, float).reshape(-1, 24)
        self.n_days = len(self.P)
        self.mean, self.min, self.max = self.P.mean(1), self.P.min(1), self.P.max(1)
        self.span = np.maximum(self.max - self.min, 1e-6)

    def obs(self, days, h, soc):
        days = np.asarray(days)
        p = self.P[days, h]
        n = len(days)
        o = np.empty((n, 6), np.float32)
        o[:, 0] = soc / B.E_MAX
        o[:, 1] = np.sin(2 * np.pi * h / 24)
        o[:, 2] = np.cos(2 * np.pi * h / 24)
        o[:, 3] = p / 100.0
        o[:, 4] = self.mean[days] / 100.0
        o[:, 5] = (p - self.min[days]) / self.span[days]
        return o

    def step(self, days, h, soc, u):
        """Vectorized battery.step_reward. u: array in [-1, 1]. Returns (reward EUR, new soc)."""
        p = self.P[np.asarray(days), h]
        u = np.clip(np.asarray(u, float), -1.0, 1.0)
        x_in = np.where(u < 0, np.minimum(-u * B.STEP, B.E_MAX - soc), 0.0)
        x_out = np.where(u > 0, np.minimum(u * B.STEP, soc), 0.0)
        r = p * (B.ETA * x_out - x_in) - B.WEAR * (x_in + x_out)
        return r, soc + x_in - x_out


def run_policy(vd, act_fn):
    """act_fn(obs (n,6), h, soc) -> u array. Every day starts empty. Returns total EUR, per-day EUR."""
    days = np.arange(vd.n_days)
    soc = np.zeros(vd.n_days)
    tot = np.zeros(vd.n_days)
    for h in range(24):
        u = act_fn(vd.obs(days, h, soc), h, soc)
        r, soc = vd.step(days, h, soc, u)
        tot += r
    return float(tot.sum()), tot


def yardsticks():
    out = {}
    for yr in (2024, 2025):
        p = B.load_prices(yr)
        out[yr] = dict(opt=B.daily_optimum(p)[0],
                       clock=B.evaluate(B.fixed_schedule((12, 13), (18, 19)), p)[0])
    return out


def iqm(x):
    """Interquartile mean: the mean of the middle 50% of values (Agarwal et al., 2021)."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean())


def bootstrap_ci(x, stat=np.mean, n_boot=10000, level=0.95, seed=0):
    """Percentile bootstrap interval of stat over seeds."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    b = np.array([stat(x[rng.integers(len(x), size=len(x))]) for _ in range(n_boot)])
    a = (1 - level) / 2
    return float(np.quantile(b, a)), float(np.quantile(b, 1 - a))


def check_against_env(prices, day=230):
    """Features and rewards equal BatteryEnv(obs='features') on one day, for a mixed action sequence."""
    env = B.BatteryEnv(prices, obs="features")
    vd = VecDays(prices)
    o, _ = env.reset(options={"day": day})
    soc = np.zeros(1)
    acts = [0, 0, 1, 2, 2, 2, 0, 1, 0, 0, 0, 2] * 2
    for h, a in enumerate(acts):
        assert np.allclose(o, vd.obs([day], h, soc)[0], atol=1e-6)
        o, r, term, _, _ = env.step(a)
        r2, soc = vd.step([day], h, soc, U[[a]])
        assert abs(r - r2[0]) < 1e-9
    assert term
    return True


if __name__ == "__main__":
    p = B.load_prices(2024)
    print("matches BatteryEnv:", check_against_env(p))
    print(yardsticks())
