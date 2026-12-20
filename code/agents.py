"""Lean deep RL agents for Chapters 5 to 7 of 'Reinforcement Learning: Trial, Error, Reward' (PyTorch, CPU).

Each agent is written out in full, in the order the chapter teaches it, and trains on the vectorized
battery (vecbattery.VecDays: the same features and rewards as BatteryEnv(obs="features")).
Training draws random 2024 days; every agent is scored by its greedy (or mean) policy on all 366 days
of 2024 and all 273 days of 2025 Jan-Sep, each day starting empty, in undiscounted EUR.

Shared choices (stated in the text): rewards divided by REWARD_SCALE = 100 for training only;
gamma = 0.99; networks 6 -> 64 -> 64 -> outputs with ReLU; Adam; infeasible discrete actions
(charge when full, discharge when empty) are masked, since they act as hold anyway.

  train_dqn(seed, double=False, target=True, replay=True, ...)     Chapter 5
  train_reinforce(seed, baseline="none" | "hour_mean", ...)        Chapter 6
  train_a2c(seed, lam=0.95, ...)                                    Chapter 6
  train_ppo(seed, continuous=False, ...)                            Chapter 7
  train_sac(seed, ...)                                              Chapter 7
Each returns dict(model=..., curve=[(days_seen, profit_2024), ...], y2024=EUR, y2025=EUR, seconds=...).
"""
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import battery as B  # noqa: E402
import vecbattery as VB  # noqa: E402

torch.set_num_threads(1)
REWARD_SCALE = 100.0
GAMMA = 0.99
P24, P25 = B.load_prices(2024), B.load_prices(2025)
V24, V25 = VB.VecDays(P24), VB.VecDays(P25)


def mlp(n_out, n_in=6, width=64):
    return nn.Sequential(nn.Linear(n_in, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                         nn.Linear(width, n_out))


def n_weights(net):
    return sum(p.numel() for p in net.parameters())


def feasible_mask(soc):
    """0 for allowed actions, -1e9 for charge when full and discharge when empty."""
    m = np.zeros((len(soc), 3), np.float32)
    m[soc >= B.E_MAX - 1e-9, 0] = -1e9
    m[soc <= 1e-9, 2] = -1e9
    return m


def score_discrete(f, vd):
    """f(obs tensor) -> scores (n,3); greedy policy over all days of vd."""
    def act(o, h, soc):
        with torch.no_grad():
            s = f(torch.from_numpy(o)).numpy() + feasible_mask(soc)
        return VB.U[s.argmax(1)]
    return VB.run_policy(vd, act)[0]


def score_continuous(f, vd):
    """f(obs tensor) -> u in [-1, 1] (the deterministic action)."""
    def act(o, h, soc):
        with torch.no_grad():
            return f(torch.from_numpy(o)).numpy().reshape(-1)
    return VB.run_policy(vd, act)[0]


# ============================================================================ Chapter 5: DQN
def train_dqn(seed, double=False, target=True, replay=True, batches=300, n_env=64, batch_size=256,
              lr=1e-3, target_every=250, buffer=100_000, eval_every=25):
    """DQN with experience replay and a target network (Mnih et al., 2015), optional Double DQN target.

    target=False copies the online weights into the target net after every gradient step (no frozen target).
    replay=False keeps only the latest n_env transitions and trains on them (no replay memory).
    One gradient step per hour of n_env parallel days; epsilon falls from 1 to 0.05 over the first half.
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    q, qt = mlp(3), mlp(3)
    qt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    if not replay:
        buffer, batch_size = n_env, n_env
    if not target:
        target_every = 1
    S = np.zeros((buffer, 6), np.float32); S2 = np.zeros_like(S)
    A = np.zeros(buffer, np.int64); R = np.zeros(buffer, np.float32); D = np.zeros(buffer, np.float32)
    M2 = np.zeros((buffer, 3), np.float32)
    ptr = full = steps = 0
    curve = []
    for b in range(batches):
        eps = max(0.05, 1.0 - 0.95 * b / (0.5 * batches))
        days = rng.integers(V24.n_days, size=n_env)
        soc = np.zeros(n_env)
        o = V24.obs(days, 0, soc)
        for h in range(24):
            with torch.no_grad():
                qq = q(torch.from_numpy(o)).numpy() + feasible_mask(soc)
            a = qq.argmax(1)
            explore = rng.random(n_env) < eps
            a[explore] = rng.integers(3, size=explore.sum())
            r, soc2 = V24.step(days, h, soc, VB.U[a])
            o2 = V24.obs(days, min(h + 1, 23), soc2)
            idx = (ptr + np.arange(n_env)) % buffer
            S[idx], A[idx], R[idx], S2[idx] = o, a, r / REWARD_SCALE, o2
            D[idx], M2[idx] = float(h == 23), feasible_mask(soc2)
            ptr, full = (ptr + n_env) % buffer, min(full + n_env, buffer)
            o, soc = o2, soc2
            if full >= min(4 * batch_size, buffer):
                j = rng.integers(full, size=batch_size)
                s, s2, m2 = torch.from_numpy(S[j]), torch.from_numpy(S2[j]), torch.from_numpy(M2[j])
                with torch.no_grad():
                    q_next = qt(s2) + m2
                    if double:   # online net picks the action, target net values it
                        a_star = (q(s2) + m2).argmax(1, keepdim=True)
                        v_next = q_next.gather(1, a_star).squeeze(1)
                    else:
                        v_next = q_next.max(1).values
                    y = torch.from_numpy(R[j]) + GAMMA * (1 - torch.from_numpy(D[j])) * v_next
                q_sa = q(s).gather(1, torch.from_numpy(A[j])[:, None]).squeeze(1)
                loss = nn.functional.smooth_l1_loss(q_sa, y)
                opt.zero_grad(); loss.backward(); opt.step()
                steps += 1
                if steps % target_every == 0:
                    qt.load_state_dict(q.state_dict())
        if (b + 1) % eval_every == 0:
            curve.append(((b + 1) * n_env, score_discrete(q, V24)))
    return dict(model=q, curve=curve, y2024=score_discrete(q, V24), y2025=score_discrete(q, V25),
                seconds=time.time() - t0, grad_steps=steps)


def start_value_check(q, vd=V24):
    """Mean predicted max_a Q(s_0) in EUR against the mean discounted return the greedy policy earns."""
    days = np.arange(vd.n_days)
    soc = np.zeros(vd.n_days)
    G = np.zeros(vd.n_days)
    for h in range(24):
        with torch.no_grad():
            qq = q(torch.from_numpy(vd.obs(days, h, soc))).numpy() + feasible_mask(soc)
        if h == 0:
            pred = qq.max(1) * REWARD_SCALE
        r, soc = vd.step(days, h, soc, VB.U[qq.argmax(1)])
        G += GAMMA ** h * r
    return float(pred.mean()), float(G.mean())


# ============================================================================ Chapter 6: policy gradients
def start_levels(n_env, rng, start):
    """Charge level at 00:00 for training episodes: 'empty' (as in evaluation) or 'random' (0, 5 or 10 MWh,
    exploring starts: the agent meets stored energy even before it has learned to buy any)."""
    if start == "random":
        return rng.integers(B.N_SOC, size=n_env) * B.STEP
    return np.zeros(n_env)


def clock_actions(h, n):
    """The clock rule of section 1.5 as discrete actions: charge 12-13, discharge 18-19, else hold."""
    return np.full(n, 0 if h in (12, 13) else (2 if h in (18, 19) else 1))


def imitate_clock(pi_net, rng, steps=300, n_env=64, lr=1e-3, target_prob=0.8):
    """Supervised warm start: fit the policy to the clock rule's actions on random 2024 days, with soft labels
    (target_prob on the rule's action, the rest spread over the others) so some exploration remains."""
    opt = torch.optim.Adam(pi_net.parameters(), lr=lr)
    for _ in range(steps):
        days = rng.integers(V24.n_days, size=n_env)
        soc = np.zeros(n_env)
        O, Y = [], []
        for h in range(24):
            a = clock_actions(h, n_env)
            O.append(V24.obs(days, h, soc)); Y.append(a)
            _, soc = V24.step(days, h, soc, VB.U[a])
        O = torch.from_numpy(np.concatenate(O)); Y = np.concatenate(Y)
        target = np.full((len(Y), 3), (1 - target_prob) / 2, np.float32)
        target[np.arange(len(Y)), Y] = target_prob
        loss = -(torch.from_numpy(target) * torch.log_softmax(pi_net(O), 1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return pi_net


def rollout_discrete(pi_net, n_env, rng, vd=V24, days=None, start="empty"):
    """Sample n_env days with the stochastic policy. Returns obs (24,n,6), actions, masks, rewards (EUR)."""
    days = rng.integers(vd.n_days, size=n_env) if days is None else days
    soc = start_levels(n_env, rng, start)
    O, A, M, R = [], [], [], []
    for h in range(24):
        o = vd.obs(days, h, soc)
        m = feasible_mask(soc)
        with torch.no_grad():
            logits = pi_net(torch.from_numpy(o)) + torch.from_numpy(m)
            a = torch.distributions.Categorical(logits=logits).sample().numpy()
        r, soc = vd.step(days, h, soc, VB.U[a])
        O.append(o); A.append(a); M.append(m); R.append(r)
    return np.array(O), np.array(A), np.array(M), np.array(R)


def returns_to_go(R, gamma=GAMMA):
    G = np.zeros_like(R)
    run = np.zeros(R.shape[1])
    for t in range(R.shape[0] - 1, -1, -1):
        run = R[t] + gamma * run
        G[t] = run
    return G


def train_reinforce(seed, baseline="none", updates=400, n_env=64, lr=1e-3, ent=0.01, eval_every=25, normalize=False,
                    start="empty", warm=False):
    """REINFORCE (Williams, 1992). baseline 'hour_mean' subtracts the batch's mean return-to-go at each hour."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pi = mlp(3)
    if warm:
        imitate_clock(pi, rng)
    opt = torch.optim.Adam(pi.parameters(), lr=lr)
    curve, hold = [(0, score_discrete(pi, V24))], []
    for k in range(updates):
        O, A, M, R = rollout_discrete(pi, n_env, rng, start=start)
        hold.append(float((A == 1).mean()))
        G = returns_to_go(R / REWARD_SCALE)
        W = G - G.mean(1, keepdims=True) if baseline == "hour_mean" else G
        if normalize:
            W = W / (W.std() + 1e-8)
        logits = pi(torch.from_numpy(O.reshape(-1, 6))) + torch.from_numpy(M.reshape(-1, 3))
        dist = torch.distributions.Categorical(logits=logits)
        logp = dist.log_prob(torch.from_numpy(A.reshape(-1)))
        loss = -(torch.from_numpy(W.reshape(-1).astype(np.float32)) * logp).mean() - ent * dist.entropy().mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if (k + 1) % eval_every == 0:
            curve.append(((k + 1) * n_env, score_discrete(pi, V24)))
    return dict(model=pi, curve=curve, y2024=score_discrete(pi, V24), y2025=score_discrete(pi, V25),
                seconds=time.time() - t0, hold_share=hold)


def gae(R, V, gamma=GAMMA, lam=0.95):
    """R (T,n) rewards, V (T+1,n) values with V[T] = 0. Returns advantages (T,n) and TD errors."""
    delta = R + gamma * V[1:] - V[:-1]
    adv = np.zeros_like(R)
    run = np.zeros(R.shape[1])
    for t in range(R.shape[0] - 1, -1, -1):
        run = delta[t] + gamma * lam * run
        adv[t] = run
    return adv, delta


def fit_critic(pi, v, rng, batches, n_env, lr, start="empty"):
    """Policy evaluation before any policy step: regress v(s) on Monte Carlo returns of the current policy."""
    opt = torch.optim.Adam(v.parameters(), lr=lr)
    for _ in range(batches):
        O, A, M, R = rollout_discrete(pi, n_env, rng, start=start)
        G = torch.from_numpy(returns_to_go(R / REWARD_SCALE).reshape(-1).astype(np.float32))
        loss = ((v(torch.from_numpy(O.reshape(-1, 6))).squeeze(1) - G) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()


def train_a2c(seed, lam=0.95, updates=400, n_env=64, lr=1e-3, ent=0.01, vf_coef=0.5, eval_every=25, normalize=False,
              start="empty", warm=False, critic_warmup=0):
    """Advantage actor-critic with GAE: one gradient step per batch of n_env sampled days."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pi, v = mlp(3), mlp(1)
    if warm:
        imitate_clock(pi, rng)
    if critic_warmup:
        fit_critic(pi, v, rng, critic_warmup, n_env, lr, start)
    opt = torch.optim.Adam(list(pi.parameters()) + list(v.parameters()), lr=lr)
    curve, hold = [(0, score_discrete(pi, V24))], []
    for k in range(updates):
        O, A, M, R = rollout_discrete(pi, n_env, rng, start=start)
        hold.append(float((A == 1).mean()))
        o = torch.from_numpy(O.reshape(-1, 6))
        with torch.no_grad():
            Vt = v(o).numpy().reshape(24, n_env)
        Vfull = np.vstack([Vt, np.zeros((1, n_env))])
        adv, _ = gae(R / REWARD_SCALE, Vfull, lam=lam)
        ret = adv + Vt
        if normalize:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        logits = pi(o) + torch.from_numpy(M.reshape(-1, 3))
        dist = torch.distributions.Categorical(logits=logits)
        logp = dist.log_prob(torch.from_numpy(A.reshape(-1)))
        a_t = torch.from_numpy(adv.reshape(-1).astype(np.float32))
        loss = (-(a_t * logp).mean() - ent * dist.entropy().mean()
                + vf_coef * ((v(o).squeeze(1) - torch.from_numpy(ret.reshape(-1).astype(np.float32))) ** 2).mean())
        opt.zero_grad(); loss.backward(); opt.step()
        if (k + 1) % eval_every == 0:
            curve.append(((k + 1) * n_env, score_discrete(pi, V24)))
    return dict(model=pi, critic=v, curve=curve, y2024=score_discrete(pi, V24), y2025=score_discrete(pi, V25),
                seconds=time.time() - t0, hold_share=hold)


# ============================================================================ Chapter 7: PPO and SAC
class GaussianPolicy(nn.Module):
    """Continuous actions: u ~ Normal(mean(s), std), state-independent log std; the env clips u to [-1, 1]."""

    def __init__(self):
        super().__init__()
        self.mu = mlp(1)
        self.log_std = nn.Parameter(torch.full((1,), -0.5))

    def dist(self, o):
        return torch.distributions.Normal(self.mu(o), self.log_std.exp())

    def forward(self, o):          # deterministic action for scoring
        return torch.clamp(self.mu(o), -1.0, 1.0)


def train_ppo(seed, continuous=False, iters=120, n_env=64, epochs=4, minibatch=256, lr=1e-3, clip=0.2,
              lam=0.95, ent=0.01, vf_coef=0.5, eval_every=10, record_ratio=False, start="empty",
              warm=False):
    """PPO with the clipped surrogate objective (Schulman et al., 2017), GAE and an entropy bonus.

    Each iteration samples n_env days (n_env x 24 steps), then runs `epochs` passes of minibatch updates.
    record_ratio=True keeps the share of clipped samples and the mean |ratio - 1| per iteration.
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pi = GaussianPolicy() if continuous else mlp(3)
    if warm and not continuous:
        imitate_clock(pi, rng)
    v = mlp(1)
    opt = torch.optim.Adam(list(pi.parameters()) + list(v.parameters()), lr=lr)
    f = score_continuous if continuous else score_discrete
    curve, ratio_log = [(0, f(pi, V24))], []
    for k in range(iters):
        days = rng.integers(V24.n_days, size=n_env)
        soc = start_levels(n_env, rng, start)
        O, A, M, R, LP = [], [], [], [], []
        for h in range(24):
            o = V24.obs(days, h, soc)
            m = feasible_mask(soc)
            with torch.no_grad():
                if continuous:
                    d = pi.dist(torch.from_numpy(o))
                    a = d.sample()
                    lp = d.log_prob(a).sum(1)
                    a = a.numpy()
                    u = a.reshape(-1)
                else:
                    d = torch.distributions.Categorical(logits=pi(torch.from_numpy(o)) + torch.from_numpy(m))
                    a = d.sample()
                    lp = d.log_prob(a)
                    a = a.numpy()
                    u = VB.U[a]
            r, soc = V24.step(days, h, soc, u)
            O.append(o); A.append(a); M.append(m); R.append(r); LP.append(lp.numpy())
        O = np.array(O); R = np.array(R) / REWARD_SCALE
        o_all = torch.from_numpy(O.reshape(-1, 6))
        with torch.no_grad():
            Vt = v(o_all).numpy().reshape(24, n_env)
        adv, _ = gae(R, np.vstack([Vt, np.zeros((1, n_env))]), lam=lam)
        ret = torch.from_numpy((adv + Vt).reshape(-1).astype(np.float32))
        adv = adv.reshape(-1)
        adv = torch.from_numpy(((adv - adv.mean()) / (adv.std() + 1e-8)).astype(np.float32))
        a_all = torch.from_numpy(np.array(A).reshape(len(adv), -1) if continuous else np.array(A).reshape(-1))
        m_all = torch.from_numpy(np.array(M).reshape(-1, 3))
        lp_old = torch.from_numpy(np.array(LP).reshape(-1))
        n = len(adv)
        clipped_share, dev = [], []
        for _ in range(epochs):
            perm = rng.permutation(n)
            for i in range(0, n, minibatch):
                j = torch.from_numpy(perm[i:i + minibatch])
                if continuous:
                    d = pi.dist(o_all[j])
                    lp = d.log_prob(a_all[j].float()).sum(1)
                else:
                    d = torch.distributions.Categorical(logits=pi(o_all[j]) + m_all[j])
                    lp = d.log_prob(a_all[j])
                ratio = torch.exp(lp - lp_old[j])
                surr = torch.min(ratio * adv[j], torch.clamp(ratio, 1 - clip, 1 + clip) * adv[j])
                loss = (-surr.mean() - ent * d.entropy().sum(-1).mean() if continuous else
                        -surr.mean() - ent * d.entropy().mean())
                loss = loss + vf_coef * ((v(o_all[j]).squeeze(1) - ret[j]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                if record_ratio:
                    with torch.no_grad():
                        clipped_share.append(float(((ratio - 1).abs() > clip).float().mean()))
                        dev.append(float((ratio - 1).abs().mean()))
        if record_ratio:
            ratio_log.append((float(np.mean(clipped_share)), float(np.mean(dev))))
        if (k + 1) % eval_every == 0:
            f = score_continuous if continuous else score_discrete
            curve.append(((k + 1) * n_env, f(pi, V24)))
    f = score_continuous if continuous else score_discrete
    return dict(model=pi, critic=v, curve=curve, y2024=f(pi, V24), y2025=f(pi, V25),
                seconds=time.time() - t0, ratio_log=ratio_log)


class SquashedActor(nn.Module):
    """SAC actor: u = tanh(z), z ~ Normal(mu(s), sigma(s)); log-prob corrected for the tanh."""

    def __init__(self):
        super().__init__()
        self.body = mlp(2)

    def sample(self, o):
        mu, log_std = self.body(o).chunk(2, dim=1)
        std = log_std.clamp(-5, 2).exp()
        d = torch.distributions.Normal(mu, std)
        z = d.rsample()
        u = torch.tanh(z)
        logp = (d.log_prob(z) - torch.log(1 - u.pow(2) + 1e-6)).sum(1)
        return u, logp

    def forward(self, o):          # deterministic action for scoring
        return torch.tanh(self.body(o).chunk(2, dim=1)[0])


def train_sac(seed, batches=150, n_env=32, batch_size=256, lr=1e-3, tau=0.005, buffer=100_000,
              eval_every=15, warmup_batches=5):
    """Soft actor-critic (Haarnoja et al., 2018): twin critics, target critics, automatic entropy weight.

    One gradient step per hour of n_env parallel days; the target entropy is -1 (one action dimension).
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    actor = SquashedActor()
    q1, q2 = mlp(1, n_in=7), mlp(1, n_in=7)
    t1, t2 = mlp(1, n_in=7), mlp(1, n_in=7)
    t1.load_state_dict(q1.state_dict()); t2.load_state_dict(q2.state_dict())
    log_alpha = torch.zeros(1, requires_grad=True)
    oa = torch.optim.Adam(actor.parameters(), lr=lr)
    oq = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=lr)
    oal = torch.optim.Adam([log_alpha], lr=lr)
    S = np.zeros((buffer, 6), np.float32); S2 = np.zeros_like(S)
    A = np.zeros((buffer, 1), np.float32); R = np.zeros(buffer, np.float32); D = np.zeros(buffer, np.float32)
    ptr = full = 0
    curve, alphas = [], []
    for b in range(batches):
        days = rng.integers(V24.n_days, size=n_env)
        soc = np.zeros(n_env)
        o = V24.obs(days, 0, soc)
        for h in range(24):
            if b < warmup_batches:
                u = rng.uniform(-1, 1, size=(n_env, 1)).astype(np.float32)
            else:
                with torch.no_grad():
                    u = actor.sample(torch.from_numpy(o))[0].numpy()
            r, soc = V24.step(days, h, soc, u.reshape(-1))
            o2 = V24.obs(days, min(h + 1, 23), soc)
            idx = (ptr + np.arange(n_env)) % buffer
            S[idx], A[idx], R[idx], S2[idx], D[idx] = o, u, r / REWARD_SCALE, o2, float(h == 23)
            ptr, full = (ptr + n_env) % buffer, min(full + n_env, buffer)
            o = o2
            if full >= 4 * batch_size:
                j = rng.integers(full, size=batch_size)
                s, a, s2 = torch.from_numpy(S[j]), torch.from_numpy(A[j]), torch.from_numpy(S2[j])
                rr, dd = torch.from_numpy(R[j]), torch.from_numpy(D[j])
                alpha = log_alpha.exp().detach()
                with torch.no_grad():
                    a2, lp2 = actor.sample(s2)
                    sa2 = torch.cat([s2, a2], 1)
                    q_next = torch.min(t1(sa2), t2(sa2)).squeeze(1) - alpha * lp2
                    y = rr + GAMMA * (1 - dd) * q_next
                sa = torch.cat([s, a], 1)
                lq = ((q1(sa).squeeze(1) - y) ** 2).mean() + ((q2(sa).squeeze(1) - y) ** 2).mean()
                oq.zero_grad(); lq.backward(); oq.step()
                an, lp = actor.sample(s)
                san = torch.cat([s, an], 1)
                la = (alpha * lp - torch.min(q1(san), q2(san)).squeeze(1)).mean()
                oa.zero_grad(); la.backward(); oa.step()
                lal = -(log_alpha * (lp.detach() - 1.0)).mean()     # target entropy = -1
                oal.zero_grad(); lal.backward(); oal.step()
                with torch.no_grad():
                    for net, tgt in ((q1, t1), (q2, t2)):
                        for p_, pt in zip(net.parameters(), tgt.parameters()):
                            pt.mul_(1 - tau).add_(tau * p_)
        alphas.append(float(log_alpha.exp().detach()))
        if (b + 1) % eval_every == 0:
            curve.append(((b + 1) * n_env, score_continuous(actor, V24)))
    return dict(model=actor, curve=curve, y2024=score_continuous(actor, V24), y2025=score_continuous(actor, V25),
                seconds=time.time() - t0, alphas=alphas)


def run_many(jobs, processes=2):
    """Run [(fn_name, kwargs), ...] in a process pool (one torch thread each). Returns the result dicts
    without the networks (only numbers), in order."""
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    with ctx.Pool(processes) as pool:
        return pool.map(_job, jobs)


def _job(job):
    name, kw = job
    out = globals()[name](**kw)
    extra = {}
    if name == "train_dqn":
        extra["start_check"] = start_value_check(out["model"])
    return {k: v for k, v in out.items() if k not in ("model", "critic")} | extra
