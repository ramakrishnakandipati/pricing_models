"""GPU contextual bandits over discrete price tiers: LinUCB, Linear Thompson Sampling, Neural-Linear TS.

All posterior state (A_a, A_a^-1, b_a) lives in torch tensors on the active device (CUDA, CPU fallback).
Rewards passed to `update` are *normalised* net margins (margin / room rack rate) so a single
alpha / v works across room types; returned dollar quantities are de-normalised.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import nn

from .features import ROOM_TYPES, base_rates, encode, feature_dim, load_config, tiers
from .gpu_utils import amp_autocast, get_device, spd_inverse


@dataclass
class Decision:
    arm: np.ndarray            # (n,)   chosen tier index
    price: np.ndarray          # (n,)   guardrail-clipped dollar rate
    propensity: np.ndarray     # (n,)   pi_t(a_t | x_t) of the chosen arm (incl. epsilon mix)
    explored: np.ndarray       # (n,)   chosen arm != greedy posterior-mean arm
    mean: np.ndarray           # (n,K)  posterior-mean margin ($)
    score: np.ndarray          # (n,K)  UCB / sampled score ($)
    std: np.ndarray            # (n,K)  exploration width used in the score ($): alpha*sd (UCB) or v*sd (TS)
    valid: np.ndarray          # (n,K)  guardrail mask
    conversion: np.ndarray     # (n,)   expected booking probability at the chosen arm
    expected_margin: np.ndarray  # (n,) expected net margin ($) at the chosen arm
    chosen_score: np.ndarray   # (n,)   score ($) of the chosen arm
    base_rate: np.ndarray = field(default_factory=lambda: np.zeros(0))
    probs: np.ndarray = field(default_factory=lambda: np.zeros(0))   # (n,K) full action distribution pi(.|x)


class BasePolicy:
    name = "base"

    def __init__(self, cfg: dict | None = None, device: torch.device | None = None, seed: int = 0):
        self.cfg = cfg or load_config()
        self.device = device or get_device(self.cfg["device"]["prefer"])
        self.dtype = getattr(torch, self.cfg["device"]["bandit_dtype"])
        self.mult, self.labels = tiers(self.cfg)
        self.K = len(self.mult)
        self.epsilon = float(self.cfg["bandit"]["epsilon_max"])
        self.epsilon_max = float(self.cfg["bandit"]["epsilon_max"])
        self.guardrails = {r: (self.cfg["rooms"][r]["floor"], self.cfg["rooms"][r]["ceiling"]) for r in ROOM_TYPES}
        self.n_updates = 0
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)

    # ------------------------------------------------------------------ guardrails
    def set_guardrails(self, room: str, floor: float, ceiling: float) -> None:
        if floor >= ceiling:
            raise ValueError("floor must be below ceiling")
        self.guardrails[room] = (float(floor), float(ceiling))

    def set_epsilon(self, eps: float) -> None:
        self.epsilon = float(min(max(eps, 0.0), self.epsilon_max))  # hard cap on exploration traffic

    def _bounds(self, df: pd.DataFrame):
        lo = df["room_type"].map({r: g[0] for r, g in self.guardrails.items()}).to_numpy(float)
        hi = df["room_type"].map({r: g[1] for r, g in self.guardrails.items()}).to_numpy(float)
        return lo, hi

    def _prices_and_mask(self, df: pd.DataFrame):
        base = base_rates(df, self.cfg)
        raw = base[:, None] * (1.0 + self.mult[None, :])
        lo, hi = self._bounds(df)
        valid = (raw >= lo[:, None] - 1e-9) & (raw <= hi[:, None] + 1e-9)
        none = ~valid.any(axis=1)                      # nothing feasible -> allow all, prices get clipped
        valid[none] = True
        return base, np.clip(raw, lo[:, None], hi[:, None]), valid

    # ------------------------------------------------------------------ interface
    def select(self, df: pd.DataFrame) -> Decision:  # pragma: no cover - abstract
        raise NotImplementedError

    def update(self, df: pd.DataFrame, arms, rewards, booked=None, weight: float = 1.0) -> None:
        raise NotImplementedError

    def state_dict(self) -> dict:
        return {"n_updates": self.n_updates, "guardrails": self.guardrails, "epsilon": self.epsilon}

    def load_state_dict(self, sd: dict) -> None:
        self.n_updates = sd["n_updates"]
        self.guardrails = sd["guardrails"]
        self.epsilon = sd["epsilon"]

    def _finish(self, df, base, prices, valid, mean, score, std, conv, greedy, pi_base) -> Decision:
        """Epsilon-mixing, propensity logging, and conversion to numpy decisions."""
        n, K = mean.shape
        validt = torch.as_tensor(valid, device=self.device)
        base_arm = score.masked_fill(~validt, -1e30).argmax(1) if pi_base is None else pi_base[1]
        pib = pi_base[0] if pi_base is not None else torch.nn.functional.one_hot(base_arm, K).to(self.dtype)
        nvalid = validt.sum(1).to(self.dtype)
        uniform = validt.to(self.dtype) / nvalid[:, None]
        pi = (1.0 - self.epsilon) * pib + self.epsilon * uniform
        explore = torch.rand(n, device=self.device, generator=self.gen) < self.epsilon
        rand_arm = torch.multinomial(uniform, 1, generator=self.gen).squeeze(1)
        arm = torch.where(explore, rand_arm, base_arm)
        idx = torch.arange(n, device=self.device)
        arm_np = arm.cpu().numpy()
        base_t = torch.as_tensor(base, device=self.device, dtype=self.dtype)[:, None]
        to_usd = lambda t: (t * base_t).cpu().numpy()  # noqa: E731
        mean_usd, score_usd, std_usd = to_usd(mean), to_usd(score), to_usd(std)
        r = np.arange(n)
        return Decision(arm=arm_np, price=prices[r, arm_np], propensity=pi[idx, arm].cpu().numpy(),
                        explored=(arm != greedy).cpu().numpy(), mean=mean_usd, score=score_usd, std=std_usd,
                        valid=valid, conversion=np.clip(conv[idx, arm].cpu().numpy(), 0.0, 1.0),
                        expected_margin=mean_usd[r, arm_np], chosen_score=score_usd[r, arm_np], base_rate=base, probs=pi.cpu().numpy())


class StaticPolicy(BasePolicy):
    """Historical RMS baseline: always the rack rate (tier with 0% change)."""
    name = "static"

    def __init__(self, *a, tier: int | None = None, **kw):
        super().__init__(*a, **kw)
        self.tier = int(np.argmin(np.abs(self.mult))) if tier is None else tier

    def select(self, df):
        n = len(df)
        base, prices, valid = self._prices_and_mask(df)
        arm = np.full(n, self.tier)
        z = np.zeros((n, self.K))
        return Decision(arm=arm, price=prices[np.arange(n), arm], propensity=np.ones(n), explored=np.zeros(n, bool),
                        mean=z, score=z, std=z, valid=valid, conversion=np.zeros(n), expected_margin=np.zeros(n),
                        chosen_score=np.zeros(n), base_rate=base, probs=np.eye(self.K)[arm])

    def update(self, *a, **k):
        self.n_updates += 1


class UniformRandomPolicy(StaticPolicy):
    """Uniform over guardrail-valid tiers: a clean logging policy for off-policy evaluation."""
    name = "uniform"

    def select(self, df):
        n = len(df)
        base, prices, valid = self._prices_and_mask(df)
        probs = valid / valid.sum(1, keepdims=True)
        if not hasattr(self, '_rng'):
            self._rng = np.random.default_rng(12345)
        rng = self._rng
        arm = np.array([rng.choice(self.K, p=pr) for pr in probs])
        z = np.zeros((n, self.K))
        r = np.arange(n)
        return Decision(arm=arm, price=prices[r, arm], propensity=probs[r, arm], explored=np.ones(n, bool), mean=z,
                        score=z, std=z, valid=valid, conversion=np.zeros(n), expected_margin=np.zeros(n),
                        chosen_score=np.zeros(n), base_rate=base, probs=probs)

    def update(self, *a, **k):
        self.n_updates += 1


class _LinearBase(BasePolicy):
    """Per-arm Bayesian ridge: A_a = lam I + sum w x x^T, b_a = sum w x r. Posterior N(A^-1 b, sigma^2 A^-1)."""
    mode = "ucb"

    def __init__(self, d: int | None = None, cfg=None, device=None, seed: int = 0):
        super().__init__(cfg, device, seed)
        self.d = d or feature_dim()
        self._init_state()

    def _init_state(self):
        lam = float(self.cfg["bandit"]["ridge_lambda"])
        eye = torch.eye(self.d, device=self.device, dtype=self.dtype)
        self.A = (lam * eye).repeat(self.K, 1, 1)
        self.A_inv = (eye / lam).repeat(self.K, 1, 1)
        self.b = torch.zeros(self.K, self.d, device=self.device, dtype=self.dtype)
        self.bc = torch.zeros(self.K, self.d, device=self.device, dtype=self.dtype)   # conversion head
        self.counts = torch.zeros(self.K, device=self.device)

    def _features(self, df: pd.DataFrame) -> torch.Tensor:
        return torch.as_tensor(encode(df), device=self.device, dtype=self.dtype)

    @property
    def theta(self) -> torch.Tensor:
        return torch.einsum("kde,ke->kd", self.A_inv, self.b)

    def _posterior(self, X: torch.Tensor):
        theta = self.theta
        mean = X @ theta.T                                             # (n,K)
        XA = torch.einsum("nd,kde->kne", X, self.A_inv)                # batched over arms: one bmm
        var = (XA * X[None]).sum(-1).T.clamp_min(1e-12)                # (n,K) x^T A^-1 x
        conv = X @ torch.einsum("kde,ke->kd", self.A_inv, self.bc).T
        return mean, var, conv

    def select(self, df: pd.DataFrame) -> Decision:
        X = self._features(df)
        n = X.shape[0]
        base, prices, valid = self._prices_and_mask(df)
        validt = torch.as_tensor(valid, device=self.device)
        mean, var, conv = self._posterior(X)
        std = var.sqrt()
        neg = -1e30
        greedy = mean.masked_fill(~validt, neg).argmax(1)
        if self.mode == "ucb":
            score = mean + self.alpha * std
            pi_base = None
        else:
            score, pi_base = self._ts_scores(X, validt, mean, var)
        return self._finish(df, base, prices, valid, mean, score, std * (self.alpha if self.mode == "ucb" else self.v),
                            conv, greedy, pi_base)

    def _ts_scores(self, X, validt, mean, var):
        """Draw theta~N(theta_hat, v^2 A^-1) via Cholesky; propensities from M Monte-Carlo draws."""
        n, K, d = X.shape[0], self.K, self.d
        M = int(self.cfg["bandit"]["ts_mc_samples"])
        L = torch.linalg.cholesky(self.A_inv + 1e-7 * torch.eye(d, device=self.device, dtype=self.dtype))  # (K,d,d)
        z = torch.randn(M, K, d, device=self.device, dtype=self.dtype, generator=self.gen)
        dtheta = self.v * torch.einsum("kde,mke->mkd", L, z)                       # (M,K,d) shared across sessions
        samples = torch.einsum("nd,mkd->mnk", X, self.theta[None] + dtheta)        # (M,n,K) sampled margins
        masked = samples.masked_fill(~validt[None], -1e30)
        wins = torch.nn.functional.one_hot(masked.argmax(-1), K).to(self.dtype).mean(0)  # (n,K) MC propensity
        pick = torch.randint(0, M, (n,), device=self.device, generator=self.gen)
        score = samples[pick, torch.arange(n, device=self.device)]                 # the draw actually acted on
        arm = score.masked_fill(~validt, -1e30).argmax(1)
        # propensity of the acted-on arm = MC win frequency (floored so IPS weights stay finite)
        wins = (wins * validt).clamp_min(1.0 / (4 * M))
        wins = wins / wins.sum(1, keepdim=True)
        return score, (wins, arm)

    # ----------------------------------------------------------------- learning
    def update(self, df: pd.DataFrame, arms, rewards, booked=None, weight: float = 1.0) -> None:
        X = self._features(df)
        self._update_features(X, arms, rewards, booked, weight)

    def _update_features(self, X, arms, rewards, booked=None, weight: float = 1.0):
        arms_t = torch.as_tensor(np.asarray(arms), device=self.device, dtype=torch.long)
        r = torch.as_tensor(np.asarray(rewards), device=self.device, dtype=self.dtype)
        bk = None if booked is None else torch.as_tensor(np.asarray(booked), device=self.device, dtype=self.dtype)
        for a in torch.unique(arms_t).tolist():
            m = arms_t == a
            Xa = X[m]
            if Xa.shape[0] == 1:                                    # Sherman-Morrison rank-1 update
                x = Xa[0]
                Ax = self.A_inv[a] @ x
                self.A_inv[a] -= weight * torch.outer(Ax, Ax) / (1.0 + weight * (x @ Ax))
                self.A_inv[a] = 0.5 * (self.A_inv[a] + self.A_inv[a].T)
                self.A[a] += weight * torch.outer(x, x)
            else:                                                   # batch ridge update + Cholesky inverse
                self.A[a] += weight * Xa.T @ Xa
                self.A_inv[a] = spd_inverse(self.A[a])
            self.b[a] += weight * Xa.T @ r[m]
            if bk is not None:
                self.bc[a] += weight * Xa.T @ bk[m]
            self.counts[a] += weight * Xa.shape[0]
        self.n_updates += int(X.shape[0])

    def correct(self, df: pd.DataFrame, arms, delta) -> None:
        """Delayed-feedback correction (e.g. a later cancellation): shift the response vector by the reward
        delta without counting the observation twice (A is unchanged)."""
        X = self._features(df)
        d = torch.as_tensor(np.asarray(delta), device=self.device, dtype=self.dtype)
        for i, a in enumerate(np.asarray(arms).tolist()):
            self.b[a] += d[i] * X[i]

    def state_dict(self) -> dict:
        sd = super().state_dict()
        sd.update(A=self.A.cpu(), A_inv=self.A_inv.cpu(), b=self.b.cpu(), bc=self.bc.cpu(), counts=self.counts.cpu())
        return sd

    def load_state_dict(self, sd: dict) -> None:
        super().load_state_dict(sd)
        for k in ("A", "A_inv", "b", "bc", "counts"):
            setattr(self, k, sd[k].to(self.device, self.dtype if k != "counts" else torch.float32))

    def weights(self) -> np.ndarray:
        """theta_hat (K,d) for the heatmaps."""
        return self.theta.cpu().numpy()


class GPULinUCB(_LinearBase):
    name = "linucb"
    mode = "ucb"

    def __init__(self, alpha: float | None = None, **kw):
        super().__init__(**kw)
        self.alpha = float(alpha if alpha is not None else self.cfg["bandit"]["alpha"])


class GPUContextualTS(_LinearBase):
    name = "thompson"
    mode = "ts"

    def __init__(self, v: float | None = None, **kw):
        super().__init__(**kw)
        self.v = float(v if v is not None else self.cfg["bandit"]["v"])
        self.alpha = self.v


class _Encoder(nn.Module):
    def __init__(self, d_in: int, hidden: list[int], emb: int, K: int):
        super().__init__()
        layers, prev = [], d_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers += [nn.Linear(prev, emb), nn.Tanh()]
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(emb, K)
        self.skip = nn.Linear(d_in, K, bias=False)

    def forward(self, x):
        return self.head(self.body(x)) + self.skip(x)


class GPUNeuralLinearTS(GPUContextualTS):
    """MLP encoder phi(x) trained on GPU; exact Bayesian linear regression on [phi(x), x] per arm."""
    name = "neural_ts"

    def __init__(self, v: float | None = None, cfg=None, device=None, seed: int = 0):
        cfg = cfg or load_config()
        self.ncfg = cfg["bandit"]["neural"]
        d_in = feature_dim()
        super().__init__(v=v, d=self.ncfg["embedding_dim"] + d_in + 1, cfg=cfg, device=device, seed=seed)
        torch.manual_seed(seed)
        self.net = _Encoder(d_in, list(self.ncfg["hidden"]), self.ncfg["embedding_dim"], self.K).to(self.device)
        self.buf_X, self.buf_a, self.buf_r, self.buf_b, self.buf_w = [], [], [], [], []
        self._since_train = 0
        self.trained = False

    def _features(self, df):
        x = torch.as_tensor(encode(df), device=self.device, dtype=self.dtype)
        return self._phi(x)

    @torch.no_grad()
    def _phi(self, x):
        self.net.eval()
        with amp_autocast():
            emb = self.net.body(x)
        emb = emb.to(self.dtype)
        return torch.cat([emb, x, torch.ones(x.shape[0], 1, device=self.device, dtype=self.dtype)], dim=1)

    def update(self, df, arms, rewards, booked=None, weight: float = 1.0):
        x = torch.as_tensor(encode(df), device=self.device, dtype=self.dtype)
        self.buf_X.append(x)
        self.buf_a.append(torch.as_tensor(np.asarray(arms), device=self.device, dtype=torch.long))
        self.buf_r.append(torch.as_tensor(np.asarray(rewards), device=self.device, dtype=self.dtype))
        self.buf_b.append(torch.as_tensor(np.zeros(len(df)) if booked is None else np.asarray(booked),
                                          device=self.device, dtype=self.dtype))
        self.buf_w.append(torch.full((len(df),), float(weight), device=self.device, dtype=self.dtype))
        self._since_train += len(df)
        self._update_features(self._phi(x), arms, rewards, booked, weight)
        n_buf = sum(len(t) for t in self.buf_r)
        if self._since_train >= int(self.ncfg["retrain_every"]) and n_buf >= 200:
            self.retrain()

    def retrain(self):
        """Fit encoder on the replay buffer, then rebuild every arm's exact posterior from scratch
        (the old statistics were computed on the previous embedding and are stale)."""
        X, a, r, bk, w = (torch.cat(t) for t in (self.buf_X, self.buf_a, self.buf_r, self.buf_b, self.buf_w))
        cap = int(self.ncfg["buffer"])
        if len(r) > cap:
            X, a, r, bk, w = X[-cap:], a[-cap:], r[-cap:], bk[-cap:], w[-cap:]
            self.buf_X, self.buf_a, self.buf_r, self.buf_b, self.buf_w = [X], [a], [r], [bk], [w]
        opt = torch.optim.Adam(self.net.parameters(), lr=float(self.ncfg["lr"]), weight_decay=1e-3)
        self.net.train()
        n = len(r)
        for _ in range(int(self.ncfg["epochs"])):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, 256):
                idx = perm[i:i + 256]
                with amp_autocast():
                    pred = self.net(X[idx]).gather(1, a[idx][:, None]).squeeze(1)
                loss = (w[idx].float() * (pred.float() - r[idx].float()) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        self.trained, self._since_train = True, 0
        n_upd = self.n_updates
        self._init_state()
        Phi = self._phi(X)
        for k in range(self.K):
            m = a == k
            if m.any():
                Pw = Phi[m] * w[m][:, None]
                self.A[k] += Pw.T @ Phi[m]
                self.b[k] += Pw.T @ r[m]
                self.bc[k] += Pw.T @ bk[m]
                self.counts[k] = float(w[m].sum())
        self.A_inv = spd_inverse(self.A)
        self.n_updates = n_upd

    def state_dict(self):
        sd = super().state_dict()
        sd["net"] = {k: v.cpu() for k, v in self.net.state_dict().items()}
        sd["trained"] = self.trained
        return sd

    def load_state_dict(self, sd):
        super().load_state_dict(sd)
        self.net.load_state_dict(sd["net"])
        self.trained = sd.get("trained", True)


POLICIES = {"uniform": UniformRandomPolicy, "linucb": GPULinUCB, "thompson": GPUContextualTS, "neural_ts": GPUNeuralLinearTS, "static": StaticPolicy}


def make_policy(name: str, cfg: dict | None = None, seed: int = 0, **kw) -> BasePolicy:
    if name not in POLICIES:
        raise ValueError(f"unknown algorithm {name!r}; choose one of {sorted(POLICIES)}")
    return POLICIES[name](cfg=cfg, seed=seed, **kw)


def warm_start(policy: BasePolicy, hist: pd.DataFrame, cfg: dict | None = None) -> None:
    """Weakly seed the posterior from narrow-band logs (down-weighted so exploration stays alive)."""
    from .reward_engine import reward_scale
    cfg = cfg or policy.cfg
    if isinstance(policy, StaticPolicy):
        return
    w = float(cfg["bandit"]["warm_start_weight"])
    arms = np.abs((hist["price"].to_numpy() / base_rates(hist, cfg) - 1.0)[:, None] - policy.mult[None, :]).argmin(1)
    rew = hist["net_margin"].to_numpy() / reward_scale(hist["room_type"], cfg)
    for i in range(0, len(hist), 2000):
        s = slice(i, i + 2000)
        policy.update(hist.iloc[s], arms[s], rew[s], booked=hist["booked"].to_numpy()[s], weight=w)
