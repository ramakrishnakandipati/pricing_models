"""Instrumental-variable elasticity estimators that remain consistent under the hidden demand shock U.

* ``OrthoIVEstimator`` -- EconML OrthoIV with the two exogenous instruments (projection variant).
* ``DeepIVEstimator``  -- PyTorch (CUDA) DeepIV:
    Stage 1: Mixture-density network F(ln P | X, Z) with K Gaussian components.
    Stage 2: structural demand network g(ln P, X) trained on Monte-Carlo samples of Stage 1 so that
             E_{P ~ F(.|X,Z)}[g(P, X)] matches the observed outcome; U (independent of Z) is integrated out.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from src.data.generator import FEATURE_COLS, INSTRUMENT_COLS
from src.models.dml_models import CausalElasticityEstimator, linear_het_features
from src.utils.gpu_utils import get_device, load_config, make_regressor, set_seed
from src.utils.logger import get_logger

log = get_logger("iv")
warnings.filterwarnings("ignore")


# ----------------------------------------------------------------------------------------------
class OrthoIVEstimator(CausalElasticityEstimator):
    name = "OrthoIV"

    def _x(self, df: pd.DataFrame) -> np.ndarray:
        return self._scaler.transform(linear_het_features(df))

    def fit(self, obs: pd.DataFrame) -> "OrthoIVEstimator":
        from econml.iv.dml import OrthoIV
        self._scaler = StandardScaler().fit(linear_het_features(obs))
        self.est = OrthoIV(model_y_xw=self._mk(), model_t_xw=self._mk(), model_t_xwz=self._mk(),
                           discrete_treatment=False,
                           projection=True, discrete_instrument=False, cv=self.cfg["models"]["n_folds"],
                           random_state=self.cfg["seed"])
        self.est.fit(obs["log_demand_index"].to_numpy(), obs["ln_price"].to_numpy(),
                     Z=obs[INSTRUMENT_COLS].to_numpy(dtype=np.float64), X=self._x(obs),
                     W=obs[FEATURE_COLS].to_numpy(dtype=np.float64))
        return self

    def first_stage_f(self, obs: pd.DataFrame) -> dict[str, float]:
        """Instrument strength: partial F of Z in a residualised first stage ln P ~ Z | X."""
        import statsmodels.api as sm
        q = make_regressor("xgb", self.cfg).fit(obs[FEATURE_COLS].to_numpy(np.float32), obs["ln_price"].to_numpy())
        res = obs["ln_price"].to_numpy() - q.predict(obs[FEATURE_COLS].to_numpy(np.float32))
        Z = sm.add_constant(obs[INSTRUMENT_COLS].to_numpy(dtype=float))
        fit = sm.OLS(res, Z).fit()
        return {"partial_F": float(fit.fvalue), "partial_R2": float(fit.rsquared)}


# ----------------------------------------------------------------------------------------------
class MDN(nn.Module):
    """Stage-1 mixture density network over standardised ln-price."""

    def __init__(self, d_in: int, hidden: int, k: int) -> None:
        super().__init__()
        self.k = k
        self.body = nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.pi = nn.Linear(hidden, k)
        self.mu = nn.Linear(hidden, k)
        self.sig = nn.Linear(hidden, k)

    def forward(self, xz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.body(xz)
        return torch.softmax(self.pi(h), -1), self.mu(h), nn.functional.softplus(self.sig(h)) + 1e-3

    def nll(self, xz: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        pi, mu, sig = self(xz)
        logp = -0.5 * ((p.unsqueeze(1) - mu) / sig) ** 2 - torch.log(sig) - 0.5 * math.log(2 * math.pi)
        return -torch.logsumexp(torch.log(pi + 1e-9) + logp, dim=1).mean()

    @torch.no_grad()
    def sample(self, xz: torch.Tensor, s: int) -> torch.Tensor:
        pi, mu, sig = self(xz)
        idx = torch.multinomial(pi, s, replacement=True)
        m, sg = torch.gather(mu, 1, idx), torch.gather(sig, 1, idx)
        return m + sg * torch.randn_like(m)


class DemandNet(nn.Module):
    """Stage-2 structural demand g(p, X) = a(X) + b(X) p + c(X) p^2; elasticity = dg/dp via autograd."""

    def __init__(self, d_x: int, hidden: int) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d_x, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                  nn.Linear(hidden, 3))

    def forward(self, x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        a, b, c = self.body(x).unbind(-1)
        if p.dim() == 2:
            a, b, c = a.unsqueeze(1), b.unsqueeze(1), c.unsqueeze(1)
        return a + b * p + c * p * p


class DeepIVEstimator:
    name = "DeepIV"

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_config()
        self.dc = self.cfg["models"]["deepiv"]
        self.dev = get_device(self.cfg["gpu"]["prefer_cuda"])
        self.mdn: MDN | None = None
        self.nets: list[DemandNet] = []
        self.sx = self.sz = None
        self.history: dict[str, list[float]] = {"stage1_nll": [], "stage2_mse": []}

    # -- helpers -----------------------------------------------------------------------------
    @staticmethod
    def _pc(df: pd.DataFrame) -> np.ndarray:
        """Price on the centred scale used by both stages: ln P - ln(tier base ADR)."""
        return df["ln_price"].to_numpy() - np.log(df["base_adr"].to_numpy())

    def _t(self, a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(a, dtype=np.float32), device=self.dev)

    def _xt(self, df: pd.DataFrame) -> torch.Tensor:
        return self._t(self.sx.transform(df[FEATURE_COLS].to_numpy(dtype=np.float64)))

    def _zt(self, df: pd.DataFrame) -> torch.Tensor:
        return self._t(self.sz.transform(df[INSTRUMENT_COLS].to_numpy(dtype=np.float64)))

    # -- training ----------------------------------------------------------------------------
    def fit(self, obs: pd.DataFrame) -> "DeepIVEstimator":
        seed = self.cfg["seed"]
        set_seed(seed)
        self.sx = StandardScaler().fit(obs[FEATURE_COLS].to_numpy(dtype=np.float64))
        self.sz = StandardScaler().fit(obs[INSTRUMENT_COLS].to_numpy(dtype=np.float64))
        pc = self._pc(obs)
        self.p_mu, self.p_sd = float(pc.mean()), float(pc.std())
        X, Z = self._xt(obs), self._zt(obs)
        P = self._t((pc - self.p_mu) / self.p_sd)
        Y = self._t(obs["log_demand_index"].to_numpy())
        n, bs, h, k = len(obs), self.dc["batch_size"], self.dc["hidden"], self.dc["mdn_components"]
        xz = torch.cat([X, Z], 1)
        gen = torch.Generator(device=self.dev)
        gen.manual_seed(seed)

        # Stage 1 ------------------------------------------------------------------------------
        self.mdn = MDN(xz.shape[1], h, k).to(self.dev)
        opt = torch.optim.Adam(self.mdn.parameters(), lr=self.dc["lr"])
        for ep in range(self.dc["epochs_stage1"]):
            perm = torch.randperm(n, device=self.dev, generator=gen)
            tot = 0.0
            for i in range(0, n, bs):
                b = perm[i:i + bs]
                loss = self.mdn.nll(xz[b], P[b])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            self.history["stage1_nll"].append(tot / n)
        log.info(f"DeepIV stage-1 NLL {self.history['stage1_nll'][0]:.3f} -> {self.history['stage1_nll'][-1]:.3f}")
        for q in self.mdn.parameters():
            q.requires_grad_(False)

        # Stage 2 (ensemble of structural nets; MC integration over Stage-1 samples) -----------
        s = self.dc["mc_samples"]
        self.nets = []
        for m in range(self.dc.get("ensemble", 3)):
            torch.manual_seed(seed + m)
            net = DemandNet(X.shape[1], h).to(self.dev)
            opt = torch.optim.Adam(net.parameters(), lr=self.dc["lr"])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.dc["epochs_stage2"])
            for ep in range(self.dc["epochs_stage2"]):
                perm = torch.randperm(n, device=self.dev, generator=gen)
                tot = 0.0
                for i in range(0, n, bs):
                    b = perm[i:i + bs]
                    p_s = self.mdn.sample(xz[b], s) * self.p_sd + self.p_mu           # (B, S) in ln-price units
                    pred = net(X[b], p_s).mean(1)                                       # MC estimate of E[g]
                    loss = ((Y[b] - pred) ** 2).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    tot += loss.item() * len(b)
                sched.step()
                if m == 0:
                    self.history["stage2_mse"].append(tot / n)
            net.eval()
            self.nets.append(net)
        log.info(f"DeepIV stage-2 MSE {self.history['stage2_mse'][0]:.3f} -> {self.history['stage2_mse'][-1]:.3f}")
        return self

    # -- inference ---------------------------------------------------------------------------
    def _elasticity_members(self, df: pd.DataFrame, p: np.ndarray | None = None) -> np.ndarray:
        X = self._xt(df)
        pv = self._t(np.log(df["price_ref"].to_numpy() / df["base_adr"].to_numpy()) if p is None else p)
        out = []
        for net in self.nets:
            pv_g = pv.clone().requires_grad_(True)
            g = net(X, pv_g)
            (d,) = torch.autograd.grad(g.sum(), pv_g)
            out.append(d.detach().cpu().numpy())
        return np.stack(out)

    def predict(self, df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
        """eps(X) at the shock-blind reference price; band = +/- z * sd across the Stage-2 ensemble."""
        parts = [self._elasticity_members(df.iloc[i:i + 50000]) for i in range(0, len(df), 50000)]
        e = np.concatenate(parts, axis=1)
        mean, sd = e.mean(0), e.std(0, ddof=1) if len(e) > 1 else np.zeros(e.shape[1])
        z = 1.96
        return pd.DataFrame({"eps": mean, "lo": mean - z * sd, "hi": mean + z * sd})

    def demand_curve(self, row: pd.DataFrame, prices: np.ndarray) -> np.ndarray:
        """Structural log-demand g(ln P, X) for one session over a price grid (ensemble mean)."""
        rep = pd.concat([row] * len(prices), ignore_index=True)
        p = np.log(prices) - np.log(rep["base_adr"].to_numpy())
        X, pt = self._xt(rep), self._t(p)
        with torch.no_grad():
            return np.mean([net(X, pt).cpu().numpy() for net in self.nets], axis=0)

    # -- persistence -------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"mdn": self.mdn.state_dict(), "nets": [n.state_dict() for n in self.nets],
                    "d_in_mdn": len(FEATURE_COLS) + len(INSTRUMENT_COLS), "d_x": len(FEATURE_COLS),
                    "p_mu": self.p_mu, "p_sd": self.p_sd, "history": self.history}, path)
        joblib.dump((self.sx, self.sz), path.with_suffix(".scalers.joblib"))

    @classmethod
    def load(cls, path: str | Path, cfg: dict[str, Any] | None = None) -> "DeepIVEstimator":
        path = Path(path)
        self = cls(cfg)
        ck = torch.load(path, map_location=self.dev, weights_only=False)
        h, k = self.dc["hidden"], self.dc["mdn_components"]
        self.mdn = MDN(ck["d_in_mdn"], h, k).to(self.dev)
        self.mdn.load_state_dict(ck["mdn"])
        self.nets = []
        for sd in ck["nets"]:
            net = DemandNet(ck["d_x"], h).to(self.dev)
            net.load_state_dict(sd)
            net.eval()
            self.nets.append(net)
        self.p_mu, self.p_sd, self.history = ck["p_mu"], ck["p_sd"], ck["history"]
        self.sx, self.sz = joblib.load(path.with_suffix(".scalers.joblib"))
        return self
