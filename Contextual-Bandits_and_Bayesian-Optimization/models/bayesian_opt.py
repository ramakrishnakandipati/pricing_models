"""GPU Gaussian-Process Bayesian optimisation of continuous room / ancillary rates (BoTorch + GPyTorch)."""
from __future__ import annotations

import warnings

import numpy as np
import torch
from botorch.acquisition import ExpectedImprovement, UpperConfidenceBound, qExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize, Standardize
from botorch.optim import optimize_acqf
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.mlls import ExactMarginalLogLikelihood

from .features import load_config
from .gpu_utils import get_device

warnings.filterwarnings("ignore", module="botorch")
warnings.filterwarnings("ignore", message=".*numerical issues.*")
warnings.filterwarnings("ignore", message=".*LogExpectedImprovement.*")
warnings.filterwarnings("ignore", module="linear_operator")
ACQUISITIONS = ("EI", "UCB", "qEI")


class GPPriceOptimizer:
    """Exact GP (Matern-5/2 + ScaleKernel) over price p in [p_min, p_max] maximising expected net margin."""

    def __init__(self, p_min: float, p_max: float, cfg: dict | None = None, device: torch.device | None = None):
        if p_min >= p_max:
            raise ValueError("p_min must be below p_max")
        self.cfg = cfg or load_config()
        self.bo_cfg = self.cfg["bayes_opt"]
        self.device = device or get_device(self.cfg["device"]["prefer"])
        self.dtype = getattr(torch, self.cfg["device"]["gp_dtype"])
        self.p_min, self.p_max = float(p_min), float(p_max)
        self.bounds = torch.tensor([[self.p_min], [self.p_max]], device=self.device, dtype=self.dtype)
        self.model = None
        self.X = self.Y = None

    # ---------------------------------------------------------------- fitting
    def fit(self, prices, rewards, noise_var=None) -> "GPPriceOptimizer":
        X = torch.as_tensor(np.asarray(prices, float), device=self.device, dtype=self.dtype).reshape(-1, 1)
        Y = torch.as_tensor(np.asarray(rewards, float), device=self.device, dtype=self.dtype).reshape(-1, 1)
        if len(X) < 2:
            raise ValueError("need at least 2 observations to fit a GP")
        self.X, self.Y = X, Y
        kw = {}
        if noise_var is not None:
            kw["train_Yvar"] = torch.as_tensor(np.asarray(noise_var, float), device=self.device,
                                               dtype=self.dtype).reshape(-1, 1)
        self.model = SingleTaskGP(X, Y, covar_module=ScaleKernel(MaternKernel(nu=2.5)),
                                  input_transform=Normalize(d=1, bounds=self.bounds),
                                  outcome_transform=Standardize(m=1), **kw).to(self.device)
        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        try:
            fit_gpytorch_mll(mll)
        except Exception:                                   # numerical failure -> keep prior hyperparameters
            warnings.warn("GP hyperparameter fit failed; using initial hyperparameters")
        self.model.eval()
        return self

    @property
    def n_obs(self) -> int:
        return 0 if self.X is None else len(self.X)

    # ---------------------------------------------------------------- acquisition
    def _acqf(self, name: str, beta: float):
        best_f = self.Y.max()
        if name == "EI":
            return ExpectedImprovement(self.model, best_f=best_f)
        if name == "UCB":
            return UpperConfidenceBound(self.model, beta=beta ** 2)   # botorch uses sqrt(beta); user beta = std multiplier
        if name == "qEI":
            return qExpectedImprovement(self.model, best_f=best_f)
        raise ValueError(f"unknown acquisition {name!r}; choose one of {ACQUISITIONS}")

    def suggest(self, acq: str = "EI", beta: float | None = None, q: int | None = None) -> dict:
        """Next test price(s). Falls back to Sobol seeding when fewer than 2 observations exist."""
        if acq not in ACQUISITIONS:
            raise ValueError(f"unknown acquisition {acq!r}; choose one of {ACQUISITIONS}")
        beta = float(beta if beta is not None else self.bo_cfg["beta"])
        q = int(q if q is not None else self.bo_cfg["q"]) if acq == "qEI" else 1
        if self.model is None:
            sob = torch.quasirandom.SobolEngine(1, scramble=True, seed=0).draw(q).to(self.device, self.dtype)
            pts = (self.p_min + sob * (self.p_max - self.p_min)).reshape(-1)
            return {"prices": pts.cpu().numpy(), "acq_value": None, "strategy": "sobol_seed"}
        a = self._acqf(acq, beta)
        cand, val = optimize_acqf(a, bounds=self.bounds, q=q, num_restarts=int(self.bo_cfg["num_restarts"]),
                                  raw_samples=int(self.bo_cfg["raw_samples"]))
        pts = cand.detach().reshape(-1).clamp(self.p_min, self.p_max).cpu().numpy()
        return {"prices": np.sort(pts), "acq_value": float(val.detach().max()), "strategy": acq}

    # ---------------------------------------------------------------- posterior
    @torch.no_grad()
    def posterior_curve(self, grid=None, n: int = 200, acq: str = "EI", beta: float | None = None) -> dict:
        """mu(p), sigma(p), 95% credible band and acquisition score over a rate grid (latent function)."""
        if self.model is None:
            raise RuntimeError("fit() first")
        beta = float(beta if beta is not None else self.bo_cfg["beta"])
        g = np.linspace(self.p_min, self.p_max, n) if grid is None else np.asarray(grid, float)
        Xg = torch.as_tensor(g, device=self.device, dtype=self.dtype).reshape(-1, 1)
        post = self.model.posterior(Xg)
        mu, sd = post.mean.reshape(-1), post.variance.clamp_min(0).sqrt().reshape(-1)
        a = self._acqf("EI" if acq == "qEI" else acq, beta)
        with torch.enable_grad():
            score = a(Xg.unsqueeze(1)).detach().reshape(-1)
        mu_np, sd_np = mu.cpu().numpy(), sd.cpu().numpy()
        return {"grid": g, "mu": mu_np, "sigma": sd_np, "lower": mu_np - 1.96 * sd_np, "upper": mu_np + 1.96 * sd_np,
                "acq": score.cpu().numpy(), "best_observed": float(self.Y.max()),
                "argmax_mu": float(g[mu_np.argmax()])}

    def state_dict(self) -> dict:
        return {"p_min": self.p_min, "p_max": self.p_max, "X": self.X.cpu() if self.X is not None else None,
                "Y": self.Y.cpu() if self.Y is not None else None,
                "gp": self.model.state_dict() if self.model is not None else None}


def simulate_bo(oracle, contexts, room: str, lo: float, hi: float, acq: str = "EI", n_iter: int = 15,
                n_init_band: tuple[float, float] | None = None, sessions_per_eval: int = 5000, seed: int = 0,
                beta: float | None = None, q: int = 1, cfg: dict | None = None) -> dict:
    """Closed-loop BO against the hidden oracle: noisy mean margin over a batch of sessions per tested rate."""
    cfg = cfg or load_config()
    rng = np.random.default_rng(seed)
    ctx = contexts[contexts["room_type"] == room].reset_index(drop=True)
    band = n_init_band or tuple(cfg["rooms"][room]["hist_band"])
    prices = list(np.linspace(band[0], band[1], 4))                   # seed = narrow historical cluster only

    def evaluate(p):
        s = ctx.sample(sessions_per_eval, replace=True, random_state=int(rng.integers(1 << 30)))
        booked, canc = oracle.sample_outcome(s, np.full(len(s), p), rng)
        from .reward_engine import net_margin
        r = net_margin(np.full(len(s), p), booked, canc, s["remaining_inventory_pct"], s["room_type"])
        return float(r.mean()), float(r.var(ddof=1) / len(r) + 1e-6)     # mean margin and its squared standard error

    first = [evaluate(p) for p in prices]
    rewards, nvar = [a for a, _ in first], [b for _, b in first]
    opt = GPPriceOptimizer(lo, hi, cfg)
    picks = []
    for _ in range(n_iter):
        opt.fit(prices, rewards, nvar)
        nxt = opt.suggest(acq, beta, q)["prices"]
        for p in nxt:
            picks.append(float(p))
            prices.append(float(p))
            m, v = evaluate(float(p))
            rewards.append(m)
            nvar.append(v)
    opt.fit(prices, rewards, nvar)
    return {"optimizer": opt, "prices": np.array(prices), "rewards": np.array(rewards), "picks": np.array(picks),
            "contexts": ctx}
