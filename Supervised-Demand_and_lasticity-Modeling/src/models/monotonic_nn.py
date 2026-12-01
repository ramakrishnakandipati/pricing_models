"""GPU Monotonic neural network.

logit(p, x) = a(x) - sum_k |v_k| p_feat_k + sum_j W3_j * h2_j,           W3 = |.|  >= 0
h2 = softplus(W2 h1 + b2),                       W2 = |.|  >= 0
h1 = softplus(Wp p_feat + e(x)),                 Wp = -|.| <= 0  (non-vanishing gradient)
p_feat = [adr/100, ratio, p/rack, ln ratio]  (all increasing in price)

Price enters only through negative weights followed by non-decreasing activations and
non-negative weights, so d logit / dp <= 0 holds exactly for every context x. Context x is
processed by an unconstrained MLP that provides the intercept a(x) and the shift e(x), which
lets elasticity vary by segment/channel/lead time.
"""
from __future__ import annotations

import copy
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.base import DemandModel
from src.utils.device import get_torch_device
from src.utils.features import FeatureEncoder

log = logging.getLogger("pricing.nn")


class MonotonicDemandNet(nn.Module):
    def __init__(self, n_ctx: int, n_price: int = 4, hidden: int = 64, ctx_hidden: int = 128):
        super().__init__()
        self.ctx = nn.Sequential(nn.Linear(n_ctx, ctx_hidden), nn.SiLU(),
                                 nn.Linear(ctx_hidden, ctx_hidden), nn.SiLU())
        self.a_head = nn.Linear(ctx_hidden, 1)
        self.e_head = nn.Linear(ctx_hidden, hidden)
        self.wp_raw = nn.Parameter(0.4 + 0.1 * torch.randn(hidden, n_price))
        self.w2_raw = nn.Parameter((0.2 + 0.05 * torch.randn(hidden, hidden)) * (8.0 / hidden))
        self.b2 = nn.Parameter(torch.zeros(hidden))
        self.lin_raw = nn.Parameter(torch.full((n_price,), 0.1))  # linear skip: unbounded decay in price
        self.w3_raw = nn.Parameter((0.3 + 0.05 * torch.randn(1, hidden)) * (8.0 / hidden))
        # fixed affine standardisation of the price features (a shift/positive scale keeps monotonicity)
        self.register_buffer("pf_mu", torch.zeros(n_price))
        self.register_buffer("pf_sd", torch.ones(n_price))

    @staticmethod
    def price_features(Xp: torch.Tensor) -> torch.Tensor:
        """Xp = [adr/100, ratio, discount_from_rack] -> four features increasing in price."""
        adr, ratio, disc = Xp[:, 0:1], Xp[:, 1:2], Xp[:, 2:3]
        return torch.cat([adr, ratio, 1.0 - disc, torch.log(ratio.clamp_min(1e-6))], dim=1)

    def forward(self, Xc: torch.Tensor, Xp: torch.Tensor) -> torch.Tensor:
        """Returns the logit."""
        z = self.ctx(Xc)
        a = self.a_head(z)
        e = self.e_head(z)
        pf = (self.price_features(Xp) - self.pf_mu) / self.pf_sd
        h1 = F.softplus(pf @ (-self.wp_raw.abs()).T + e)
        h2 = F.softplus(h1 @ self.w2_raw.abs().T + self.b2)
        return (a - (pf * self.lin_raw.abs()).sum(1, keepdim=True) + h2 @ self.w3_raw.abs().T).squeeze(-1)


class PyTorchMonotonicNN(DemandModel):
    key = "pytorch_nn"
    display_name = "PyTorch_Monotonic_NN"
    constrained = True

    def __init__(self, hidden=64, ctx_hidden=128, epochs=60, batch_size=4096, lr=3e-3,
                 weight_decay=1e-4, patience=8, seed=42):
        super().__init__()
        self.hp = dict(hidden=hidden, ctx_hidden=ctx_hidden, epochs=epochs, batch_size=batch_size,
                       lr=lr, weight_decay=weight_decay, patience=patience, seed=seed)
        self.device = get_torch_device()
        self.net: MonotonicDemandNet | None = None
        self.history = {"train_loss": [], "val_loss": []}

    def fit(self, train, val, encoder: FeatureEncoder):
        hp = self.hp
        self.encoder = encoder
        torch.manual_seed(hp["seed"])
        dev = self.device
        use_amp = dev.type == "cuda"
        self.net = MonotonicDemandNet(encoder.n_ctx, 4, hp["hidden"], hp["ctx_hidden"]).to(dev)
        with torch.no_grad():
            pf0 = MonotonicDemandNet.price_features(torch.from_numpy(encoder.transform(train)[1]))
            self.net.pf_mu.copy_(pf0.mean(0))
            self.net.pf_sd.copy_(pf0.std(0).clamp_min(1e-3))

        def tens(df):
            Xc, Xp = encoder.transform(df)
            return (torch.from_numpy(Xc).to(dev), torch.from_numpy(Xp).to(dev),
                    torch.from_numpy(df["booked"].to_numpy(np.float32)).to(dev))

        tc, tp, ty = tens(train)
        vc, vp, vy = tens(val)
        opt = torch.optim.AdamW(self.net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        best, best_state, bad = float("inf"), None, 0
        n = len(ty)
        for ep in range(hp["epochs"]):
            self.net.train()
            perm = torch.randperm(n, device=dev)
            tot = 0.0
            for s in range(0, n, hp["batch_size"]):
                idx = perm[s:s + hp["batch_size"]]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=dev.type, enabled=use_amp):
                    logit = self.net(tc[idx], tp[idx])
                loss = F.binary_cross_entropy_with_logits(logit.float(), ty[idx])
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                tot += loss.item() * len(idx)
            self.net.eval()
            with torch.no_grad():
                vl = F.binary_cross_entropy_with_logits(self.net(vc, vp), vy).item()
            sched.step(vl)
            self.history["train_loss"].append(tot / n)
            self.history["val_loss"].append(vl)
            if vl < best - 1e-6:
                best, bad, best_state = vl, 0, copy.deepcopy(self.net.state_dict())
            else:
                bad += 1
                if bad >= hp["patience"]:
                    break
        self.net.load_state_dict(best_state)
        self.net.eval()
        self.meta = {"device": str(dev), "amp": use_amp, "epochs_run": len(self.history["val_loss"]),
                     "best_val_loss": best}
        log.info("NN trained on %s for %d epochs (best val BCE %.4f)", dev, self.meta["epochs_run"], best)
        return self

    def _predict_raw(self, Xc, Xp):
        out = []
        self.net.eval()
        with torch.no_grad():
            for s in range(0, len(Xc), 262_144):
                c = torch.from_numpy(np.ascontiguousarray(Xc[s:s + 262_144])).to(self.device)
                p = torch.from_numpy(np.ascontiguousarray(Xp[s:s + 262_144])).to(self.device)
                out.append(torch.sigmoid(self.net(c, p)).float().cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def save(self, directory):
        torch.save({"state": self.net.state_dict(), "hp": self.hp, "n_ctx": self.encoder.n_ctx,
                    "history": self.history, "meta": self.meta}, Path(directory) / "pytorch_nn.pt")

    @classmethod
    def load(cls, directory, encoder):
        ck = torch.load(Path(directory) / "pytorch_nn.pt", map_location="cpu", weights_only=False)
        m = cls(**ck["hp"])
        m.encoder = encoder
        m.net = MonotonicDemandNet(ck["n_ctx"], 4, ck["hp"]["hidden"], ck["hp"]["ctx_hidden"])
        m.net.load_state_dict(ck["state"])
        m.net.to(m.device).eval()
        m.history, m.meta = ck["history"], ck["meta"]
        return m
