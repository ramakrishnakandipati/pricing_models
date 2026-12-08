"""PyTorch demand network that is non-increasing in price by construction.

    log D(p, x) = f(x) - softplus(g(x)) * h(z),     z = p / competitor ADR

h(z) = softplus(w0) * z + sum_k softplus(v_k) * tanh(softplus(a_k) * z + b_k) is increasing in z because every
price-pathway weight passes through softplus. Context never sees the price, so dD/dp <= 0 everywhere.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from scipy.special import xlogy
from torch import nn
from torch.nn import functional as F

from src.data.pipeline import PRICE_FEATURES
from src.models.baselines import DemandModel
from src.utils.device import DeviceInfo


class MonotonicNet(nn.Module):
    def __init__(self, n_context: int, hidden: list[int], price_units: int, dropout: float):
        super().__init__()
        layers, width = [], n_context
        for size in hidden:
            layers += [nn.Linear(width, size), nn.SiLU(), nn.Dropout(dropout)]
            width = size
        self.body = nn.Sequential(*layers)
        self.base_head = nn.Linear(width, 1)
        self.slope_head = nn.Linear(width, 1)
        self.linear_weight = nn.Parameter(torch.tensor(0.5))
        self.unit_scale = nn.Parameter(torch.linspace(0.5, 2.0, price_units))
        self.unit_shift = nn.Parameter(torch.linspace(-2.0, 0.0, price_units))
        self.unit_weight = nn.Parameter(torch.full((price_units,), -2.0))

    def price_curve(self, z: torch.Tensor) -> torch.Tensor:
        units = torch.tanh(z[:, None] * F.softplus(self.unit_scale) + self.unit_shift)
        return F.softplus(self.linear_weight) * z + units @ F.softplus(self.unit_weight)

    def forward(self, context: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        hidden = self.body(context)
        base = self.base_head(hidden).squeeze(-1)
        slope = F.softplus(self.slope_head(hidden)).squeeze(-1)
        # h is centred at z = 1 so f(x) is log demand at competitor parity.
        return base - slope * (self.price_curve(z) - self.price_curve(torch.ones_like(z)))


class MonotonicNNDemand(DemandModel):
    name = "monotonic_nn"

    def __init__(self, params: dict, device: DeviceInfo, seed: int = 42):
        self.params = dict(params)
        self.device = device.torch_device
        self.seed = seed

    def _split(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        context = (X[self.context_columns].to_numpy(float) - self.mean_) / self.scale_
        return context, X["price_to_comp"].to_numpy(float)

    def fit(self, X, y, X_val, y_val):
        p = self.params
        torch.manual_seed(self.seed)
        self.context_columns = [c for c in X.columns if c not in PRICE_FEATURES]
        raw = X[self.context_columns].to_numpy(float)
        self.mean_ = raw.mean(axis=0)
        self.scale_ = np.where(raw.std(axis=0) > 1e-9, raw.std(axis=0), 1.0)

        def tensors(frame, target):
            context, z = self._split(frame)
            return [torch.tensor(a, dtype=torch.float32, device=self.device) for a in (context, z, target)]

        xc, xz, yt = tensors(X, y)
        vc, vz, vt = tensors(X_val, y_val)
        net = MonotonicNet(len(self.context_columns), p["hidden"], p["price_units"], p["dropout"]).to(self.device)
        nn.init.constant_(net.base_head.bias, float(np.log(y.mean())))
        optimizer = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
        use_amp = self.device == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        loss_fn = nn.PoissonNLLLoss(log_input=True)
        generator = torch.Generator().manual_seed(self.seed)

        history = {"train": [], "val": []}
        best_val, best_state, stale = float("inf"), None, 0
        for _ in range(p["epochs"]):
            net.train()
            order = torch.randperm(len(yt), generator=generator).to(self.device)
            total = 0.0
            for start in range(0, len(yt), p["batch_size"]):
                idx = order[start : start + p["batch_size"]]
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(self.device, enabled=use_amp):
                    log_demand = net(xc[idx], xz[idx])
                loss = loss_fn(log_demand.float(), yt[idx])
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total += loss.item() * len(idx)
            net.eval()
            with torch.no_grad():
                val_loss = loss_fn(net(vc, vz), vt).item()
            history["train"].append(total / len(yt))
            history["val"].append(val_loss)
            if val_loss < best_val - 1e-5:
                best_val, best_state, stale = val_loss, copy.deepcopy(net.state_dict()), 0
            else:
                stale += 1
                if stale >= p["patience"]:
                    break
        net.load_state_dict(best_state)
        # Shift the Poisson NLL to half-deviance so train and validation levels are comparable.
        self.history = {
            name: [v + float(np.mean(xlogy(target, target) - target)) for v in history[name]]
            for name, target in (("train", y), ("val", y_val))
        }
        self.trained_on = self.device
        # Double-precision CPU inference keeps the monotonicity guarantee free of float32 rounding noise.
        self.net = net.to("cpu").double().eval()
        return self

    def predict_features(self, X):
        context, z = self._split(X)
        with torch.no_grad():
            log_demand = self.net(torch.from_numpy(context), torch.from_numpy(z.copy()))
        return np.exp(np.clip(log_demand.numpy(), -20, 12))

    def save(self, path) -> None:
        torch.save(
            {
                "params": self.params, "seed": self.seed, "context_columns": self.context_columns,
                "mean": self.mean_.tolist(), "scale": self.scale_.tolist(), "history": self.history,
                "trained_on": self.trained_on, "state": self.net.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path) -> "MonotonicNNDemand":
        blob = torch.load(path, map_location="cpu", weights_only=True)
        model = cls.__new__(cls)
        model.params, model.seed, model.device = blob["params"], blob["seed"], "cpu"
        model.context_columns, model.history, model.trained_on = blob["context_columns"], blob["history"], blob["trained_on"]
        model.mean_, model.scale_ = np.array(blob["mean"]), np.array(blob["scale"])
        net = MonotonicNet(len(model.context_columns), model.params["hidden"], model.params["price_units"], model.params["dropout"])
        net = net.double()
        net.load_state_dict(blob["state"])
        model.net = net.eval()
        return model
