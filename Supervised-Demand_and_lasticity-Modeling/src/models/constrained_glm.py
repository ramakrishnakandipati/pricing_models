"""Constrained logit (GLM): L-BFGS-B with sign bounds on every price coefficient.

Design = [context x | bias | price terms]. Price terms (all non-negative increasing in p, or
sign-flipped for discount) so bounds beta<=0 on adr / ratio / ln-ratio / ln-ratio*z and beta>=0 on
discount guarantee d logit / dp <= 0 for every row (z >= 0 are 0/1 context flags).

Closed-form elasticity:  eps(p, x) = p * dlogit/dp * (1 - D)   (= beta_p * p * (1 - D) when the
single price coefficient is beta_p).
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize

from src.models.base import DemandModel
from src.utils.features import EPS, FeatureEncoder

INTERACTIONS = ["segment=Leisure", "segment=Corporate", "segment=Group",
                "booking_channel=Direct", "booking_channel=OTA", "booking_channel=GDS",
                "last_minute", "is_local_event", "is_weekend", "hi_loyalty"]


class ConstrainedGLM(DemandModel):
    key = "glm"
    display_name = "Constrained_GLM"

    def __init__(self, l2: float = 5e-4, max_iter: int = 1500):
        super().__init__()
        self.l2, self.max_iter = l2, max_iter
        self.w: np.ndarray | None = None
        self.history: list = []

    # ---- design -------------------------------------------------------
    def _z_idx(self):
        return [self.encoder.idx(n) for n in INTERACTIONS]

    def _design(self, Xc, price, comp, rack):
        price = np.maximum(np.asarray(price, np.float64), EPS)
        comp = np.maximum(np.asarray(comp, np.float64), EPS)
        rack = np.maximum(np.asarray(rack, np.float64), EPS)
        lnr = np.log(price / comp)
        Z = Xc[:, self._z_idx()].astype(np.float64)
        cols = [price / 100.0, price / comp, lnr, 1.0 - price / rack]
        P = np.column_stack(cols + [lnr[:, None] * Z])
        return np.hstack([Xc.astype(np.float64), np.ones((len(Xc), 1)), P])

    def _bounds(self):
        dc = self.encoder.n_ctx
        b = [(None, None)] * (dc + 1)          # context + bias
        b += [(None, 0.0), (None, 0.0), (None, 0.0), (0.0, None)]   # adr, ratio, lnr, discount
        b += [(None, 0.0)] * len(INTERACTIONS)  # lnr * z_k
        return b

    # ---- fit ----------------------------------------------------------
    def fit(self, train, val, encoder: FeatureEncoder):
        self.encoder = encoder
        Xc, _ = encoder.transform(train)
        A = self._design(Xc, train["quoted_adr"].to_numpy(), train["comp_median_adr"].to_numpy(),
                         train["rack_rate"].to_numpy())
        y = train["booked"].to_numpy(np.float64)
        n, k = A.shape
        reg_mask = np.ones(k)
        reg_mask[encoder.n_ctx] = 0.0  # no penalty on bias

        def fg(w):
            z = A @ w
            # stable softplus-based BCE
            loss = np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * self.l2 * np.sum(reg_mask * w * w)
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))
            g = A.T @ (p - y) / n + self.l2 * reg_mask * w
            return loss, g

        w0 = np.zeros(k)
        res = minimize(fg, w0, jac=True, method="L-BFGS-B", bounds=self._bounds(),
                       options={"maxiter": self.max_iter, "maxfun": self.max_iter * 2})
        self.w = res.x
        self.meta = {"converged": bool(res.success), "n_iter": int(res.nit), "final_loss": float(res.fun)}
        return self

    # ---- predict ------------------------------------------------------
    def _predict_raw(self, Xc, Xp):
        # reconstruct price/comp/rack from the price block (price/100, ratio, 1 - price/rack)
        price = Xp[:, 0].astype(np.float64) * 100.0
        comp = price / np.maximum(Xp[:, 1].astype(np.float64), EPS)
        rack = price / np.maximum(1.0 - Xp[:, 2].astype(np.float64), EPS)
        return self._logit_to_p(self._design(Xc, price, comp, rack) @ self.w)

    def predict_prices(self, Xc, price, comp, rack):  # exact (no round-trip through Xp)
        from src.utils.metrics import clip_prob
        return clip_prob(self._logit_to_p(self._design(Xc, price, comp, rack) @ self.w))

    @staticmethod
    def _logit_to_p(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))

    # ---- analytic elasticity -----------------------------------------
    def dlogit_dp(self, Xc, price, comp, rack):
        price = np.maximum(np.asarray(price, np.float64), EPS)
        comp = np.maximum(np.asarray(comp, np.float64), EPS)
        rack = np.maximum(np.asarray(rack, np.float64), EPS)
        dc = self.encoder.n_ctx
        b_adr, b_ratio, b_lnr, b_disc = self.w[dc + 1: dc + 5]
        b_int = self.w[dc + 5:]
        Z = Xc[:, self._z_idx()].astype(np.float64)
        return b_adr / 100.0 + b_ratio / comp - b_disc / rack + (b_lnr + Z @ b_int) / price

    def elasticity_xc(self, Xc, price, comp, rack, h: float = 0.0):
        price = np.asarray(price, np.float64)
        D = self.predict_prices(Xc, price, comp, rack)
        return price * self.dlogit_dp(Xc, price, comp, rack) * (1.0 - D)

    # ---- persistence --------------------------------------------------
    def save(self, directory):
        joblib.dump({"w": self.w, "l2": self.l2, "meta": self.meta}, Path(directory) / "glm.pkl")

    @classmethod
    def load(cls, directory, encoder):
        st = joblib.load(Path(directory) / "glm.pkl")
        m = cls(l2=st["l2"])
        m.encoder, m.w, m.meta = encoder, st["w"], st["meta"]
        return m
