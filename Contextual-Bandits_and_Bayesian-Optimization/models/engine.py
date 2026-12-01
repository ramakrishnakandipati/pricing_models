"""PricingEngine: thread-safe service layer shared by the Flask API and the Streamlit local-engine fallback."""
from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch

from .bayesian_opt import GPPriceOptimizer
from .contextual_bandits import POLICIES, BasePolicy, make_policy, warm_start
from .evaluator import fit_reward_model, ope_estimates
from .features import OUT, ROOM_TYPES, load_config
from .gpu_utils import device_info
from .reward_engine import CancelRiskModel, displacement_cost, net_margin, reward_scale, variable_cost

ALGORITHMS = ("linucb", "thompson", "neural_ts")


class PricingEngine:
    def __init__(self, cfg: dict | None = None, checkpoint_dir=None, seed: int = 7, warm_rows: int = 8000,
                 checkpoint_every: int = 25, persist: bool = True):
        self.cfg = cfg or load_config()
        self.lock = threading.RLock()
        self.seed, self.warm_rows, self.checkpoint_every, self.persist = seed, warm_rows, checkpoint_every, persist
        self.ckpt_dir = checkpoint_dir or (OUT / "models" / "online")
        self.pipeline_dir = OUT / "models"
        self.policies: dict[str, BasePolicy] = {}
        self.versions: dict[str, dict] = {}
        self.cancel_model = CancelRiskModel()
        self.decisions: OrderedDict[str, dict] = OrderedDict()   # decision_id -> cached context/propensity
        self.max_cache = 50000
        self.events: list[dict] = []                              # feedback log (for UI / OPE)
        self.stats = {"decisions": 0, "feedbacks": 0, "explored": 0, "revenue": 0.0, "margin": 0.0, "regret": 0.0,
                      "bookings": 0, "cancellations": 0, "oracle_margin": 0.0}
        self._oracle = None
        self._hist = None
        self.started = time.time()

    # ---------------------------------------------------------------- lazy assets
    @property
    def oracle(self):
        if self._oracle is None:
            from data.synthetic_generator import HospitalityOracle
            self._oracle = HospitalityOracle(self.cfg)
        return self._oracle

    def _history(self) -> pd.DataFrame:
        if self._hist is None:
            from data.synthetic_generator import generate_history
            self._hist = generate_history(self.warm_rows, self.seed, self.cfg)
        return self._hist

    def get_policy(self, algo: str) -> BasePolicy:
        if algo not in ALGORITHMS:
            raise ValueError(f"unknown algorithm {algo!r}; choose one of {list(ALGORITHMS)}")
        with self.lock:
            if algo not in self.policies:
                pol = make_policy(algo, cfg=self.cfg, seed=self.seed)
                src = None
                for path, tag in ((self.ckpt_dir / f"{algo}.pt", "online-checkpoint"),
                                  (self.pipeline_dir / f"{algo}.pt", "pipeline-checkpoint")):
                    if path.exists():
                        try:
                            pol.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
                            src = tag
                            break
                        except Exception:                      # incompatible checkpoint -> fall through to warm start
                            pol = make_policy(algo, cfg=self.cfg, seed=self.seed)
                if src is None:
                    warm_start(pol, self._history(), self.cfg)
                    src = "warm-start"
                self.policies[algo] = pol
                self.versions[algo] = {"source": src, "n_updates": pol.n_updates, "loaded_at": time.time()}
            return self.policies[algo]

    # ---------------------------------------------------------------- health / metrics
    def health(self) -> dict:
        with self.lock:
            return {"status": "ok", "uptime_sec": round(time.time() - self.started, 1), "gpu": device_info(),
                    "models": {a: {**self.versions.get(a, {"source": "not-loaded"}),
                                   "n_updates": self.policies[a].n_updates if a in self.policies else 0}
                               for a in ALGORITHMS},
                    "algorithms": list(ALGORITHMS), "room_types": ROOM_TYPES}

    # ---------------------------------------------------------------- recommend
    def recommend(self, ctx: dict, algorithm: str, guardrails: dict | None = None) -> dict:
        df = pd.DataFrame([ctx])
        with self.lock:
            pol = self.get_policy(algorithm)
            room = ctx["room_type"]
            saved = pol.guardrails.get(room)
            if guardrails:
                lo = guardrails.get("floor", saved[0])
                hi = guardrails.get("ceiling", saved[1])
                pol.set_guardrails(room, lo, hi)
            try:
                d = pol.select(df)
            finally:
                if guardrails and saved:
                    pol.guardrails[room] = saved
            did = uuid.uuid4().hex[:16]
            self.decisions[did] = {"df": df, "arm": int(d.arm[0]), "price": float(d.price[0]), "algo": algorithm,
                                   "propensity": float(d.propensity[0]), "explored": bool(d.explored[0]),
                                   "applied_reward": None, "resolved": False, "t": time.time(),
                                   "oracle_margins": self.oracle.margins_over_tiers(df)[0]}
            while len(self.decisions) > self.max_cache:
                self.decisions.popitem(last=False)
            self.stats["decisions"] += 1
            self.stats["explored"] += int(d.explored[0])
            arm = int(d.arm[0])
            lo, hi = (guardrails or {}).get("floor", saved[0]), (guardrails or {}).get("ceiling", saved[1])
            return {
                "decision_id": did, "algorithm": algorithm, "tier_index": arm, "tier_label": pol.labels[arm],
                "price": round(float(d.price[0]), 2), "base_rate": float(d.base_rate[0]),
                "expected_conversion": float(d.conversion[0]), "expected_net_margin": float(d.expected_margin[0]),
                "score": float(d.chosen_score[0]), "propensity": float(d.propensity[0]), "explored": bool(d.explored[0]),
                "guardrails": {"floor": lo, "ceiling": hi},
                "arms": [{"tier_index": k, "label": pol.labels[k], "price": round(float(d.base_rate[0] * (1 + pol.mult[k])), 2),
                          "expected_margin": float(d.mean[0, k]), "score": float(d.score[0, k]),
                          "uncertainty": float(d.std[0, k]), "probability": float(d.probs[0, k]),
                          "allowed": bool(d.valid[0, k])} for k in range(pol.K)]}

    # ---------------------------------------------------------------- feedback
    def feedback(self, decision_id: str, booked: bool, cancelled: bool = False, realized_revenue: float | None = None,
                 final: bool = True) -> dict:
        with self.lock:
            rec = self.decisions.get(decision_id)
            if rec is None:
                raise KeyError(decision_id)
            pol = self.get_policy(rec["algo"])
            df = rec["df"]
            price = rec["price"]
            if cancelled and not booked:
                raise ValueError("a session cannot be cancelled if it was not booked")
            revenue = float(realized_revenue) if realized_revenue is not None else price
            room, inv = df["room_type"].iloc[0], float(df["remaining_inventory_pct"].iloc[0])
            if not final and booked:                              # pending: use c_hat now, correct when it resolves
                chat = float(self.cancel_model.predict(df, [price])[0])
            else:
                chat = float(cancelled)
            reward = float(net_margin(revenue, int(booked), chat, inv, room, self.cfg))
            norm = float(reward_scale([room], self.cfg)[0])
            first = rec["applied_reward"] is None
            if first:
                pol.update(df, [rec["arm"]], [reward / norm], booked=[int(booked)])
                self.stats["feedbacks"] += 1
                self.stats["bookings"] += int(booked)
                m = rec["oracle_margins"]
                self.stats["regret"] += float(m.max() - m[rec["arm"]])
                self.stats["oracle_margin"] += float(m.max())
                self.stats["margin"] += reward
            else:
                delta = reward - rec["applied_reward"]
                if hasattr(pol, "correct"):
                    pol.correct(df, [rec["arm"]], [delta / norm])
                self.stats["margin"] += delta
            if final and booked and not rec["resolved"]:
                self.cancel_model.update(df, [price], [int(cancelled)])
                self.stats["cancellations"] += int(cancelled)
                rec["resolved"] = True
            self.stats["revenue"] += (revenue * int(booked) * (1 - float(final and cancelled))) - \
                (rec.get("revenue_applied", 0.0))
            rec["revenue_applied"] = revenue * int(booked) * (1 - float(final and cancelled))
            rec["applied_reward"] = reward
            self.events.append({"t": time.time(), "decision_id": decision_id, "algo": rec["algo"], "arm": rec["arm"],
                                "price": price, "booked": int(booked), "cancelled": int(cancelled), "reward": reward,
                                "propensity": rec["propensity"], "final": final, "correction": not first,
                                "ctx": df.iloc[0].to_dict()})
            saved = False
            if self.persist and self.stats["feedbacks"] % self.checkpoint_every == 0:
                self.save_checkpoints()
                saved = True
            return {"updated": True, "status": "corrected" if not first else ("resolved" if final else "pending"),
                    "reward": reward, "algorithm": rec["algo"], "n_updates": pol.n_updates, "checkpoint_saved": saved}

    def save_checkpoints(self) -> list[str]:
        with self.lock:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
            out = []
            for a, p in self.policies.items():
                path = self.ckpt_dir / f"{a}.pt"
                torch.save(p.state_dict(), path)
                out.append(str(path))
            return out

    # ---------------------------------------------------------------- Bayesian optimisation
    def bayes_optimize(self, room_type: str, observations: list[dict], acquisition: str = "EI", beta: float | None = None,
                       q: int | None = None, price_min: float | None = None, price_max: float | None = None,
                       n_grid: int = 120) -> dict:
        g = self.cfg["rooms"][room_type]
        lo = float(price_min if price_min is not None else g["floor"])
        hi = float(price_max if price_max is not None else g["ceiling"])
        opt = GPPriceOptimizer(lo, hi, self.cfg)
        if len(observations) >= 2:
            se = [o.get("std_error") for o in observations]
            opt.fit([o["price"] for o in observations], [o["reward"] for o in observations],
                    noise_var=[x ** 2 for x in se] if all(x is not None for x in se) else None)
        sug = opt.suggest(acquisition, beta, q)
        out = {"room_type": room_type, "acquisition": acquisition, "next_prices": [round(float(p), 2) for p in sug["prices"]],
               "acquisition_value": sug["acq_value"], "strategy": sug["strategy"], "n_observations": len(observations),
               "bounds": [lo, hi], "device": str(opt.device)}
        if opt.model is not None:
            c = opt.posterior_curve(n=n_grid, acq=acquisition, beta=beta)
            out["curve"] = {k: [float(x) for x in c[k]] for k in ("grid", "mu", "sigma", "lower", "upper", "acq")}
            out["best_observed"], out["argmax_mu"] = c["best_observed"], c["argmax_mu"]
        return out

    # ---------------------------------------------------------------- metrics
    def live_ope(self, algo: str | None = None, min_events: int = 60) -> dict | None:
        """IPS / DR value of the *current* policy computed from the live feedback log (propensity-weighted)."""
        with self.lock:
            ev = [e for e in self.events if not e["correction"] and (algo is None or e["algo"] == algo)]
            if len(ev) < min_events:
                return None
            algo = algo or ev[-1]["algo"]
            ev = [e for e in ev if e["algo"] == algo]
            if len(ev) < min_events:
                return None
            df = pd.DataFrame([e["ctx"] for e in ev])
            arms = np.array([e["arm"] for e in ev])
            r = np.array([e["reward"] for e in ev])
            pol = self.get_policy(algo)
            probs = pol.select(df).probs
            q = fit_reward_model(df, arms, r / reward_scale(df["room_type"], self.cfg), pol.K) * \
                reward_scale(df["room_type"], self.cfg)[:, None]
            est = ope_estimates(arms, r, np.array([e["propensity"] for e in ev]), probs, q)
            est.update(algorithm=algo, n_events=len(ev), source="live")
            return est

    def metrics_summary(self) -> dict:
        with self.lock:
            s = dict(self.stats)
            n = max(s["decisions"], 1)
            ope = self.live_ope()
            if ope is None:
                ope = {"source": "unavailable (need >= 60 logged feedback events)", "ips": None, "dr": None}
            return {"cumulative_revenue": s["revenue"], "cumulative_net_margin": s["margin"],
                    "cumulative_regret": s["regret"], "decisions": s["decisions"], "feedback_events": s["feedbacks"],
                    "bookings": s["bookings"], "cancellations": s["cancellations"],
                    "exploration_ratio": s["explored"] / n, "exploitation_ratio": 1 - s["explored"] / n,
                    "conversion_rate": s["bookings"] / max(s["feedbacks"], 1),
                    "regret_note": "regret is measured against the simulator oracle (only available in simulation)",
                    "off_policy_evaluation": ope}
