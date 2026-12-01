# Two-Stage Supervised Demand & Elasticity Pricing System (Hospitality)

**Stage 1** learns a GPU-accelerated, *monotonic* price-response model `D(p, x)` (booking conversion).
**Stage 2** turns it into prices: `p* = argmax (p(1 - tau) - c_v) * D(p, x)` with business guardrails, and a
joint multi-room / multi-channel solver under a shared inventory cap, rate parity and tier spreads.
Served by a Flask REST API and a 5-tab Streamlit workbench.

## Quick start

```bash
pip install -r requirements.txt

python data/generate_synthetic_data.py          # 150k quotes -> data/processed/{train,val,test}.parquet
python src/pipeline/train_and_evaluate.py       # trains 5 models, writes metrics, models and 5 plots (~15 s on GPU)

python api/app.py                               # Flask API  -> http://localhost:5000
streamlit run ui/streamlit_app.py               # Workbench  -> http://localhost:8501

python tests/verify_e2e.py                      # API + UI smoke / contract tests (65 checks)
```

The UI works without the API (it falls back to running the same Flask app in-process); the badge
in the header shows which mode is active. Hardware is auto-detected: CUDA when available, CPU otherwise.

## Architecture

```
config/config.yaml              hyper-parameters, guardrails, room specs, ports
data/generate_synthetic_data.py confounded quote/booking simulator
src/utils/   device.py (GPU/CPU, CuPy/NumPy backend)  metrics.py  features.py  truth.py  pricing.py
src/models/  constrained_glm.py  monotonic_gbdt.py  monotonic_nn.py  model_registry.py  base.py
src/optimization/price_optimizer.py   grid search + SLSQP portfolio solver
src/pipeline/train_and_evaluate.py    train -> evaluate -> persist -> plot
api/app.py   ui/streamlit_app.py   tests/verify_e2e.py
```

### Stage 1 - how monotonicity (dD/dp <= 0) is enforced

All price features are derived from one price (`quoted_adr`, `price_ratio_vs_comp = p/comp`,
`discount_from_rack = 1 - p/rack`) so they never contradict each other.

| Model | Mechanism |
|---|---|
| Constrained GLM | `scipy` L-BFGS-B, bounds `beta <= 0` on every price term (ADR, ratio, ln-ratio, ln-ratio x segment/channel/last-minute/event/loyalty flags) and `>= 0` on discount; L2 penalty. Closed-form elasticity `eps = p * dlogit/dp * (1 - D)` (= `beta_p p (1-D)` for a single coefficient). |
| Monotonic XGBoost | `tree_method="hist"`, `device="cuda"` (CPU fallback), `monotone_constraints` = -1 on ADR & ratio, +1 on discount. |
| Monotonic LightGBM | Same constraints (`intermediate` method); multi-threaded CPU by default (`use_gpu` flag in config). |
| PyTorch `MonotonicDemandNet` | Price enters through weights `-|W|`, then non-decreasing `softplus`, then non-negative weights `|W|`, plus a linear skip `-|v| p`; context goes through an unconstrained MLP giving the intercept and a hidden shift, so elasticity varies by segment/channel/lead-time. Trained with AMP on CUDA. |
| Unconstrained XGBoost | Baseline showing why constraints matter. |

Design note: the NN uses `|.|` rather than `softplus`/`exp` re-parameterisation. With `softplus` the
price weights collapsed towards zero early in training (confounded gradients) and could not recover;
`|.|` keeps a non-vanishing gradient while giving the same exact sign guarantee.

### Stage 2 - solvers

* **Grid search** (`/optimize_price`): every candidate price in $1 steps is scored in a single batched
  forward pass (CuPy for the argmax when CUDA + CuPy are installed, NumPy otherwise).
* **Portfolio SLSQP** (`/optimize_portfolio`): 3 room tiers x 2 channels = 6 prices, objective
  `sum Q (p(1-tau) - c_v) D`, with `sum Q D <= C_avail`, `p_Direct <= p_OTA`, and
  `p_Suite >= 1.25 p_Deluxe >= 1.25^2 p_Standard`. Uses analytic-structure gradients, multi-start
  and a trust-constr fallback; reports the shadow price of a room (`dProfit/dC`) and the uncapped optimum.
  Piecewise-constant tree models have no usable gradient for SLSQP, so GBDT requests are solved on the
  smooth NN/GLM surrogate (the response says so in `model_used` / `note`). If capacity cannot be
  rationed even at ceiling prices the response is flagged `capacity_feasible: false`.

## Data & confounding

Historical `quoted_adr` is raised with occupancy and local events (plus an unobserved demand shock known to
revenue managers), while **true** conversion falls with price at segment-specific rates (Leisure -1.7,
Group -1.2, Corporate -0.8 / -1.2 last-minute log-elasticity; OTA more elastic; loyal guests and events
less elastic) with convex tail. 12% of quotes are randomized price tests (A/B), which is what makes the price
effect identifiable at all - without any exogenous price variation no model can recover it. The true
probability is stored so counterfactual lift can be scored against ground truth.

## Results (held-out last 15% of stay dates)

| Model | ROC-AUC | Log-loss | Brier | ECE | Monotonicity violations % | Counterfactual lift vs historical % |
|---|---|---|---|---|---|---|
| Constrained GLM | 0.6871 | 0.4984 | 0.1621 | 0.0070 | 0.00 | +2.79 |
| Monotonic XGBoost | 0.6862 | 0.4991 | 0.1625 | 0.0057 | 0.00 | +5.36 |
| Monotonic LightGBM | 0.6858 | 0.4991 | 0.1625 | 0.0064 | 0.00 | +6.47 |
| PyTorch Monotonic NN | 0.6866 | 0.4986 | 0.1621 | 0.0054 | 0.00 | **+7.61** |
| Unconstrained XGBoost | 0.6860 | 0.4991 | 0.1625 | 0.0071 | **18.75** | +1.51 |
| *Oracle (true demand)* | 0.7005 | 0.4921 | - | - | - | *+13.28 (ceiling)* |

Reading the table: predictive metrics are nearly identical across models, so accuracy alone cannot tell the
unconstrained model is wrong; the monotonicity audit and the decision-level revenue lift can. Lift is scored
with the **true** demand curve, with prices clipped to guardrails (0.6x-1.8x competitor ADR). Numbers vary slightly
with seed/hardware.

## API (http://localhost:5000)

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/health` | status, device (`cuda`/`cpu`), GPU name, loaded model versions |
| `GET /api/v1/models` | models, validation metrics, feature schema |
| `POST /api/v1/predict_demand` | `D(p,x)`, elasticity, room-nights for `price` or `prices[]` |
| `POST /api/v1/optimize_price` | Stage 2 single-quote: `p*`, conversion, profit, baseline, lift %, full curves |
| `POST /api/v1/optimize_portfolio` | Stage 2 multi-room/channel under `capacity` with parity & tier constraints |
| `POST /api/v1/elasticity_grid` | helper for the UI heatmaps |

Every response carries `inference_ms`; errors are JSON (`400 validation_error` with field messages, `404`, `500`).

```bash
curl -X POST http://localhost:5000/api/v1/optimize_price -H "Content-Type: application/json" -d '{
  "model": "pytorch_nn", "room_type": "Deluxe", "booking_channel": "OTA", "segment": "Leisure",
  "lead_time_days": 21, "occupancy_pct": 0.82, "is_local_event": 1,
  "commission": 0.15, "variable_cost": 35, "price_min": 120, "price_max": 420 }'
```

Context fields (all optional with defaults): `room_type`, `booking_channel`, `segment`, `lead_time_days`,
`length_of_stay`, `day_of_week`, `is_local_event`, `occupancy_pct`, `loyalty_tier`, `comp_median_adr`,
`rooms_available`, `booking_pace_7d`, `rack_rate`. If `historical_price` is omitted the baseline is the
confounded rule a manager would have used (rate rises with occupancy and events).

## Streamlit tabs

1. **Live Dynamic Pricer** - KPI cards, demand curve, profit curve with `p*`, elasticity along the grid.
2. **Multi-Room & Capacity** - capacity slider re-solves live; capacity sweep shows shadow pricing lifting all rates while parity holds.
3. **Elasticity Explorer** - lead-time x occupancy heatmap; Direct vs OTA and Leisure vs Corporate comparisons.
4. **Model Benchmark & Audit** - metric table/bars and the saved diagnostic plots.
5. **API Playground & Telemetry** - GPU/CPU telemetry, health and a JSON request tester.

## Outputs

`outputs/models/` (`glm.pkl`, `xgboost*.json`, `lightgbm.txt`, `pytorch_nn.pt`, `encoder.pkl`, `metadata.json`) ·
`outputs/plots/01-05_*.png` · `outputs/logs/training_metrics.json`, `training.log`, `api.log`.
Generated data and model artifacts are git-ignored; regenerate with the commands above.

## Notes & limitations

* Synthetic data: absolute numbers are illustrative; the point is the behaviour under confounding.
* Tree models extrapolate flat beyond observed prices, so guardrails matter (the plots shade the region above the ceiling).
* No probability recalibration step is applied; ECE is below 0.01 for all models on this data.
* CuPy is optional (`cupy-cuda12x`); without it the batch argmax runs on NumPy, which is already sub-5 ms for a few hundred candidates.
