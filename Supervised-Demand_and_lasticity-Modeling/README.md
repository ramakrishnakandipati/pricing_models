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

python tests/verify_e2e.py                      # API + UI smoke / contract tests (71 checks)
python scripts/capture_screenshots.py           # optional: regenerate outputs/screenshots/ (needs `pip install playwright`)
```

The UI works without the API (it falls back to running the same Flask app in-process); the badge
in the header shows which mode is active. Hardware is auto-detected: CUDA when available, CPU otherwise.

## Architecture

```
config/config.yaml              hyper-parameters, guardrails, room specs, ports
data/generate_synthetic_data.py confounded quote/booking simulator
scripts/capture_screenshots.py    Playwright screenshots of every tab -> outputs/screenshots/
ui/flow_tab.py                  Tab 6 (end-to-end flows)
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

## Streamlit workbench (6 tabs)

1. **Live Dynamic Pricer** - KPI cards, demand curve, profit curve with `p*`, elasticity along the grid.
2. **Multi-Room & Capacity** - capacity slider re-solves live; capacity sweep shows shadow pricing lifting all rates while parity holds.
3. **Elasticity Explorer** - lead-time x occupancy heatmap; Direct vs OTA and Leisure vs Corporate comparisons.
4. **Model Benchmark & Audit** - metric table/bars and the saved diagnostic plots.
5. **API Playground & Telemetry** - GPU/CPU telemetry, health and a JSON request tester.
6. **End-to-End Flow** - three flows x two worked examples, per-stage metrics and an overall scoreboard (below).

The app uses a dark theme (`.streamlit/config.toml`). Full-page screenshots of every tab live in
[`outputs/screenshots/`](outputs/screenshots) and are regenerated with `python scripts/capture_screenshots.py`.

| Tab | Screenshot |
|---|---|
| 1 Live Dynamic Pricer | ![](outputs/screenshots/01_live_dynamic_pricer.png) |
| 2 Multi-Room & Capacity | ![](outputs/screenshots/02_multi_room_capacity.png) |
| 3 Elasticity Explorer | ![](outputs/screenshots/03_elasticity_explorer.png) |
| 4 Model Benchmark & Audit | ![](outputs/screenshots/04_model_benchmark_audit.png) |
| 5 API Playground & Telemetry | ![](outputs/screenshots/05_api_playground_telemetry.png) |

## End-to-end flows (Tab 6)

The tab opens with the pipeline and its headline metric per stage:

`1 Data` 150,000 quotes, 22.8% conversion, corr(price, occupancy) 0.52 ->
`2 Features` 21 context + 3 price features ->
`3 Stage 1` AUC 0.687, ECE 0.005 ->
`4 Audit` 0% monotonicity violations (constrained) vs 18.7% (unconstrained) ->
`5 Stage 2` +7.6% revenue lift (oracle ceiling +13.3%) ->
`6 Serve` Flask + Streamlit on CUDA/CPU.

Each flow below is walked stage by stage for two examples; every number is computed live through the API
(or the in-process fallback). Values shown are from the reference run and vary slightly with seed/hardware.

### Flow A - single-quote dynamic pricing
Stages: input & guardrails -> feature encoding -> Stage 1 demand at the historical price (4 models) -> monotonicity audit
(price sweep inside guardrails) -> Stage 2 grid search -> decision & latency.

| | A1 Soft weekday, leisure, Direct | A2 Event weekend, last-minute corporate, OTA |
|---|---|---|
| Historical rule price -> `p*` (NN) | $133 -> **$152** | $340 -> **$375** |
| Lift vs historical (NN) | +1.6% | +1.2% |
| Model agreement on `p*` (4 models) | $19 spread, mean $156 | $11 spread, mean $368 |
| Audit: price steps where D rises | monotonic models 0/33; unconstrained **7/33** | monotonic 0/57; unconstrained **10/57** |
| Flow cost | 13 API calls, ~200 ms | 13 API calls, ~160 ms |

### Flow B - capacity-constrained portfolio
Stages: stay-date demand -> Stage 1 surrogate demand per cell -> uncapped optimum vs inventory -> joint SLSQP solve ->
constraint audit (parity, tier spread) -> business impact.

| | B1 Soft Tuesday, 120 rooms | B2 Sold-out event Saturday, 35 rooms |
|---|---|---|
| Bookings if uncapped vs capacity | 44.5 vs 120 (slack) | 91.8 vs 35 (**binding**) |
| Shadow price of a room | $0 | **$178** |
| Expected profit | $5,364 (equal to uncapped) | $11,651 (uncapped $16,271 is unsellable) |
| Average rate vs uncapped optimum | +0.0% | **+73.2%** (scarcity premium) |
| Constraint audit | parity + tier spread PASS | parity + tier spread PASS (both at exactly 1.25x) |
| Flow cost | 2 calls, ~390 ms | 2 calls, ~790 ms |

### Flow C - monotonicity guard (constrained vs unconstrained)
Stages: context -> price-response curves of all five models vs ground truth -> monotonicity audit -> each model's chosen
price -> decision quality scored with the **true** demand curve -> verdict.

| | C1 Peak leisure, Deluxe via OTA | C2 Mid-week corporate, Standard Direct |
|---|---|---|
| True optimum | $239 | $167 |
| Monotonic NN `p*` / true lift | $239 / +81.3% | $189 / +5.2% |
| Unconstrained XGB `p*` / true lift | $249 / +79.9% | **$251 / -33.9%** (GLM and XGBoost also -33.9%) |
| Best model (true lift) | Monotonic NN +81.3% | LightGBM +7.2% |
| Audit | constrained models PASS; unconstrained has rising steps | same |

Reading C honestly: in C1 the historical price ($336) is so far above the optimum that almost any sensible model
wins (+76% to +81%), so the unconstrained baseline is only 1.4 pp behind the best. In C2 the picture is mixed:
GLM, XGBoost and the unconstrained model all choose the $251 ceiling and lose 33.9% of profit, because their
curves stay flat or rise at high prices (tree models extrapolate flat), while LightGBM (+7.2%) and the NN (+5.2%)
stay near the $167 optimum. Monotonicity removes the *rising* segments (0 violations) but does not by itself
guarantee a good price - guardrails and model choice still matter.

### Overall metrics
| Metric | Value |
|---|---|
| Stage 1 best ROC-AUC | 0.687 (oracle 0.700) |
| Monotonicity violations | 0% for all 4 constrained models vs 18.7% baseline |
| Best counterfactual revenue lift | +7.6% (NN) = 57% of the +13.3% attainable |
| API round trips in the tab | 40, ~107 ms average per call |
| End-to-end checks | 71/71 checks pass (`tests/verify_e2e.py`) |

| Flow A | Flow B | Flow C |
|---|---|---|
| ![](outputs/screenshots/06a_flow_single_quote.png) | ![](outputs/screenshots/06b_flow_capacity_portfolio.png) | ![](outputs/screenshots/06c_flow_monotonicity_guard.png) |

## Presentation

A 52-slide deck (`presentation/Two_Stage_Pricing_System.pptx`) covers the end-to-end flow, documentation overview, all five models
compared across metrics and flows, overall / flow-level / stage-level metrics, the Streamlit screenshots told as a story,
an appendix, a table of contents and a glossary with abbreviations. It is built from live metrics - see
[`presentation/README.md`](presentation/README.md); rebuild with `python presentation/build_deck.py`.

## Outputs

`outputs/models/` (`glm.pkl`, `xgboost*.json`, `lightgbm.txt`, `pytorch_nn.pt`, `encoder.pkl`, `metadata.json`) ·
`outputs/plots/01-05_*.png` · `outputs/screenshots/*.png` (UI) · `outputs/logs/training_metrics.json`, `training.log`, `api.log`.
Generated data and model artifacts are git-ignored; regenerate with the commands above.

## Notes & limitations

* Synthetic data: absolute numbers are illustrative; the point is the behaviour under confounding.
* Tree models extrapolate flat beyond observed prices, so guardrails matter (the plots shade the region above the ceiling).
* No probability recalibration step is applied; ECE is below 0.01 for all models on this data.
* CuPy is optional (`cupy-cuda12x`); without it the batch argmax runs on NumPy, which is already sub-5 ms for a few hundred candidates.
