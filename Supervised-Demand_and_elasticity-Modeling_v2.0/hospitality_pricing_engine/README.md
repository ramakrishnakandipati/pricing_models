# Hospitality Pricing Engine

Two-stage dynamic room pricing: a monotone supervised demand model, an elasticity module with a causal cross-check, and
a constrained price optimizer, served by Flask and Streamlit. Data is synthetic with a known demand curve.

## Commands
Run from this folder. Tested with Python 3.12 on Windows with an RTX 3090.

```bash
pip install -r requirements.txt
python run_pipeline.py                      # data -> train -> elasticity -> optimize -> eval -> plots
pytest tests/test_e2e_flow.py -v            # end-to-end and API verification
python api/app.py                           # Flask API on http://127.0.0.1:5000
streamlit run frontend/streamlit_app.py     # UI on http://localhost:8501
```
Options: `python run_pipeline.py --quick` (small run), `--cpu` (force CPU), `--output-dir DIR`.
For CUDA, install the PyTorch build that matches your driver from pytorch.org before the other requirements.

Run the pipeline first: the API, UI and tests use its artifacts. The UI calls the API if it is running and otherwise
runs it in-process. Restart the API after retraining.

## Headline results (simulator)
| Item | Value |
|---|---|
| Champion | monotonic neural network, test WQL 0.156, 0% monotonicity violations |
| Elasticity MAE | naive 1.08, DML 0.25, Stage 1 0.16 |
| Single-quote solve p95 | 7 to 15 ms across runs |
| Contribution profit lift | +12.4% (off-policy: IPS +10.0%, DR +8.7%) |
| Regret vs oracle policy | 0.55% |

These are not real-world forecasts. See the limits in `docs/EVALUATION_FRAMEWORK.md`.

## End-to-end flows

`1. Input -> 2. Demand (Stage 1) -> 3. Elasticity -> 4. Guardrails -> 5. Optimisation (Stage 2) -> 6. True outcome`

Tab 6 of the app traces three flows, two examples each. "True" values come from the simulator's known demand curve. The examples are hand-picked to show behaviour, so judge performance by the test-set metrics. Solve times vary from run to run. Regenerate with `python -m src.evaluation.flows`.

### Flow 1: Single-quote pricing

- **Example 1: City Centre, Standard, OTA: priced above market.** Ordinary November Friday, 21 days out. We charge \$205 against a \$180 competitor with 30 rooms left.
- **Example 2: Beach Resort, Suite, Direct: event week, few rooms.** Summer Saturday with a local event, 5 days out. Only 4 suites left and we charge \$480 against \$560.

| Stage / metric | Example 1 | Example 2 |
|---|---|---|
| **1. Input** | | |
| Current price ($) | 205.00 | 480.00 |
| Competitor rate ($) | 180.00 | 560.00 |
| Price / competitor | 1.14 | 0.86 |
| Rooms left | 30.00 | 4.00 |
| Lead time (days) | 21 | 5 |
| **2. Demand (Stage 1)** | | |
| Predicted demand at current price | 21.00 | 25.95 |
| True demand at current price | 20.85 | 26.23 |
| Demand error (%) | 0.72 | -1.05 |
| Curve monotonicity violations | 0 | 0 |
| **3. Elasticity** | | |
| Model elasticity | -2.44 | -0.62 |
| DML elasticity | -2.11 | -0.47 |
| True elasticity | -2.70 | -0.73 |
| Model abs. error | 0.26 | 0.11 |
| DML abs. error | 0.59 | 0.26 |
| **4. Guardrails** | | |
| Price floor ($) | 164.00 | 420.00 |
| Floor set by | step_cap | competitor_band |
| Price ceiling ($) | 243.00 | 576.00 |
| Ceiling set by | competitor_band | step_cap |
| Relaxed guardrails | none | none |
| **5. Optimisation (Stage 2)** | | |
| Recommended price ($) | 175.56 | 576.00 |
| Price change (%) | -14.36 | 20.00 |
| Expected rooms sold | 30.00 | 4.00 |
| Expected profit ($) | 3,358.78 | 1,889.88 |
| Active guardrails | inventory | inventory, step_cap |
| Gap to 500-point search (%) | 0.00 | 0.00 |
| Solve time (ms) | 15.40 | 14.37 |
| **6. True outcome** | | |
| True profit at current price ($) | 2,837.82 | 1,517.40 |
| True profit at recommended price ($) | 3,358.78 | 1,889.88 |
| True profit change (%) | 18.36 | 24.55 |
| Best achievable price ($) | 177.46 | 576.00 |
| Regret vs best achievable (%) | 1.33 | 0.00 |

![Single-quote pricing](outputs/screenshots/06a_flow_single_quote.png)

### Flow 2: Portfolio with shared inventory

- **Example 1: City Centre, 2 room types x 3 channels: spare rooms.** Six rates priced together against 200 shared rooms.
- **Example 2: City Centre, 3 room types x 3 channels: scarce rooms.** Nine rates priced together against 110 shared rooms.

| Stage / metric | Example 1 | Example 2 |
|---|---|---|
| **1. Input** | | |
| Rates priced together | 6 | 9 |
| Shared rooms | 200.00 | 110.00 |
| Mean current price ($) | 212.66 | 277.64 |
| **2. Demand (Stage 1)** | | |
| Predicted demand at current prices | 96.06 | 120.62 |
| True demand at current prices | 99.64 | 124.63 |
| Total demand error (%) | -3.59 | -3.21 |
| Mean abs. error per rate (%) | 3.22 | 2.86 |
| **3. Elasticity** | | |
| Mean model elasticity | -1.41 | -1.38 |
| Mean DML elasticity | -1.43 | -1.33 |
| Mean true elasticity | -1.63 | -1.54 |
| Model mean abs. error | 0.22 | 0.17 |
| DML mean abs. error | 0.20 | 0.21 |
| **4. Guardrails** | | |
| Mean price floor ($) | 170.95 | 223.19 |
| Mean price ceiling ($) | 255.19 | 333.16 |
| Parity violations in result | 0 | 0 |
| Relaxed constraints | none | none |
| **5. Optimisation (Stage 2)** | | |
| Mean recommended price ($) | 178.06 | 293.70 |
| Expected demand | 131.08 | 110.00 |
| Inventory binding | no | yes |
| Feasible | yes | yes |
| Value of one more room ($) | 0.00 | 45.18 |
| Expected profit ($) | 15,305.34 | 21,621.17 |
| Solve time (ms) | 47.71 | 267.59 |
| **6. True outcome** | | |
| True demand at recommended prices | 141.56 | 111.52 |
| True profit at current prices ($) | 14,972.67 | 19,718.64 |
| True profit at recommended prices ($) | 16,391.19 | 21,578.97 |
| True profit change (%) | 9.47 | 9.43 |
| Regret vs best achievable (%) | 0.00 | 0.96 |

![Portfolio with shared inventory](outputs/screenshots/06b_flow_portfolio.png)

### Flow 3: Guardrail conflicts and rate parity

- **Example 1: Competitor crashes its rate: step cap beats competitor band.** Competitor drops to \$150 while we charge \$260. The 20% daily cap and the competitor band cannot both hold. Both prices are above the range the model was trained on, so the curve stops short of them and the demand error is larger.
- **Example 2: OTA quote with a Direct rate of \$215: parity floor.** The OTA rate may not undercut the \$215 Direct rate.

| Stage / metric | Example 1 | Example 2 |
|---|---|---|
| **1. Input** | | |
| Current price ($) | 260.00 | 220.00 |
| Competitor rate ($) | 150.00 | 180.00 |
| Price / competitor | 1.73 | 1.22 |
| Rooms left | 30.00 | 30.00 |
| Lead time (days) | 21 | 21 |
| **2. Demand (Stage 1)** | | |
| Predicted demand at current price | 7.08 | 17.61 |
| True demand at current price | 6.09 | 17.11 |
| Demand error (%) | 16.15 | 2.94 |
| Curve monotonicity violations | 0 | 0 |
| **3. Elasticity** | | |
| Model elasticity | -2.38 | -2.56 |
| DML elasticity | -1.52 | -2.11 |
| True elasticity | -2.96 | -2.90 |
| Model abs. error | 0.59 | 0.34 |
| DML abs. error | 1.45 | 0.79 |
| **4. Guardrails** | | |
| Price floor ($) | 208.00 | 215.00 |
| Floor set by | step_cap | parity |
| Price ceiling ($) | 208.00 | 243.00 |
| Ceiling set by | step_cap | competitor_band |
| Relaxed guardrails | competitor_band | none |
| **5. Optimisation (Stage 2)** | | |
| Recommended price ($) | 208.00 | 215.00 |
| Price change (%) | -20.00 | -2.27 |
| Expected rooms sold | 11.65 | 18.67 |
| Expected profit ($) | 1,977.98 | 2,693.58 |
| Active guardrails | step_cap | parity |
| Gap to 500-point search (%) | 0.00 | 0.00 |
| Solve time (ms) | 9.21 | 12.29 |
| **6. True outcome** | | |
| True profit at current price ($) | 1,342.00 | 2,538.74 |
| True profit at recommended price ($) | 1,871.48 | 2,636.92 |
| True profit change (%) | 39.45 | 3.87 |
| Best achievable price ($) | 208.00 | 215.00 |
| Regret vs best achievable (%) | 0.00 | 0.00 |

![Guardrail conflicts and rate parity](outputs/screenshots/06c_flow_guardrails_parity.png)

### Overall metrics: worked examples

| Metric | Single-quote pricing | Portfolio with shared inventory | Guardrail conflicts and rate parity | All six |
|---|---|---|---|---|
| Examples | 2 | 2 | 2 | 6 |
| Mean demand error (%) | 0.88 | 3.04 | 9.54 | 4.49 |
| Mean elasticity abs. error | 0.19 | 0.19 | 0.46 | 0.28 |
| True profit before ($) | 4,355.22 | 34,691.31 | 3,880.74 | 42,927.26 |
| True profit after ($) | 5,248.66 | 37,970.16 | 4,508.40 | 47,727.21 |
| True profit change (%) | 20.51 | 9.45 | 16.17 | 11.18 |
| Regret vs best achievable (%) | 0.85 | 0.55 | 0.00 | 0.53 |
| Examples that gained profit | 2 | 2 | 2 | 6 |
| Slowest solve (ms) | 15.40 | 267.59 | 12.29 | 267.59 |

### Overall metrics: full test set

| Stage | Metric | Value |
|---|---|---|
| 2. Demand (Stage 1) | Test WQL | 0.16 |
| 2. Demand (Stage 1) | Monotonicity violations (%) | 0.00 |
| 3. Elasticity | Model MAE | 0.16 |
| 3. Elasticity | DML MAE | 0.25 |
| 3. Elasticity | Naive regression MAE | 1.08 |
| 5. Optimisation (Stage 2) | Single-quote p95 (ms) | 14.48 |
| 5. Optimisation (Stage 2) | Portfolio p95 (ms) | 314.85 |
| 5. Optimisation (Stage 2) | Portfolio cases feasible (%) | 90.00 |
| 6. True outcome | Profit lift (%) | 12.38 |
| 6. True outcome | Gross RevPAR lift (%) | 13.47 |
| 6. True outcome | Regret vs oracle policy (%) | 0.55 |
| 6. True outcome | Doubly robust lift (%) | 8.70 |
| 6. True outcome | Profit lift with parity, same moment (%) | 12.91 |

![Overall metrics](outputs/screenshots/06d_flow_overall_metrics.png)

## Screenshots

Recapture with the app running: `python scripts/capture_screenshots.py` (needs Playwright and Chromium).

### 1. Pipeline and Stage 1
![1. Pipeline and Stage 1](outputs/screenshots/01_pipeline_stage1.png)

### 2. Elasticity and causal audit
![2. Elasticity and causal audit](outputs/screenshots/02_elasticity_audit.png)

### 3. Price optimization studio
![3. Price optimization studio](outputs/screenshots/03_price_studio.png)

### 4. Portfolio optimizer
![4. Portfolio optimizer](outputs/screenshots/04_portfolio.png)

### 5. Evaluation scorecard
![5. Evaluation scorecard](outputs/screenshots/05_scorecard.png)

## Layout
```
configs/config.yaml   all settings
src/                  data, models, elasticity, optimizer, evaluation, visualization, utils
api/                  Flask app and request validation
frontend/             Streamlit app
tests/                pytest suite
scripts/              screenshot capture
docs/                 stage docs, evaluation method, API spec, 16-slide deck
outputs/              generated: models, plots, evaluations, screenshots, logs, data
```

## Things to know
- LightGBM runs on CPU unless your build has the GPU tree learner; the fallback is automatic and logged.
- `revpar` and `net_revpar` give the same single-context price (commission is a constant there).
- A portfolio can be infeasible under the guardrails; check `feasible`.
- The headline lift excludes channel parity. With parity it is 0.7 to 4.5 points lower, depending on how rows are paired.
- Model files are loaded with `joblib`, which can execute code. Only load artifacts you produced.

## Docs
[Stage 1](docs/STAGE1_DEMAND_DOCS.md) · [Elasticity](docs/ELASTICITY_DOCS.md) · [Stage 2](docs/STAGE2_OPTIMIZATION_DOCS.md) ·
[Evaluation](docs/EVALUATION_FRAMEWORK.md) · [API](docs/API_SPEC.md) · [Deck](docs/PRESENTATION_DECK.md) · [PowerPoint](presentation/README.md)
