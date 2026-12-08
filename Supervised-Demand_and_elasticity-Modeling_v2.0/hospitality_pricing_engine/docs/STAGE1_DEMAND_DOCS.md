# Stage 1: Supervised demand modeling

Estimate `D̂(p, x)`, the expected unconstrained booking requests at price `p` in context `x`, with `∂D̂/∂p ≤ 0`.

## Data
One row is property × room type × channel × stay date × lead-time snapshot: 4 × 3 × 3 × 730 days × 3 = 78,840 rows.
The target `demand` is unconstrained requests (Poisson around the structural mean times a hidden log-normal shock).
Inventory is not applied to the target; Stage 2 applies it. A real deployment would need unconstraining of censored sales.

The data-generating process, in `src/data/generator.py`:

```
D(p, x) = A(x) · exp(−β(x) · (p / comp − 1))        ε(p, x) = −β(x) · p / comp
```

## Features (`src/data/pipeline.py`)
| Group | Features |
|---|---|
| Price (constrained −1) | `offered_adr`, `price_to_comp` |
| Calendar | `dow`, `is_weekend`, `doy_sin`, `doy_cos`, `season_index` |
| Booking state | `lead_time`, `remaining_inventory`, `capacity`, `trailing_demand` |
| Market | `competitor_adr`, `event_intensity` |
| Identity | property, room type and channel indicators |

- `trailing_demand` is the 28-day mean of the same series over stay dates strictly before the booking snapshot.
- Commission and servicing cost are excluded: guests do not see them, so they must not move predicted demand.
- `remaining_inventory` does not enter the true demand curve. It is a feature because historical pricing reacts to it (a confounder).
- Splits are chronological on stay date: train 55,080 / validation 11,880 / test 11,880.

## Models
| Model | Objective | How monotonicity is enforced |
|---|---|---|
| Log-log ridge | squared error on `log(D+0.5)` | price coefficients bounded `≤ 0` (`scipy.optimize.lsq_linear`), smearing correction |
| XGBoost | `count:poisson`, `hist`, CUDA | `monotone_constraints = −1` on both price features |
| LightGBM | `poisson` | `monotone_constraints`, method `basic` |
| Monotonic NN | Poisson NLL, `torch.amp` on CUDA | structural, below |

```
log D̂ = f(x) − softplus(g(x)) · (h(z) − h(1)),   z = p / comp
h(z)  = softplus(w0)·z + Σ softplus(v_k) · tanh(softplus(a_k)·z + b_k)
```
The context network never sees price, and every weight on the price path passes through softplus, so `h` is increasing
and `∂D̂/∂p ≤ 0` holds everywhere, not only on audited points.

**Devices.** XGBoost and the network train on CUDA when available. LightGBM is probed with a tiny GPU fit; the installed
build has no GPU tree learner, so it runs on CPU. All inference runs on CPU for low single-request latency.

## Results (test set)
| Model | RMSE | MAE | MAPE (D>0) | R² | WQL | Calib. slope | Violations | RMSE vs true curve |
|---|---|---|---|---|---|---|---|---|
| Log-log ridge | 4.18 | 3.16 | 40.8% | 0.647 | 0.1813 | 0.934 | 0.0% | 2.05 |
| XGBoost | 3.71 | 2.82 | 37.2% | 0.721 | 0.1594 | 0.989 | 0.0% | 0.88 |
| LightGBM | 3.70 | 2.82 | 37.1% | 0.724 | 0.1589 | 0.988 | 0.0% | 0.83 |
| **Monotonic NN** | **3.64** | **2.78** | **36.4%** | **0.731** | **0.1564** | 0.988 | 0.0% | **0.55** |
| XGBoost unconstrained (control) | 3.72 | 2.82 | 37.2% | 0.721 | 0.1596 | 0.993 | **1.22%** | 0.88 |

Observed-demand errors are close across models because Poisson noise and the hidden shock set a floor. The distance
to the true curve separates them much more clearly.

The unconstrained control violates monotonicity in 1.22% of price pairs, and 98.8% of audited contexts have at least one
violation. A violation anywhere on a curve can create a false optimum.

**Caveat.** The simulator's demand is exponential in the price ratio, a shape the network represents almost exactly.
Its margin over the tree models will not necessarily carry over to real data.

## Slices (champion)
WQL is highest for Suite (0.195), Corporate (0.177) and 91d+ lead (0.170). These are the lowest-volume segments, where
relative Poisson noise is largest. Full tables are in `outputs/evaluations/stage1_eval_report.json`.

## Evaluation definitions
- **WQL:** pinball loss at q = 0.1, 0.5, 0.9 of Poisson quantiles around the point forecast, divided by total demand.
- **Calibration:** slope and intercept of realized on predicted, plus decile reliability.
- **Monotonicity audit:** 1,000 contexts × 50 prices (0.6 to 1.5 × competitor ADR), all `i<j` pairs, tolerance 1e-7.
- **Champion rule:** lowest validation WQL among candidates with 0.0% validation violations. Test data is not used.
