# Price elasticity: simulated and causal

## Definitions
```
point:  ε(x) = (∂D̂/∂p) · (p / D̂)
arc:    ε = [ΔD / mean(D)] / [Δp / mean(p)]      for Δp in ±5%, ±10%, ±15%
```
`src/elasticity/simulator.py` computes the point value with a central difference over ±5%, because tree demand curves are
step functions with zero or undefined local slopes. Perturbed prices are clipped to the observed support of
`price / competitor ADR` (0.5th to 99.5th percentile).

## Why naive regression fails
Historical prices rise when demand is expected to be high (season, events, low inventory). A regression of `log D` on
`log p` mixes that effect with the guest's price response, and estimates demand as far less price-sensitive than it is.

## Double Machine Learning (`src/elasticity/causal_validator.py`)
```
Y = log(D + 0.5),  T = log p
Ỹ = Y − Ê[Y|X],    T̃ = T − Ê[T|X]          (gradient boosting, 5 contiguous time-block folds)
Ỹ = θ(x) · T̃ + e,  θ(x) = φ(x)ᵀγ
```
`φ(x)` holds channel × lead-bucket cells, room type, event intensity and season.

## Results (test set, against `true_elasticity_oracle`)
| Estimator | Mean (truth −1.75) | Bias | MAE | RMSE | % negative |
|---|---|---|---|---|---|
| Naive OLS, pooled | −0.60 | +1.15 | 1.15 | 1.35 | 100% |
| Naive OLS, by segment | −0.67 | +1.08 | 1.08 | 1.27 | 100% |
| **Stage 1 simulated (monotonic NN)** | −1.60 | +0.15 | **0.16** | **0.21** | 100% |
| Causal DML | −1.53 | +0.22 | 0.25 | 0.33 | 99.98% |

Confounding bias reduction against segment-level naive OLS: DML 80%, Stage 1 simulated 86%.

## What to take from this
- **Stage 1 beats DML here.** The network sees the same confounders and its functional form matches the simulator.
  On real data, where the true shape is unknown, DML is the independent check; a large disagreement between the two
  should block a release.
- **DML is still biased toward zero by about 0.22.** The logging policy also reacts to a hidden demand shock that is
  not in `X`. No amount of cross-fitting removes unobserved confounding; randomized price tests or instruments do.
- **The confidence intervals are too optimistic.** The true segment mean falls inside the 95% bootstrap interval in only
  1 of 12 segments. The intervals measure sampling noise around a biased estimate, with nuisance models held fixed.
  Do not read them as "the truth is in here".

## Plausibility diagnostics
For every estimator the report gives the share of negative values, the share within (−6, 0), the inelastic share and
the 5th/50th/95th percentiles. Elasticity gets more negative with lead time and is ordered Corporate < Direct < OTA in
magnitude, matching the simulator.

Outputs: `outputs/evaluations/elasticity_eval_report.json`, `elasticity_segments.csv`, plots `06` and `07`.
