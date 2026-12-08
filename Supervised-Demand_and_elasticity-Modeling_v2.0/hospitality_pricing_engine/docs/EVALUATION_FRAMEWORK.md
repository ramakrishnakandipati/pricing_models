# Evaluation framework

```mermaid
flowchart LR
    D[Data + oracle] --> S1[Stage 1 eval] --> E[Elasticity eval] --> S2[Stage 2 eval] --> E2E[E2E counterfactual] --> T[API and flow tests]
```

| Layer | Question | Main metrics | Report |
|---|---|---|---|
| Stage 1 | Is demand predicted well and monotone? | RMSE, MAE, MAPE, R², WQL, calibration, slices, violation rate | `stage1_eval_report.json` |
| Elasticity | Is the price response right? | bias, MAE, RMSE vs truth, sign rate, bootstrap CIs | `elasticity_eval_report.json` |
| Stage 2 | Is the solver correct and safe? | convergence, gap, latency, guardrail rates, shadow prices | `stage2_eval_report.json` |
| End to end | Does the policy earn more? | oracle lift, IPS, DR, regret | `e2e_eval_report.json` |
| System | Does the service behave? | contract, validation, edge cases, latency SLA | `pytest` |

## Avoiding self-grading
A policy chosen by `D̂` must not be scored by `D̂`: the optimizer exploits the model's errors. Recommended prices are
therefore scored by `true_demand_oracle`, which no model sees.

## Counterfactual estimators
- **Oracle:** `sold = min(D_true(p*, x), inventory)`; baseline is the logged historical price.
- **Kernel IPS (self-normalised):** `V = Σ w_i r_i / Σ w_i`, `w_i = K_h(u_i − u*_i) / f(u_i | x_i)`, `u = price/comp`,
  weights clipped at the 99th percentile.
- **Doubly robust:** `V = mean r̂(x, p*) + Σ w_i (r_i − r̂(x_i, p_i)) / Σ w_i`.
- **Regret:** value of the oracle-optimal policy under the same guardrails minus the pipeline's value.

## Results (11,880 test rows)
| Optimised for | Gross RevPAR | Net RevPAR | Profit | Occupancy | ADR | Regret |
|---|---|---|---|---|---|---|
| profit | +13.47% | +13.11% | +12.38% | +4.4 pts | −3.5% | 0.55% |
| revpar / net_revpar | +13.87% | +13.53% | +12.13% | +5.2 pts | −5.8% | about 0.6% |

- The pipeline captures 95% of the gain the oracle policy achieves under the same guardrails.
- Against rule-priced rows only (price tests removed) profit lift is +12.24%.
- By channel, profit lift: OTA +18.5%, Direct +10.6%, Corporate +6.5% (Corporate prices rise).
- Profit regret by Stage 1 model: network 0.55%, LightGBM 1.41%, XGBoost 1.56%, unconstrained XGBoost 1.72%, GLM 1.92%.

### Off-policy cross-check
| IPS lift | DR lift | Oracle lift | Effective sample size |
|---|---|---|---|
| +9.95% | +8.70% | +12.38% | 950 of 11,880 |

IPS and DR agree with the oracle on direction and rough size but read 2.4 to 3.7 points lower. Only logged prices near
the recommendation carry weight (about 8% of the data), and kernel smoothing adds bias. With real data there is no
oracle, so plan on estimates of this precision and confirm with an A/B test.

## Channel parity (OTA ≥ Direct ≥ Corporate)
Each Direct/OTA/Corporate triple is solved jointly (`src/evaluation/parity_eval.py`). Profit lift:

| View | Without parity | With parity | Cost | Baseline already breaks parity |
|---|---|---|---|---|
| Same moment: identical context per channel | +13.64% | +12.91% | 0.7 pts | 0% |
| Matched test rows (headline sample) | +12.38% | +7.90% | 4.5 pts | 71% of triples |

- **Same moment** is the better measure of what parity costs: parity applies to rates shown at the same time for the
  same stay. Its baseline is the noiseless rule price, so its level differs from the headline.
- **Matched test rows** pairs rows that differ in lead time and competitor ADR, and compares a compliant policy with a
  baseline that mostly is not. Treat +7.90% as a conservative floor, not as the cost of parity.
- Corporate loses most: same-moment lift falls from +7.1% to +4.8%; OTA is almost unchanged.
- Each channel is capped by the full remaining inventory here; shared capacity is not modelled in this backtest.
- A parity pair is dropped where guardrail bounds make it impossible (2.6% of matched triples, 0% same moment).

## Limits
- **The headline lift does not apply channel parity.** See the parity section above for its cost.
- All lift is measured inside a synthetic market with no competitor reaction, no cross-room or cross-channel
  substitution, no booking-curve dynamics between snapshots and no censoring of the demand target.
- Per-row KPIs use `min(expected demand, inventory)`, which is slightly optimistic compared with the expectation of the minimum.
- "Occupancy" is rooms sold per snapshot-segment divided by room capacity, not calendar occupancy.

## Release gates (`tests/test_e2e_flow.py`)
Champion has zero violations · DML bias below naive bias · p95 optimality gap < 0.5% · no jump beyond the step cap ·
flow check passes · profit lift positive · API p95 under 1,000 ms.
