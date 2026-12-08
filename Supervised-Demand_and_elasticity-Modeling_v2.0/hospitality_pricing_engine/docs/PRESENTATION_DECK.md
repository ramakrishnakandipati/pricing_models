# Two-Stage Hotel Pricing: executive and technical deck

All results come from a synthetic market with a known demand curve. They show the method works; they are not a forecast
of real hotel revenue.

---

## Slide 1: The decision we automate
- One rate per property × room type × channel × stay date, updated as bookings arrive.
- Four properties, three room types, three channels.
- Outcome in simulation: **+12.4% contribution profit** over historical pricing.

**Speaker notes:** Lead with the decision, not the model. Say "in simulation" every time the number is quoted.

---

## Slide 2: Business case
- Historical rules react to season and occupancy but not to how price-sensitive each segment is.
- The same price move has a very different effect on OTA and Corporate guests.
- Commission makes gross revenue a poor target: OTA keeps 82% of the rate.

| Channel | True elasticity range | Simulated profit lift |
|---|---|---|
| Corporate | about −0.8 to −1.2 | +6.5% (prices up) |
| Direct | about −1.4 to −2.1 | +10.6% |
| OTA | about −2.0 to −3.0 | +18.5% |

**Speaker notes:** The value comes from treating segments differently.

---

## Slide 3: Two-stage architecture
```mermaid
flowchart LR
    X[Context x] --> S1[Stage 1<br/>demand D̂ p,x<br/>monotone]
    S1 --> EL[Elasticity<br/>+ causal check]
    S1 --> S2[Stage 2<br/>constrained optimizer]
    G[Guardrails, cost, commission, inventory] --> S2
    S2 --> API[Flask API] --> UI[Streamlit]
```
```
p* = argmax_{p ∈ Ω(x)} Objective(p, D̂(p, x), x)
```
**Speaker notes:** Separating prediction from decision lets revenue managers change objectives and guardrails without retraining.

---

## Slide 4: Data and ground truth
- 78,840 rows over two years, chronological split.
- Truth: `D(p,x) = A(x)·exp(−β(x)(p/comp − 1))`.
- Historical price is confounded: it follows season, events, inventory and a hidden demand shock.
- 10% of rows are randomized price tests.

**Speaker notes:** A known truth is what lets us measure elasticity error and regret. Real data cannot do that.

---

## Slide 5: Stage 1 models and monotonicity
- Log-log ridge, XGBoost (CUDA), LightGBM, PyTorch monotonic network (CUDA).
- Hard constraint `∂D̂/∂p ≤ 0`.
```
log D̂ = f(x) − softplus(g(x)) · h(p/comp),   h increasing
```
**Speaker notes:** Without the constraint a model can claim that raising price sells more rooms, and the optimizer will act on it.

---

## Slide 6: Stage 1 evaluation
| Model | Test WQL | R² | Violations | Error vs true curve |
|---|---|---|---|---|
| GLM | 0.181 | 0.647 | 0% | 2.05 |
| XGBoost | 0.159 | 0.721 | 0% | 0.88 |
| LightGBM | 0.159 | 0.724 | 0% | 0.83 |
| **Network (champion)** | **0.156** | **0.731** | 0% | **0.55** |
| Unconstrained control | 0.160 | 0.721 | 1.22% | 0.88 |

**Speaker notes:** The constraint costs nothing in accuracy. The network's lead partly reflects the smooth shape of the simulator.

---

## Slide 7: Price elasticity and Double ML
```
ε = (∂D̂/∂p)(p/D̂)
DML: (log D − Ê[log D|X]) = θ(x)·(log p − Ê[log p|X]) + e
```
- Simulated elasticity reads the demand model.
- DML is an independent estimate that strips out observed confounders.

**Speaker notes:** Two methods that fail in different ways give a useful disagreement alarm.

---

## Slide 8: Elasticity evaluation
| Estimator | Mean (truth −1.75) | MAE |
|---|---|---|
| Naive OLS | −0.67 | 1.08 |
| Causal DML | −1.53 | 0.25 |
| Stage 1 simulated | −1.60 | 0.16 |

- DML removes 80% of the naive bias; some remains from the hidden shock.
- The truth is inside DML's 95% interval in only 1 of 12 segments.

**Speaker notes:** Naive regression would tell us guests barely care about price. Do not oversell the intervals: they exclude hidden-confounder bias.

---

## Slide 9: Stage 2 optimization and guardrails
Priority: cost floor → brand floor/ceiling → parity → ±20% step → competitor band.
Relaxations are reported, never silent.

**Speaker notes:** The priority order is a business policy. Ask the commercial team to confirm it.

---

## Slide 10: Inventory-coupled portfolio
```
max Σ value_k(p_k)  s.t.  Σ D̂_k(p_k) ≤ R,  parity
shadow price λ ≈ [V(R+δ) − V(R−δ)] / 2δ
```
- λ is the value of one more room: a floor for accepting group or discount business.
- If even ceiling prices cannot hold demand under R, the result is marked infeasible and λ is undefined.

**Speaker notes:** Explain λ as the opportunity cost of a room.

---

## Slide 11: Stage 2 solver and guardrail evaluation
| Metric | Result |
|---|---|
| Convergence | 100% |
| Gap vs 500-point brute force | 0.00% |
| Single-request p95 | 7 to 15 ms across runs |
| Portfolio p95 | 124 to 315 ms across runs |
| Step cap active | 54.5% |
| Inventory active | 40.4% |

**Speaker notes:** The step cap decides more than half of the moves. It is the most consequential business setting.

---

## Slide 12: End-to-end lift and regret
| Metric | Lift |
|---|---|
| Gross RevPAR | +13.5% |
| Net RevPAR | +13.1% |
| Contribution profit | +12.4% |
| Occupancy | +4.4 pts |
| ADR | −3.5% |

- Regret versus the oracle policy: **0.55%** (95% of achievable gain captured).
- Off-policy estimates: IPS +10.0%, doubly robust +8.7%.
- These figures exclude channel parity. With parity: +12.9% vs +13.6% like for like; +7.9% on the strictest (matched-row) test.

**Speaker notes:** Off-policy estimates are what we would have in real life, and they read lower. Competitors do not react in this simulation.

---

## Slide 13: Why model quality matters
| Stage 1 model | Profit regret |
|---|---|
| Network | 0.55% |
| LightGBM | 1.41% |
| XGBoost | 1.56% |
| Unconstrained XGBoost | 1.72% |
| GLM | 1.92% |

**Speaker notes:** Models with nearly identical accuracy on observed demand differ about threefold in lost profit. Judge pricing models on the price curve.

---

## Slide 14: System architecture
```
run_pipeline.py ──> outputs/{models, evaluations, plots, logs}
                          │
                 Flask API (validation, JSON logs, latency)
                          │
                 Streamlit (5 tabs; in-process fallback)
GPU: XGBoost + PyTorch on RTX 3090; LightGBM on CPU; inference on CPU
```
**Speaker notes:** The full pipeline retrains and re-evaluates in under a minute on this workstation.

---

## Slide 15: Governance and drift monitoring (proposed, not yet built)
| Signal | Trigger |
|---|---|
| Forecast WQL, weekly | 15% worse than release |
| Calibration slope | outside 0.9 to 1.1 |
| Feature drift (PSI) on price ratio, lead time, competitor ADR | above 0.2 |
| Stage 1 vs DML elasticity | gap above 0.5 in any segment |
| Guardrail relaxations | above 1% of quotes |
| Monotonicity audit | any violation blocks release |

- Keep randomized price tests running: they are the defence against hidden confounding.
- Log every quote with model version, bounds and propensity.
- Revenue managers can override; overrides are logged and reviewed.

**Speaker notes:** Be clear that these are proposals. Today the repository has release tests, not live monitoring.

---

## Slide 16: A/B rollout roadmap
```mermaid
flowchart LR
    A[Shadow mode<br/>4 weeks] --> B[One property<br/>±5% cap] --> C[Randomized A/B<br/>±10% cap] --> D[All properties<br/>cap reviewed]
```
- Unit of randomization: property × stay date (switchback), to limit spillover through shared inventory.
- Primary metric: contribution profit per available room. Guardrail metrics: occupancy, cancellations, parity breaches.
- Size the test with a power analysis on real variance before starting.
- Stop rule: guardrail metric breach, or profit down beyond the pre-agreed margin.

**Speaker notes:** The ask is approval for shadow mode. No lift claim should leave the company before the A/B result.
