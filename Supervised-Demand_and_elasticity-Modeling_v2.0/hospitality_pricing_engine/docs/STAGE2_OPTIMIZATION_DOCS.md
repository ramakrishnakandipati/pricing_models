# Stage 2: Constrained price optimization

## Objectives
With `sold = min(D̂(p,x), inventory)`, commission `κ`, servicing cost `c` and room capacity `C`:

| Objective | Formula |
|---|---|
| `profit` | `(p(1−κ) − c) · sold` |
| `revpar` | `p · sold / C` |
| `net_revpar` | `p(1−κ) · sold / C` |

For a single context `κ` and `C` are constants, so `revpar` and `net_revpar` always choose the **same price**.
They differ only in a portfolio, where segments carry different commissions.

## Guardrails
Applied in priority order. A rule that would empty the feasible interval is relaxed (moved as close as higher rules
allow) and listed in `bounds.relaxed`.

| Priority | Rule | Default |
|---|---|---|
| 1 | Cost floor | `c / (1−κ) × 1.05` |
| 2 | Brand floor / ceiling | 0.60× / 1.80× list rate |
| 3 | Channel parity | OTA ≥ Direct ≥ Corporate |
| 4 | Step cap | ±20% of current price |
| 5 | Competitor band | 0.75 to 1.35 × competitor ADR |

In the single-context API parity applies only when `parity_reference_price` is supplied (the Direct rate for an OTA or
Corporate request, the OTA rate for a Direct request). In the portfolio it is a joint constraint, and there the priority
above does not hold: a parity pair is dropped (and reported) if the other guardrails leave the two ranges apart.

## Single-context solver (`price_optimizer.py`)
1. Evaluate the model on 121 prices across the feasible interval.
2. Build a monotone PCHIP interpolant of demand and refine around the best grid point with bounded Brent.
3. Keep whichever of the two candidates scores higher on the model itself.

`optimize_batch` is the vectorised grid-only version used by the evaluations.

## Portfolio solver (`portfolio_optimizer.py`)
```
max Σ_k value_k(p_k)   s.t.  Σ_k D̂_k(p_k) ≤ R,   lo_k ≤ p_k ≤ hi_k,   parity
```
- A bisection on the Lagrange multiplier over the grid gives the warm start; SLSQP refines it.
- Portfolio values are totals in currency. RevPAR is reported by dividing by total room capacity.
- **Shadow price** = `[V(R+δ) − V(R−δ)] / 2δ`, `δ = max(1, 0.02R)`: the value of one more room. It is 0 when capacity is slack.
- **Infeasible case:** if demand exceeds `R` even at all price ceilings, the response has `feasible=false`, prices at
  ceilings, sales rationed proportionally and `shadow_price_per_room=null` (undefined, not zero).

## Results (champion model)
| Check | Result |
|---|---|
| Single-context convergence (n=300) | 100% |
| Optimality gap vs 500-point brute force | 0.00% at p95 and max (the solver is marginally better on average) |
| Single-request latency p50 / p95 / p99 | 6.1 / 7.3 / 8.0 ms |
| Batch (3,000 contexts) | about 0.3 s, 0.1 ms each |
| Portfolio cases feasible (n=60) | 90% |
| Portfolio convergence (feasible cases) | 100% |
| Portfolio latency p50 / p95 | 58 to 135 / 124 to 315 ms across runs |
| Shadow price: non-negative, zero when slack, positive when binding | 100% each |

Latencies are from one Windows workstation and vary run to run.

### Guardrail activation (3,000 contexts)
| Step cap | Inventory | Competitor band | Brand floor | Relaxed | Any active |
|---|---|---|---|---|---|
| 54.5% | 40.4% | 14.0% | 0.4% | 0% | 89.1% |

### Price-change audit
Mean absolute change 15.8%; 55.5% of prices go up and 43.6% down; none exceeds the 20% cap. The median absolute change
**is** the cap, so the step cap, not the model, decides the size of most moves. Before production use, review whether
±20% per day is acceptable; a tighter cap lowers both risk and lift.
