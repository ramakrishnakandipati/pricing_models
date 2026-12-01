"""Regenerate README.md from live metrics, plots and Playwright screenshots.

    python scripts/update_readme.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
M_PATH = ROOT / "output" / "metrics" / "metrics.json"


def md_table(df: pd.DataFrame, fmt: dict[str, str] | None = None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, int)) and not isinstance(v, bool) and pd.notna(v):
                cells.append(fmt.get(c, "{:.3f}").format(v))
            else:
                cells.append("-" if (isinstance(v, float) and pd.isna(v)) or v is None else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def img(path: Path, alt: str, width: int = 900) -> str:
    return f'<img src="{path.relative_to(ROOT).as_posix()}" alt="{alt}" width="{width}">'


def flow_section(m: dict) -> str:
    sys.path.insert(0, str(ROOT))
    from src.pipeline import flows
    from src.pipeline.model_store import ModelStore
    F = flows.compute_all(ModelStore(), m)
    (ROOT / "output" / "metrics" / "flow_examples.json").write_text(json.dumps(F, indent=2, default=float), encoding="utf-8")
    ov = F["overall"]
    out = ["## End-to-end flow (worked examples with metrics at every stage)", "",
           "The Streamlit **End-to-End Flow** tab traces four flows through two examples each; the same numbers are shown here.", "",
           "### Overall metrics", "",
           md_table(pd.DataFrame([
               {"Metric": "Elasticity RMSE: Biased XGBoost -> OrthoIV", "Value": f"{ov['rmse_biased']:.3f} -> {ov['rmse_orthoiv']:.3f} (-{ov['rmse_reduction_pct']:.0f}%)"},
               {"Metric": "Bias %: Biased XGBoost / OrthoIV", "Value": f"{ov['bias_biased_pct']:+.1f}% / {ov['bias_orthoiv_pct']:+.1f}%"},
               {"Metric": "OrthoIV 95% CI coverage", "Value": f"{100 * ov['ci_coverage_orthoiv']:.1f}%"},
               {"Metric": "Refutations passed", "Value": ov["refutations_passed"]},
               {"Metric": "RevPAR lift vs historical: causal / biased", "Value": f"{ov['revpar_lift_causal_pct']:+.2f}% / {ov['revpar_lift_biased_pct']:+.2f}%"},
               {"Metric": "Net profit lift (causal, network-wide)", "Value": f"{ov['profit_lift_causal_pct']:+.2f}%"},
               {"Metric": "Worked examples: mean |error| OrthoIV / Biased", "Value": f"{ov['mean_example_abs_error_orthoiv']:.3f} / {ov['mean_example_abs_error_biased']:.3f}"},
               {"Metric": "Worked examples: mean profit regret OrthoIV / Biased", "Value": f"{ov['mean_example_regret_causal_pct']:.1f}% / {ov['mean_example_regret_biased_pct']:.1f}%"},
               {"Metric": "Promo X-Learner RMSE; decisions correct", "Value": f"{ov['xlearner_rmse']:.3f}; {ov['promo_decisions_correct']}"}])),
           "", "### Flow 1 - session -> causal elasticity -> demand curve -> best price", ""]
    for ex in F["pricing"]:
        s_ = ex["session"]
        out += [f"**Example {ex['name']}** - {s_['room_tier']}, {s_['channel']}, lead {s_['lead_time_days']}d, "
                f"{'Business' if s_['is_business'] else 'Leisure'}, loyalty {s_['loyalty_tier']}; true elasticity **{ex['true_eps']:.2f}**, true best price **${ex['best_price_true']:.0f}**", "",
                md_table(pd.DataFrame(ex["models"])[["model", "eps", "lo", "hi", "abs_error", "chosen_price", "profit_regret_pct"]].rename(columns={
                    "model": "Model", "eps": "eps", "lo": "CI lo", "hi": "CI hi", "abs_error": "|err|", "chosen_price": "Chosen price $",
                    "profit_regret_pct": "Profit regret %"}), {"Chosen price $": "{:.0f}", "Profit regret %": "{:.1f}"}), ""]
    out += ["### Flow 2 - property scenario -> constrained optimiser -> Historical vs Biased vs Causal", ""]
    for sc in F["property"]:
        p = sc["scenario"]
        out += [f"**Scenario {sc['name']}** - rooms left {list(p['inventory'].values())}, competitors x{p['comp_mult']}, demand x{p['demand_mult']}, OTA {p['ota']:.0%}, occupancy {p['occ']:.0%}; solver `{sc['status']}` in {sc['solve_ms']:.0f} ms", "",
                md_table(pd.DataFrame(sc["policies"])[["policy", "revpar", "adr", "occupancy", "net_margin", "net_profit", "revpar_lift_pct", "profit_lift_pct"]].rename(columns={
                    "policy": "Policy", "revpar": "RevPAR $", "adr": "ADR $", "occupancy": "Occ.", "net_margin": "Net margin", "net_profit": "Net profit $",
                    "revpar_lift_pct": "RevPAR lift %", "profit_lift_pct": "Profit lift %"}),
                         {"Occ.": "{:.1%}", "Net margin": "{:.1%}", "Net profit $": "{:,.0f}", "RevPAR $": "{:.2f}", "ADR $": "{:.2f}", "RevPAR lift %": "{:+.2f}", "Profit lift %": "{:+.2f}"}), ""]
    out += ["### Flow 3 - promo targeting: CATE -> break-even test -> decision", ""]
    pr = pd.DataFrame([{"Example": e["name"], "True CATE": e["tau_true"], "X-Learner": e["tau_xlearner"], "Causal Forest": e["tau_forest"],
                        "Forest CI": f"[{e['forest_ci95'][0]:.2f}, {e['forest_ci95'][1]:.2f}]", "Break-even": e["breakeven"], "Decision": e["decision"],
                        "True margin change $/booking": e["true_margin_gain_per_booking"], "Correct": "yes" if e["decision_correct"] else "NO"} for e in F["promo"]])
    out += [md_table(pr, {"True margin change $/booking": "{:+.2f}"}), "", "### Flow 4 - serving latency (API business logic, in-process)", "",
            md_table(pd.DataFrame(F["serving"])[["endpoint", "example", "ms"]].rename(columns={"example": "Example", "ms": "Latency ms"}), {"Latency ms": "{:.1f}"}), ""]
    return chr(10).join(out)


def build(m: dict) -> str:
    hw, bench, tim, dg = m["hardware"], m["gpu_benchmark"], m["timings_s"], m["diagnostics"]
    el = pd.DataFrame(m["elasticity"])
    el_t = el[["model", "mae", "rmse", "bias", "bias_pct", "wrong_sign_pct", "ci_coverage_95"]].rename(columns={
        "model": "Model", "mae": "MAE", "rmse": "RMSE", "bias": "Bias", "bias_pct": "Bias %", "wrong_sign_pct": "Wrong-sign %",
        "ci_coverage_95": "95% CI cover"})
    promo = pd.DataFrame(m["promo_cate"])[["model", "rmse", "mae", "corr"]].rename(columns={"model": "Model", "rmse": "RMSE", "mae": "MAE", "corr": "Corr"})
    sim = pd.DataFrame(m["pricing_simulation"])
    sim_t = sim[["policy", "revpar", "adr", "occupancy", "net_margin", "net_profit", "revpar_lift_pct", "profit_lift_pct"]].rename(columns={
        "policy": "Policy", "revpar": "RevPAR $", "adr": "ADR $", "occupancy": "Occ.", "net_margin": "Net margin",
        "net_profit": "Net profit/night $", "revpar_lift_pct": "RevPAR lift %", "profit_lift_pct": "Profit lift %"})
    er = pd.DataFrame(m["erupt"])[["policy", "erupt_revenue", "erupt_se", "erupt_lift_pct", "oracle_expected_revenue"]].rename(columns={
        "policy": "Policy", "erupt_revenue": "ERUPT rev/session", "erupt_se": "s.e.", "erupt_lift_pct": "ERUPT lift %",
        "oracle_expected_revenue": "Structural exp. rev"})
    ref_rows = []
    for r in m["refutations"]:
        for k, lab, val in (("placebo", "Placebo treatment", "placebo_mean_eps"), ("random_common_cause", "Random common cause", "refuted_mean_eps"),
                            ("subset", "Subset (80%)", "subset_mean_eps")):
            ref_rows.append({"Model": r["model"], "Test": lab, "Original eps": r["original_mean_eps"], "Refuted eps": r[k][val],
                             "p-value": r[k]["p_value"], "Passed": "yes" if r[k]["passed"] else "NO"})
    ref_t = md_table(pd.DataFrame(ref_rows)) if ref_rows else "_Refutation skipped in this run._"
    hw_rows = pd.DataFrame([
        {"Item": "GPU", "Value": f"{hw['device_name']} ({hw['vram_gb']} GB, CC {hw.get('compute_capability')})"},
        {"Item": "CUDA / PyTorch", "Value": f"{hw.get('cuda_version')} / {hw['torch']}"},
        {"Item": "DeepIV fit (2+2 epochs, 120k rows), CPU vs CUDA", "Value": f"{bench.get('deepiv_fit_cpu_s')} s vs {bench.get('deepiv_fit_cuda_s', 'n/a')} s ({bench.get('deepiv_speedup_x', 'n/a')}x)"},
        {"Item": "XGBoost 400 trees depth 8 on 11 features, CPU vs CUDA (small tabular data: GPU launch overhead dominates)", "Value": f"{bench.get('xgboost_400_trees_cpu_s')} s vs {bench.get('xgboost_400_trees_cuda_s', 'n/a')} s ({bench.get('xgboost_speedup_x', 'n/a')}x)"},
        {"Item": "PyTorch 4096x4096 matmul x10, CPU vs CUDA", "Value": f"{bench.get('torch_matmul_4096x10_cpu_s')} s vs {bench.get('torch_matmul_4096x10_cuda_s', 'n/a')} s ({bench.get('matmul_speedup_x', 'n/a')}x)"},
        {"Item": "Dataset generation (GPU, vectorised)", "Value": f"{tim.get('data_generation')} s for {dg['n_sessions']:,} sessions"},
    ])
    tim_t = pd.DataFrame([{"Stage": k, "Seconds": v} for k, v in tim.items()])
    plots = sorted((ROOT / "output" / "plots").glob("*.png"))
    shots = sorted((ROOT / "output" / "screenshots").glob("*.png"))
    st_shots = [p for p in shots if p.name.startswith("streamlit_")]
    api_shots = [p for p in shots if p.name.startswith("api_")]
    headline = sim.set_index("policy")
    causal_key = next((k for k in headline.index if k.startswith("Causal ML Pricing (OrthoIV")), None)
    biased_key = next((k for k in headline.index if k.startswith("Biased")), None)
    bx = el.set_index("model")
    sentence = (f"Biased XGBoost recovers elasticity with RMSE **{bx.loc['Biased XGBoost', 'rmse']:.2f}** "
                f"({bx.loc['Biased XGBoost', 'wrong_sign_pct']:.0f}% of sessions get a wrong-signed estimate) while OrthoIV reaches RMSE "
                f"**{bx.loc['OrthoIV', 'rmse']:.3f}** with {100 * (bx.loc['OrthoIV', 'ci_coverage_95'] or 0):.0f}% CI coverage. ")
    if causal_key and biased_key:
        sentence += (f"Priced through the constrained optimiser and scored under ground-truth demand, causal pricing changes RevPAR by "
                     f"**{headline.loc[causal_key, 'revpar_lift_pct']:+.1f}%** and net profit by **{headline.loc[causal_key, 'profit_lift_pct']:+.1f}%** "
                     f"versus historical RMS, whereas biased-ML pricing changes RevPAR by **{headline.loc[biased_key, 'revpar_lift_pct']:+.1f}%**.")

    out = f"""# Hospitality Causal Pricing & Heterogeneous Elasticity Engine

> GPU-accelerated causal ML for hotel revenue management: **DML, Causal Forests, Meta-Learners, OrthoIV and a PyTorch DeepIV** estimate
> heterogeneous price elasticity that survives hidden demand shocks, then feed a **constrained revenue/profit optimiser**
> served through a **Flask REST API** and a **Streamlit control plane**.
>
> _Auto-generated by `scripts/update_readme.py` on {time.strftime('%Y-%m-%d %H:%M')} from `output/metrics/metrics.json`._

## Executive overview

Legacy RMS systems raise rates when an *unlogged* demand shock (conventions, flight disruptions, weather) hits. Historical logs therefore show
**higher price with higher demand** - the classic endogeneity trap - and standard supervised ML learns a flat or *positive* price effect.
This repo simulates {dg['n_sessions']:,} booking sessions from a structural DGP with **known ground-truth elasticity**
(`eps*(X) = -1.40 + 0.65*Business + 0.45*exp(-lead/15) - 0.35*OTA - 0.15*loyalty`), so every estimator can be benchmarked against the truth.

{sentence}

**What to read from the results (honest caveats)**
- DML / Causal Forest correct for *observed* confounders X but **cannot remove bias from the hidden shock U**: they retain an upward bias here
  (Cov(ln P, U) = {dg['cov_lnP_U']:.3f}). Instruments are required: OrthoIV and DeepIV use the exogenous labour-cost and competitor-outage shifters.
- DeepIV's band is a Stage-2 ensemble spread, not a formal confidence interval, so its nominal coverage is lower than OrthoIV's.
- LightGBM's GPU tree learner is not compiled into the stock Windows wheel; the code probes for it and falls back to CPU automatically
  (XGBoost, CatBoost and PyTorch run on CUDA).
- ERUPT on a single randomised experiment is noisy (see its standard error); the *structural expected revenue* column is the noise-free comparison.

## Architecture

```mermaid
flowchart LR
    subgraph DATA[Data layer]
        G[GPU structural DGP<br/>generator.py] --> OBS[(Observational PMS logs<br/>80%)]
        G --> EXP[(Randomised price experiment<br/>20%)]
    end
    subgraph MODELS[Causal models - GPU]
        OBS --> B[Biased XGB / LGBM]
        OBS --> DML[LinearDML / NonParamDML / CausalForestDML]
        OBS --> ML[S / T / X / R meta-learners]
        OBS --> IV[OrthoIV + PyTorch DeepIV<br/>MDN stage 1 + structural stage 2]
        DML --> REF[Refutation:<br/>placebo, random cause, subset]
        IV --> REF
        EXP --> ERUPT[ERUPT policy evaluation]
    end
    subgraph OPT[Prescriptive layer]
        DML --> SOL[Constrained solver<br/>DP + SLSQP]
        IV --> SOL
        B --> SOL
        SOL --> CF[Counterfactual: Historical vs Biased vs Causal]
    end
    SOL --> API[Flask REST API]
    IV --> API
    ML --> API
    API --> UI[Streamlit 6-tab control plane]
    SOL --> UI
    UI --> PW[Playwright screenshots]
    API --> PW
    PW --> RD[README.md]
```

```mermaid
sequenceDiagram
    participant R as run_all.py
    participant T as train_evaluate
    participant S as Flask + Streamlit
    participant P as Playwright
    R->>T: generate 150k sessions, fit all models, refute, optimise
    T-->>R: output/models, metrics, plots
    R->>S: launch background servers
    R->>P: capture_screenshots.py (every tab + API)
    P-->>R: output/screenshots/*.png
    R->>R: update_readme.py, verify_e2e.py
    R->>S: terminate servers
```

## GPU hardware & runtime benchmarks

{md_table(hw_rows)}

{md_table(tim_t, {'Seconds': '{:.1f}'})}

## Causal elasticity results (held-out randomised sessions, n = {dg['n_experiment']:,})

{md_table(el_t, {'Bias %': '{:+.1f}', 'Wrong-sign %': '{:.1f}'})}

Instrument strength: partial F = **{dg['instrument_strength']['partial_F']:,.0f}**, partial R2 = **{dg['instrument_strength']['partial_R2']:.2f}**.
Slope of log-demand on log relative price: raw logs **{dg['raw_slope_obs']:+.2f}**, X-adjusted observational **{dg['relative_slope_obs']:+.2f}**,
randomised experiment **{dg['relative_slope_experiment']:+.2f}** (truth {dg['mean_true_elasticity']:+.2f}).

### Refutation
{ref_t}

### Promo CATE (meta-learners vs causal forest)
{md_table(promo)}

{flow_section(m)}

## Pricing optimisation & policy evaluation

Constrained solver: capacity, rate fences, monotone tier ordering, channel commissions (OTA 16% vs Direct 2.5%). All policies are **scored under ground-truth demand**.

{md_table(sim_t, {'Occ.': '{:.1%}', 'Net margin': '{:.1%}', 'RevPAR lift %': '{:+.2f}', 'Profit lift %': '{:+.2f}', 'RevPAR $': '{:.2f}', 'ADR $': '{:.2f}', 'Net profit/night $': '{:,.0f}'})}

### ERUPT on the randomised price experiment
{md_table(er, {'ERUPT lift %': '{:+.1f}', 'ERUPT rev/session': '{:.2f}', 's.e.': '{:.2f}', 'Structural exp. rev': '{:.2f}'})}

## Quickstart

```bash
pip install -r requirements.txt
playwright install chromium

python scripts/run_all.py            # data -> train -> plots -> servers -> screenshots -> README -> verify
python scripts/run_all.py --quick    # 20k-session smoke run

# or step by step
python -m src.pipeline.train_evaluate
python api/app.py                                   # Flask  -> http://127.0.0.1:5055  (Swagger: /apidocs)
streamlit run ui/streamlit_app.py --server.port 8517
pytest tests -q
```

### API examples
```bash
curl http://127.0.0.1:5055/health
curl http://127.0.0.1:5055/api/v1/models/metrics

curl -X POST http://127.0.0.1:5055/api/v1/elasticity/predict -H "Content-Type: application/json" -d '{{
  "model": "OrthoIV",
  "sessions": [{{"room_tier": "Deluxe", "channel": "OTA", "lead_time_days": 45, "is_business": 0,
                "loyalty_tier": 1, "competitor_adr": 230, "occupancy_on_books": 0.72}}]}}'

curl -X POST http://127.0.0.1:5055/api/v1/pricing/optimize -H "Content-Type: application/json" -d '{{
  "remaining_inventory": {{"Standard": 70, "Deluxe": 45, "Executive Suite": 18, "Presidential": 3}},
  "competitor_rates": {{"Standard": 175, "Deluxe": 240, "Executive Suite": 370, "Presidential": 840}},
  "channel_commission": {{"OTA": 0.16}}}}'

curl -X POST http://127.0.0.1:5055/api/v1/promo/cate -H "Content-Type: application/json" -d '{{
  "discount_pct": 10,
  "sessions": [{{"room_tier": "Standard", "channel": "OTA", "lead_time_days": 60, "is_business": 0,
                "loyalty_tier": 0, "occupancy_on_books": 0.45}}]}}'
```

## Diagnostic charts
"""
    for p in plots:
        out += f"\n{img(p, p.stem)}\n"
    out += "\n## Streamlit UI\n"
    for p in st_shots:
        out += f"\n**{p.stem.replace('streamlit_', 'Tab ', 1).replace('_', ' ')}**\n\n{img(p, p.stem, 1000)}\n"
    out += "\n## Flask API responses\n"
    for p in api_shots:
        out += f"\n**{p.stem.replace('api_', '').replace('_', ' ')}**\n\n{img(p, p.stem, 1000)}\n"
    out += """
## Repository layout
```text
config/config.yaml        hyper-parameters, GPU switches, tiers, costs, capacities
src/utils/                gpu_utils (CUDA/XGB/LGBM/CatBoost builders + CPU fallback), logger (JSONL)
src/data/generator.py     GPU-vectorised structural DGP with ground-truth elasticity, instruments, hidden shock
src/models/               baseline_supervised, dml_models, meta_learners, iv_models (OrthoIV + DeepIV), refutation
src/optimization/         price_optimizer (DP + SLSQP constrained solver, counterfactual simulator)
src/pipeline/             train_evaluate, plots, model_store, service, flows (worked examples; shared by API/UI/README)
api/app.py                Flask REST API (+ Swagger at /apidocs)
ui/streamlit_app.py       6-tab Streamlit control plane
scripts/                  run_all, capture_screenshots, update_readme, verify_e2e
tests/                    pytest suite
output/                   models, metrics, plots, screenshots, logs
```
"""
    return out


def main() -> None:
    if not M_PATH.exists():
        sys.exit("metrics.json missing - run the training pipeline first")
    README.write_text(build(json.loads(M_PATH.read_text(encoding="utf-8"))), encoding="utf-8")
    print(f"README.md updated ({README.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
