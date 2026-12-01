"""Render README.md from outputs/metrics/metrics.json so every number comes from a real run."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
m = json.loads((ROOT / "outputs/metrics/metrics.json").read_text())
on, ope, bo, off = m["online"], m["ope"], m["bayes_opt"], m["offline_baseline"]
N = {"linucb": "LinUCB", "thompson": "Contextual TS", "neural_ts": "Neural-Linear TS", "static": "Static historical"}
rows = "\n".join(f"| {N[k]} | {v['avg_regret']:.2f} | {v['avg_regret_last_third']:.2f} | {v['explore_rate']:.1%} | "
                 f"{v['best_arm_hit_rate_last_third']:.0%} | ${v['cumulative_expected_margin']:,.0f} |" for k, v in on.items())
ope_rows = "\n".join(f"| {N[k]} | {v['true_value']:.2f} | {v['ips']:.2f} ± {v['ips_se']:.2f} | {v['snips']:.2f} | {v['dr']:.2f} ± {v['dr_se']:.2f} | {v['ess']:.0f} |"
                     for k, v in ope.items())
bo_rows = "\n".join(f"| {k} | {v['hist_band'][0]}–{v['hist_band'][1]} | {v['gp_argmax']:.0f} | {v['true_argmax']:.0f} | ${v['next_price_EI']:.0f} | {v['coverage95']:.0%} |"
                    for k, v in bo.items())
import sys, warnings
sys.path.insert(0, str(ROOT)); warnings.filterwarnings("ignore")
from models.flows import compute_all  # noqa: E402
NL = chr(10)
F = compute_all()
(ROOT / "outputs/metrics/flows.json").write_text(json.dumps(F, indent=1, default=float), encoding="utf-8")
A, B, C, ov = F["A"], F["B"], F["C"], F["overall"]
fa = []
for i, e in enumerate(A["examples"], 1):
    fa.append(f"**Example {i} - {e['name']}** (oracle-best tier: {A['labels'][e['best_arm']]})" + NL + NL +
              "| Decision | Tier | Rate | True margin | Regret |" + NL + "|---|---|---|---|---|")
    fa += [f"| {k} | {v['label']} | ${v['price']:.0f} | ${v['margin']:.2f} | ${v['regret']:.2f} |" for k, v in e["picks"].items()]
    fa.append("")
s_ = A["online_summary"]
fa.append(f"Stream metric ({A['n_online']:,} sessions, single seed): LinUCB avg regret **${s_['avg_regret']:.2f}** vs static **${s_['static_regret_same_stream']:.2f}**, "
          f"best-tier hit rate (last third) {s_['best_arm_hit_rate_last_third']:.0%}, explore share {s_['explore_rate']:.1%}.")
fb = ("| Segment | True optimum | GP argmax before → after | Naive linear pick | Regret naive / GP before / GP after | Coverage before → after |" + NL +
      "|---|---|---|---|---|---|" + NL + NL.join(
    f"| {r['room']} | ${r['metrics']['true_optimum']:.0f} | ${r['metrics']['gp_argmax_before']:.0f} → ${r['metrics']['gp_argmax_after']:.0f} | ${r['metrics']['naive_linear_pick']:.0f} | "
    f"${r['metrics']['regret_naive']:.2f} / ${r['metrics']['regret_gp_before']:.2f} / ${r['metrics']['regret_gp_after']:.2f} | {r['metrics']['coverage_before']:.0%} → {r['metrics']['coverage_after']:.0%} |"
    for r in B["rooms"]))
fc = ("| Case | Rate | Propensity | Feedback steps | Final reward |" + NL + "|---|---|---|---|---|" + NL + NL.join(
    f"| {e['case']} | ${e['price']:.2f} | {e['propensity']:.3f} | " + " → ".join(f"{x['step']}: ${x['reward']:.2f}" for x in e["stages"]) + f" | ${e['final_reward']:.2f} |"
    for e in C["events"]))
tmpl = (ROOT / "scripts/README.template.md").read_text(encoding="utf-8")
rep = {"{{FLOW_A}}": NL.join(fa), "{{FLOW_B}}": fb, "{{FLOW_C}}": fc, "{{FLOW_OV}}": (
    f"Worked-example regret (mean of 2 guests): static ${ov['mean_example_regret_static']:.2f}, offline ridge ${ov['mean_example_regret_offline']:.2f}, "
    f"LinUCB ${ov['mean_example_regret_linucb']:.2f}. BO regret: naive ${ov['bo_mean_regret_naive']:.2f} vs GP ${ov['bo_mean_regret_gp']:.2f}."),
       "{{GPU}}": m["device"]["device_name"], "{{ONLINE_ROWS}}": rows, "{{OPE_ROWS}}": ope_rows, "{{BO_ROWS}}": bo_rows,
       "{{RIDGE_REGRET}}": f"{off['policy']['ridge']['avg_regret']:.2f}", "{{MLP_REGRET}}": f"{off['policy']['mlp']['avg_regret']:.2f}",
       "{{STATIC_REGRET}}": f"{off['static_regret']:.2f}", "{{RUNTIME}}": f"{m['runtime_sec']:.0f}",
       "{{N_ONLINE}}": str(m["config"]["n_online"]), "{{SEEDS}}": str(m["config"]["seeds"])}
for k, v in rep.items():
    tmpl = tmpl.replace(k, v)
(ROOT / "README.md").write_text(tmpl, encoding="utf-8")
print("README.md written")
