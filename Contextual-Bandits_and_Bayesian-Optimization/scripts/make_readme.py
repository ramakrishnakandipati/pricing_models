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
tmpl = (ROOT / "scripts/README.template.md").read_text(encoding="utf-8")
rep = {"{{GPU}}": m["device"]["device_name"], "{{ONLINE_ROWS}}": rows, "{{OPE_ROWS}}": ope_rows, "{{BO_ROWS}}": bo_rows,
       "{{RIDGE_REGRET}}": f"{off['policy']['ridge']['avg_regret']:.2f}", "{{MLP_REGRET}}": f"{off['policy']['mlp']['avg_regret']:.2f}",
       "{{STATIC_REGRET}}": f"{off['static_regret']:.2f}", "{{RUNTIME}}": f"{m['runtime_sec']:.0f}",
       "{{N_ONLINE}}": str(m["config"]["n_online"]), "{{SEEDS}}": str(m["config"]["seeds"])}
for k, v in rep.items():
    tmpl = tmpl.replace(k, v)
(ROOT / "README.md").write_text(tmpl, encoding="utf-8")
print("README.md written")
