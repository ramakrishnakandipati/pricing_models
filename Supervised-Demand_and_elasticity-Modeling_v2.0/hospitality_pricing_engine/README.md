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
| Single-quote solve p95 | about 7 ms |
| Contribution profit lift | +12.4% (off-policy: IPS +10.0%, DR +8.7%) |
| Regret vs oracle policy | 0.55% |

These are not real-world forecasts. See the limits in `docs/EVALUATION_FRAMEWORK.md`.

## Layout
```
configs/config.yaml   all settings
src/                  data, models, elasticity, optimizer, evaluation, visualization, utils
api/                  Flask app and request validation
frontend/             Streamlit app
tests/                pytest suite
docs/                 stage docs, evaluation method, API spec, 16-slide deck
outputs/              generated: models, plots, evaluations, logs, data
```

## Things to know
- LightGBM runs on CPU unless your build has the GPU tree learner; the fallback is automatic and logged.
- `revpar` and `net_revpar` give the same single-context price (commission is a constant there).
- A portfolio can be infeasible under the guardrails; check `feasible`.
- The headline lift excludes channel parity. With parity it is 0.7 to 4.5 points lower, depending on how rows are paired.
- Model files are loaded with `joblib`, which can execute code. Only load artifacts you produced.

## Docs
[Stage 1](docs/STAGE1_DEMAND_DOCS.md) · [Elasticity](docs/ELASTICITY_DOCS.md) · [Stage 2](docs/STAGE2_OPTIMIZATION_DOCS.md) ·
[Evaluation](docs/EVALUATION_FRAMEWORK.md) · [API](docs/API_SPEC.md) · [Deck](docs/PRESENTATION_DECK.md)
