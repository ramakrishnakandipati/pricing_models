# Presentation

`Hospitality_Pricing_Engine.pptx`: 61 slides, 16:9, with native (editable) tables and charts and speaker notes on most slides.

| Part | Covers |
|---|---|
| Contents and executive summary | Table of contents, headline results, caveat |
| 1. End-to-end flow | Six stages, architecture, documentation map |
| 2. Data and demand models | All five models, predictive metrics, monotonicity, calibration, segments |
| 3. Elasticity and optimisation | Estimators against truth, guardrails, portfolio solver |
| 4. Metrics | Overall, stage level, flow level, parity |
| 5. All models across the flow | Test-set decision metrics and all three flows, per model |
| 6. Scenarios | Streamlit screenshots as a story, then stage-by-stage metrics for all six examples |
| 7. Takeaways | Recommendations, limits, rollout |
| Appendix | Configuration, API, tests, formulas, metrics by stage |
| Glossary | Domain, pricing and modelling terms; abbreviations |

All results come from a synthetic market and are not real-world forecasts.

## Rebuild
Needs `python-pptx` and `Pillow`. From the project folder:

```bash
python run_pipeline.py              # models, reports, plots
python presentation/deck_data.py    # runs every model through the flows -> assets/deck_data.json
python presentation/build_deck.py   # writes the .pptx
```
Screenshots come from `outputs/screenshots/` (`scripts/capture_screenshots.py`). The crop boxes in `build_deck.py`
assume that script's layout, so check the scenario slides after changing the app. Some slide wording states findings;
re-read it after retraining.
