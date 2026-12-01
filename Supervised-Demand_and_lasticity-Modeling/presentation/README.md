# Presentation: Two-Stage Supervised Demand & Elasticity Pricing System

`Two_Stage_Pricing_System.pptx` - 52 slides, 16:9, editable native charts and tables, speaker notes on every content slide.

## Contents

| # | Section | Slides | What it covers |
|---|---|---|---|
| 1 | Executive summary | 3-4 | Problem, approach, headline numbers, why monotonicity matters |
| 2 | End-to-end flow & documentation | 5-6 | Six-stage flow with stage metrics, documentation map, how to run |
| 3 | Stage 1: data, features, models | 7-9 | Confounded data, context vs price block, all five models |
| 4 | Model comparison | 10-15 | Predictive, monotonicity and decision metrics, full scorecard, evidence plots |
| 5 | Stage 2 & serving | 16-18 | Grid search, SLSQP portfolio, shadow pricing, REST API and latency |
| 6 | Metrics | 19-22 | Overall, stage-level, flow-level, all models across all flows |
| 7 | Streamlit scenarios as a story | 23-29 | Six scenes told with real screenshots of the running app |
| 8 | Flow deep-dives | 30-38 | Flows A, B, C x two examples: stage screenshots, stage metrics, model comparison |
| 9 | Takeaways & next steps | 39-40 | Recommendations, limitations |
| 10 | Appendix | 41-47 | Config, API contract, tests, schema, math, overall-metrics screenshot |
| 11 | Glossary & abbreviations | 48-52 | 48 domain / ML terms with definitions, 30 abbreviations and symbols |

## Where the numbers come from

Nothing is typed in by hand. `deck_data.py` runs the same flow code as the Streamlit "End-to-End Flow" tab
(`ui/flow_tab.py`) through the in-process Flask client, benchmarks every endpoint, and reads
`outputs/logs/training_metrics.json` and `data/processed/summary.json`. Screenshots and stage positions come from
`outputs/screenshots/` (`scripts/capture_screenshots.py` writes `flow_layout.json` used to crop stages).
Server latencies are in-process medians (no network).

## Rebuild

```bash
python src/pipeline/train_and_evaluate.py      # refresh models and metrics
python scripts/capture_screenshots.py          # refresh screenshots + flow_layout.json (needs playwright)
python presentation/deck_data.py               # optional: re-run flows and benchmarks -> assets/deck_data.json
python presentation/build_deck.py              # writes Two_Stage_Pricing_System.pptx and prints a text-fit report
python presentation/preview.py 3 12 24 33      # optional: rough PNG layout preview (assets/_sheet.png)
```

`build_deck.py` caches flow results in `assets/deck_data.json`; delete it (or run `deck_data.py`) after retraining.
`deck_lib.py` holds the slide helpers, including a text-fit checker that auto-sizes fonts and reports overflows.

## Files

| File | Purpose |
|---|---|
| `Two_Stage_Pricing_System.pptx` | The deck |
| `build_deck.py` | Slide content and layout |
| `deck_lib.py` | python-pptx helpers (tables, KPI tiles, charts, auto-fit) |
| `deck_data.py` | Collects all metrics live |
| `preview.py` | Dependency-free layout preview |
| `assets/` | Cropped screenshots and cached `deck_data.json` |
