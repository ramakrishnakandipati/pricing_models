# Presentation

`Hospitality_Causal_Pricing_Engine.pptx` - 52 slides: executive summary, key terms, architecture and documentation overview,
stage-by-stage end-to-end flow, all-model comparison across the flow, overall / flow-level / stage-level metrics,
a ten-scene scenario story told with Streamlit screenshots, conclusions, and an appendix (worked-example tables, runtime,
configuration, limitations, UI/API galleries, glossary, abbreviations).

Rebuild after re-running the pipeline (all numbers are read from `output/metrics/*.json`, images from `output/`):

    python scripts/run_all.py
    python presentation/build_deck.py

`assets/` holds cropped screenshot panels used by the story slides (generated from `output/screenshots/`).
