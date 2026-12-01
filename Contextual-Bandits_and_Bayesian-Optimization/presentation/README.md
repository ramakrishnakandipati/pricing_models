# Presentation

`Hospitality_Online_Pricing_Engine.pptx` - 51 slides: table of contents, executive summary, high-level documentation of the
end-to-end flow, architecture, domain-to-model mapping, every model (static baseline, offline ridge/MLP, LinUCB, Contextual TS,
Neural-Linear TS, GP with EI / UCB / qEI), stage-level, flow-level and overall metrics, a cross-model comparison matrix across the
flow, an eight-scene story told with the live Streamlit screenshots, conclusions, and an appendix (configuration, oracle notes,
full metrics, API reference, tests, limitations) followed by four glossary slides (abbreviations, hospitality terms, pricing/ML terms).

Rebuild after refreshing the inputs (all numbers are read from `outputs/metrics/*.json`, images from `outputs/`):

    python run_pipeline.py
    python scripts/make_readme.py          # also writes outputs/metrics/flows.json
    python verification/verify_e2e.py      # screenshots + outputs/screenshots/tab6_sections/
    python presentation/build_deck.py

`assets/` caches the acquisition-function comparison (EI vs UCB vs qEI, computed once by the build script; delete
`assets/acq_compare.json` to recompute) and the cropped screenshots used by the story slides.
`render_check.ps1` exports every slide to PNG through PowerPoint (Windows) for a visual check into `render/` (git-ignored).
