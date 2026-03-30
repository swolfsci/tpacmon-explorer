# tpacmon-explorer

Interactive Streamlit webapp for exploring trained [tpacmon](https://github.com/swolfsci/temporal_pacmon) temporal Bayesian latent factor models.

## Overview

tpacmon-explorer provides a three-page dashboard for post-hoc inspection of trained models:

- **Model Overview** — configuration summary, ELBO training curve, MOFA2-style variance explained heatmap, sortable factor summary table
- **Factor Explorer** — deep-dive into individual factors: temporal trajectories (per-patient or grouped by covariate), top loading features, enrichment results with prior fidelity, covariate associations with temporal divergence
- **Covariate Explorer** — TIR (temporal interaction ratio) overview, ranked factor associations, temporal divergence small multiples, side-by-side covariate comparison

All pages are linked — clicking a factor or covariate in one page navigates to its detail view.

## Installation

```bash
# Clone the repo
git clone https://github.com/swolfsci/tpacmon-explorer.git
cd tpacmon-explorer

# Install with uv (recommended)
uv sync

# Or with pip
pip install -e .
```

Requires a local installation of [tpacmon](https://github.com/swolfsci/temporal_pacmon). The `pyproject.toml` references it as a local path dependency under `[tool.uv.sources]` — adjust the path if your layout differs.

## Usage

```bash
uv run streamlit run app.py
```

Then in the sidebar:

1. Enter the path to a saved model directory (containing `metadata.json`, `params.npz`, `structure.npz` from `model.save()`)
2. Optionally load precomputed enrichment results (`.pkl` or `.json` from `EnrichmentResult.save()` / `.to_json()`)
3. Or click "Run Enrichment" to compute temporal and covariate metrics on demand

## Input format

The explorer loads models saved with `TemporalPACMON.save()`:

```
model_dir/
├── metadata.json      # config, names, training history
├── params.npz         # guide parameters
└── structure.npz      # observations, prior masks, covariates, time grid
```

## Dependencies

- `streamlit >= 1.30`
- `plotly >= 5.0`
- `pandas`, `numpy`
- `tpacmon`
