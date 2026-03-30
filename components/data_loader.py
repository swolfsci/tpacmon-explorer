"""Model and enrichment loading logic for tpacmon-explorer."""

import streamlit as st
import numpy as np
import pandas as pd


@st.cache_resource
def load_model(model_dir: str):
    """Load a trained TemporalPACMON model and cache it."""
    from tpacmon import TemporalPACMON
    return TemporalPACMON.load(model_dir, map_location="cpu")


@st.cache_resource
def load_enrichment(enrichment_path: str):
    """Load precomputed enrichment results."""
    from tpacmon.tools.enrichment import EnrichmentResult
    if enrichment_path.endswith(".pkl"):
        return EnrichmentResult.load(enrichment_path)
    else:
        # Try JSON-based loading
        import json
        with open(enrichment_path, "r") as f:
            data = json.load(f)
        kwargs = {}
        for key in ("fidelity", "enrichment", "temporal", "covariate", "covariate_summary"):
            if key in data:
                kwargs[key] = pd.DataFrame(data[key])
        if "signatures" in data:
            kwargs["signatures"] = {
                name: pd.DataFrame(records) for name, records in data["signatures"].items()
            }
        if "signature_scores" in data:
            kwargs["signature_scores"] = data["signature_scores"]
        return EnrichmentResult(**kwargs)


def extract_model_summary(model) -> dict:
    """Extract key model properties into a summary dict."""
    return {
        "n_patients": model.n_patients,
        "n_timepoints": model.n_timepoints,
        "n_factors": model.n_factors,
        "n_sparse_factors": model.n_sparse_factors,
        "n_dense_factors": model.n_dense_factors,
        "n_covariates": model.n_covariates,
        "view_names": model.view_names,
        "factor_names": model.factor_names,
        "feature_names": model.feature_names,
        "n_features": model.n_features,
        "sample_names": model.sample_names,
        "covariate_names": model.covariate_names,
        "kernel": model.kernel,
        "time_points": model.time_points_np,
        "training_history": model.training_history,
    }


@st.cache_data
def get_factor_data(_model) -> dict:
    """Compute and cache all factor-related data from the model.

    Returns dict with keys: z, loadings, r2, zeta, lengthscales, amplitudes,
    gamma (if covariates present).
    """
    z = _model.get_factors()  # (P, T, K)
    loadings = _model.get_loadings()  # {view: (K, D)}

    # Variance explained — may fail if observations not saved
    try:
        r2 = _model.get_variance_explained(per_factor=True)
    except RuntimeError:
        r2 = None

    zeta = _model.get_smoothness()  # (K,)
    lengthscales = _model.get_lengthscales()  # (K,)
    amplitudes = _model._guide.get_amplitudes()  # (K,)

    gamma = None
    if _model.n_covariates > 0:
        try:
            gamma = _model._guide.mode("gamma")  # (C, K)
        except Exception:
            pass

    return {
        "z": z,
        "loadings": loadings,
        "r2": r2,
        "zeta": zeta,
        "lengthscales": lengthscales,
        "amplitudes": amplitudes,
        "gamma": gamma,
    }


def build_factor_summary_df(model, factor_data: dict) -> pd.DataFrame:
    """Build a summary DataFrame for all factors."""
    rows = []
    for k, fname in enumerate(model.factor_names):
        row = {
            "Factor": fname,
            "Type": "sparse" if k < model.n_sparse_factors else "dense",
            "Zeta": factor_data["zeta"][k],
            "Temporal Strength": 1.0 - factor_data["zeta"][k],
            "Lengthscale": factor_data["lengthscales"][k],
            "Amplitude": factor_data["amplitudes"][k],
        }

        if factor_data["r2"] is not None:
            total_r2 = 0.0
            for vn in model.view_names:
                r2_k = factor_data["r2"]["per_factor"][vn][k]
                row[f"R2 {vn}"] = r2_k
                total_r2 += r2_k
            row["R2 Total"] = total_r2
        rows.append(row)

    df = pd.DataFrame(rows)
    if "R2 Total" in df.columns:
        df = df.sort_values("R2 Total", ascending=False).reset_index(drop=True)
    return df
