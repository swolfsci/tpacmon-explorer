"""Helper functions for tpacmon-explorer."""

import numpy as np
import pandas as pd

# -- Color palette --
SPARSE_COLOR = "#4878CF"   # blue
DENSE_COLOR = "#E8915C"    # orange
POSITIVE_COLOR = "#4878CF"
NEGATIVE_COLOR = "#D65F5F"
PRIOR_COLOR = "#6ACC65"    # green — feature in prior set
RECRUITED_COLOR = "#B47CC7" # purple — recruited feature

# Qualitative palette for patients / covariates / groups
QUALITATIVE = [
    "#4878CF", "#6ACC65", "#D65F5F", "#B47CC7", "#E8915C",
    "#77BEDB", "#8C8C8C", "#C4AD66", "#FF9896", "#AEC7E8",
]

R2_COLORSCALE = [
    [0.0, "#f0f0f0"],
    [0.25, "#b0c4de"],
    [0.5, "#6a9ec8"],
    [0.75, "#2d6ea0"],
    [1.0, "#08306b"],
]


def factor_color(k: int, n_sparse: int) -> str:
    """Return color for factor k based on type."""
    return SPARSE_COLOR if k < n_sparse else DENSE_COLOR


def get_group_trajectories(z_k, covariate_values, patient_masks, time_points, cov_type="categorical"):
    """Compute per-group mean trajectories for a factor.

    Args:
        z_k: (P, T) factor scores, NaN for unobserved.
        covariate_values: (P,) covariate values.
        patient_masks: (P, T) boolean mask.
        time_points: (T,) time grid.
        cov_type: "categorical" or "continuous".

    Returns:
        dict of {group_label: {"mean": (T,), "se": (T,), "n": (T,)}}
    """
    if cov_type == "categorical":
        unique_vals = np.unique(covariate_values[~np.isnan(covariate_values)])
        groups = {}
        for val in unique_vals:
            mask = covariate_values == val
            label = f"Group {int(val)}" if val == int(val) else f"Group {val:.2f}"
            groups[label] = mask
    else:
        # Split continuous into tertiles
        valid = covariate_values[~np.isnan(covariate_values)]
        q33, q66 = np.percentile(valid, [33, 66])
        groups = {
            f"Low (<{q33:.1f})": covariate_values < q33,
            f"Mid ({q33:.1f}-{q66:.1f})": (covariate_values >= q33) & (covariate_values <= q66),
            f"High (>{q66:.1f})": covariate_values > q66,
        }

    result = {}
    for label, patient_mask in groups.items():
        means = np.full(len(time_points), np.nan)
        ses = np.full(len(time_points), np.nan)
        ns = np.zeros(len(time_points), dtype=int)
        for t in range(len(time_points)):
            obs_at_t = patient_masks[:, t] & patient_mask
            vals = z_k[obs_at_t, t]
            vals = vals[~np.isnan(vals)]
            ns[t] = len(vals)
            if len(vals) > 0:
                means[t] = np.mean(vals)
                ses[t] = np.std(vals) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
        result[label] = {"mean": means, "se": ses, "n": ns}

    return result


def sort_factors_by(factor_names, factor_data, criterion, model=None, covariate_idx=None):
    """Return factor names sorted by a given criterion.

    Args:
        factor_names: list of factor names.
        factor_data: dict from get_factor_data.
        criterion: one of "r2", "temporal", "covariate".
        model: model instance (needed for covariate sorting).
        covariate_idx: int index of covariate (for "covariate" criterion).

    Returns:
        Sorted list of factor names.
    """
    n = len(factor_names)
    if criterion == "r2" and factor_data["r2"] is not None:
        total_r2 = np.zeros(n)
        for vn in factor_data["r2"]["per_factor"]:
            total_r2 += factor_data["r2"]["per_factor"][vn]
        order = np.argsort(-total_r2)
    elif criterion == "temporal":
        order = np.argsort(factor_data["zeta"])  # low zeta = most temporal
    elif criterion == "covariate" and factor_data["gamma"] is not None and covariate_idx is not None:
        abs_gamma = np.abs(factor_data["gamma"][covariate_idx, :])
        order = np.argsort(-abs_gamma)
    else:
        order = np.arange(n)

    return [factor_names[i] for i in order]
