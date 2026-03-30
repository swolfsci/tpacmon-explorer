"""Reusable plotting functions for tpacmon-explorer."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from components.utils import (
    SPARSE_COLOR, DENSE_COLOR, POSITIVE_COLOR, NEGATIVE_COLOR,
    PRIOR_COLOR, RECRUITED_COLOR, QUALITATIVE, R2_COLORSCALE,
    factor_color,
)


def _hex_to_rgba(hex_color: str, alpha: float = 1.0) -> str:
    """Convert '#RRGGBB' to 'rgba(R,G,B,alpha)'."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# ---------------------------------------------------------------------------
# Page 1: Model Overview
# ---------------------------------------------------------------------------

def plot_elbo_curve(training_history: list) -> go.Figure:
    """ELBO loss curve over training epochs."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(1, len(training_history) + 1)),
        y=training_history,
        mode="lines",
        line=dict(color=SPARSE_COLOR, width=2),
        name="ELBO",
    ))
    fig.update_layout(
        title="Training Convergence",
        xaxis_title="Epoch",
        yaxis_title="ELBO Loss",
        template="simple_white",
        height=350,
        margin=dict(l=60, r=20, t=40, b=40),
    )
    return fig


def plot_r2_heatmap(r2_data: dict, factor_names: list, view_names: list) -> go.Figure:
    """MOFA2-style variance explained heatmap: factors x views."""
    n_factors = len(factor_names)
    n_views = len(view_names)

    # Build matrix (factors x views)
    z_matrix = np.zeros((n_factors, n_views))
    for j, vn in enumerate(view_names):
        z_matrix[:, j] = r2_data["per_factor"][vn]

    # Total R2 per view
    totals = [r2_data["total"][vn] for vn in view_names]

    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        z=z_matrix,
        x=view_names,
        y=factor_names,
        colorscale=R2_COLORSCALE,
        text=np.round(z_matrix, 1).astype(str),
        texttemplate="%{text}%",
        textfont=dict(size=10),
        colorbar=dict(title="R² (%)"),
        hovertemplate="Factor: %{y}<br>View: %{x}<br>R²: %{z:.1f}%<extra></extra>",
    ))

    fig.update_layout(
        title="Variance Explained",
        xaxis_title="View",
        yaxis_title="Factor",
        yaxis=dict(autorange="reversed"),
        template="simple_white",
        height=max(300, 40 * n_factors + 100),
        margin=dict(l=150, r=20, t=40, b=60),
    )

    # Add total R2 annotation below
    for j, (vn, total) in enumerate(zip(view_names, totals)):
        fig.add_annotation(
            x=vn, y=n_factors - 0.5,
            text=f"Total: {total:.1f}%",
            showarrow=False, yshift=-20,
            font=dict(size=10, color="#333"),
        )

    return fig


# ---------------------------------------------------------------------------
# Page 2: Factor Explorer
# ---------------------------------------------------------------------------

def plot_temporal_trajectories(
    z_k, time_points, patient_masks, sample_names,
    group_data=None, show_individual=True, factor_name="",
) -> go.Figure:
    """Temporal trajectory plot for a single factor.

    Args:
        z_k: (P, T) factor scores.
        time_points: (T,) time grid.
        patient_masks: (P, T) boolean.
        sample_names: list of patient names.
        group_data: optional dict from get_group_trajectories.
        show_individual: whether to show individual patient lines.
        factor_name: for the title.
    """
    fig = go.Figure()

    if show_individual:
        for p in range(z_k.shape[0]):
            obs_mask = patient_masks[p].astype(bool)
            t_obs = time_points[obs_mask]
            z_obs = z_k[p, obs_mask]
            valid = ~np.isnan(z_obs)
            if valid.sum() < 1:
                continue
            fig.add_trace(go.Scatter(
                x=t_obs[valid], y=z_obs[valid],
                mode="lines+markers",
                line=dict(color="rgba(150,150,150,0.3)", width=1),
                marker=dict(size=3, color="rgba(150,150,150,0.4)"),
                name=sample_names[p],
                showlegend=False,
                hovertemplate=f"{sample_names[p]}<br>t=%{{x:.2f}}<br>z=%{{y:.3f}}<extra></extra>",
            ))

    if group_data is not None:
        for i, (label, gd) in enumerate(group_data.items()):
            color = QUALITATIVE[i % len(QUALITATIVE)]
            valid = ~np.isnan(gd["mean"])
            t_valid = time_points[valid]
            mean_valid = gd["mean"][valid]
            se_valid = gd["se"][valid]

            # Confidence band
            upper = mean_valid + 1.96 * se_valid
            lower = mean_valid - 1.96 * se_valid
            fig.add_trace(go.Scatter(
                x=np.concatenate([t_valid, t_valid[::-1]]),
                y=np.concatenate([upper, lower[::-1]]),
                fill="toself",
                fillcolor=_hex_to_rgba(color, 0.15),
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            ))
            # Mean line
            fig.add_trace(go.Scatter(
                x=t_valid, y=mean_valid,
                mode="lines+markers",
                line=dict(color=color, width=3),
                marker=dict(size=5, color=color),
                name=label,
                hovertemplate=f"{label}<br>t=%{{x:.2f}}<br>mean=%{{y:.3f}}<extra></extra>",
            ))

    fig.update_layout(
        title=f"Temporal Trajectories — {factor_name}",
        xaxis_title="Time",
        yaxis_title="Factor Score",
        template="simple_white",
        height=450,
        margin=dict(l=60, r=20, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_loading_bars(
    loadings_k, feature_names, n_top=20,
    prior_mask_k=None, factor_name="", view_name="",
) -> go.Figure:
    """Top-N loading bar chart for a single factor.

    Args:
        loadings_k: (D,) loadings array.
        feature_names: list of feature names.
        n_top: number of top features to show.
        prior_mask_k: (D,) binary mask of prior-included features (for sparse factors).
        factor_name: for the title.
        view_name: for the title.
    """
    abs_w = np.abs(loadings_k)
    top_idx = np.argsort(-abs_w)[:n_top]

    names = [feature_names[i] for i in top_idx]
    values = [loadings_k[i] for i in top_idx]

    colors = []
    for i in top_idx:
        if prior_mask_k is not None and prior_mask_k[i] > 0:
            colors.append(PRIOR_COLOR if loadings_k[i] >= 0 else "#3d8040")
        elif loadings_k[i] >= 0:
            colors.append(POSITIVE_COLOR)
        else:
            colors.append(NEGATIVE_COLOR)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=values,
        y=names,
        orientation="h",
        marker_color=colors,
        hovertemplate="Feature: %{y}<br>Loading: %{x:.4f}<extra></extra>",
    ))

    fig.update_layout(
        title=f"Top {n_top} Loadings — {factor_name}" + (f" ({view_name})" if view_name else ""),
        xaxis_title="Loading Weight",
        yaxis=dict(autorange="reversed"),
        template="simple_white",
        height=max(300, 25 * n_top + 80),
        margin=dict(l=200, r=20, t=40, b=40),
    )

    # Add legend annotations for sparse factors
    if prior_mask_k is not None:
        fig.add_annotation(x=1, y=1.08, xref="paper", yref="paper",
                           text=f"<span style='color:{PRIOR_COLOR}'>&#9632;</span> Prior set  "
                                f"<span style='color:{POSITIVE_COLOR}'>&#9632;</span> Recruited (+)  "
                                f"<span style='color:{NEGATIVE_COLOR}'>&#9632;</span> Recruited (−)",
                           showarrow=False, font=dict(size=10), xanchor="right")

    return fig


def plot_covariate_gamma_bars(
    gamma_k, covariate_names, td_k=None, factor_name="",
) -> go.Figure:
    """Bar chart of |gamma| per covariate for a factor.

    Args:
        gamma_k: (C,) gamma values.
        covariate_names: list of covariate names.
        td_k: (C,) optional TD values.
        factor_name: for the title.
    """
    fig = go.Figure()
    abs_gamma = np.abs(gamma_k)

    fig.add_trace(go.Bar(
        x=covariate_names,
        y=abs_gamma,
        name="|γ|",
        marker_color=SPARSE_COLOR,
        hovertemplate="Covariate: %{x}<br>|γ|: %{y:.4f}<extra></extra>",
    ))

    if td_k is not None:
        fig.add_trace(go.Scatter(
            x=covariate_names,
            y=td_k,
            mode="lines+markers",
            name="TD",
            line=dict(color=DENSE_COLOR, width=2),
            marker=dict(size=8, color=DENSE_COLOR),
            yaxis="y2",
            hovertemplate="Covariate: %{x}<br>TD: %{y:.4f}<extra></extra>",
        ))

    layout_kwargs = dict(
        title=f"Covariate Associations — {factor_name}",
        xaxis_title="Covariate",
        yaxis_title="|γ| (Effect Magnitude)",
        template="simple_white",
        height=350,
        margin=dict(l=60, r=60, t=40, b=40),
    )
    if td_k is not None:
        layout_kwargs["yaxis2"] = dict(
            title="Temporal Divergence (TD)",
            overlaying="y", side="right",
            showgrid=False,
        )
        layout_kwargs["legend"] = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)

    fig.update_layout(**layout_kwargs)
    return fig


def plot_fidelity_refinement(
    fidelity_row: pd.Series, factor_name: str,
) -> go.Figure:
    """Stacked bar showing retained/pruned/recruited breakdown."""
    retained = fidelity_row.get("retained", 0)
    pruned = fidelity_row.get("pruned", 0)
    recruited = fidelity_row.get("recruited", 0)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[retained], y=["Refinement"], orientation="h",
        name="Retained", marker_color=PRIOR_COLOR,
        hovertemplate=f"Retained: {retained}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=[pruned], y=["Refinement"], orientation="h",
        name="Pruned", marker_color=NEGATIVE_COLOR,
        hovertemplate=f"Pruned: {pruned}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=[recruited], y=["Refinement"], orientation="h",
        name="Recruited", marker_color=RECRUITED_COLOR,
        hovertemplate=f"Recruited: {recruited}<extra></extra>",
    ))
    fig.update_layout(
        barmode="stack",
        title=f"Prior Refinement — {factor_name}",
        xaxis_title="Feature Count",
        template="simple_white",
        height=150,
        margin=dict(l=80, r=20, t=40, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# ---------------------------------------------------------------------------
# Page 3: Covariate Explorer
# ---------------------------------------------------------------------------

def plot_tir_bars(covariate_summary: pd.DataFrame) -> go.Figure:
    """Bar chart of TIR per covariate."""
    names = covariate_summary.index.tolist()
    tir_vals = covariate_summary["TIR"].values

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=names, y=tir_vals,
        marker_color=DENSE_COLOR,
        hovertemplate="Covariate: %{x}<br>TIR: %{y:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title="Temporal Interaction Ratio (TIR)",
        xaxis_title="Covariate",
        yaxis_title="TIR",
        template="simple_white",
        height=300,
        margin=dict(l=60, r=20, t=40, b=40),
    )
    return fig


def plot_associated_factors(
    gamma_c, factor_names, zeta, covariate_name="",
) -> go.Figure:
    """Ranked bar chart of |gamma| for all factors, colored by zeta."""
    abs_gamma = np.abs(gamma_c)
    order = np.argsort(-abs_gamma)

    sorted_names = [factor_names[i] for i in order]
    sorted_gamma = abs_gamma[order]
    sorted_zeta = zeta[order]

    # Color by temporal strength (1 - zeta): blue = temporal, gray = i.i.d.
    colors = [
        f"rgba({int(72 * z + 150 * (1-z))},{int(120 * z + 150 * (1-z))},{int(207 * z + 150 * (1-z))},0.9)"
        for z in (1.0 - sorted_zeta)
    ]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=sorted_names, y=sorted_gamma,
        marker_color=colors,
        hovertemplate="Factor: %{x}<br>|γ|: %{y:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title=f"Associated Factors — {covariate_name}",
        xaxis_title="Factor",
        yaxis_title="|γ| (Effect Magnitude)",
        template="simple_white",
        height=350,
        margin=dict(l=60, r=20, t=40, b=100),
        xaxis=dict(tickangle=-45),
    )
    return fig


def plot_temporal_divergence_grid(
    z, time_points, patient_masks, covariate_values,
    factor_names, factor_indices, cov_type="categorical",
) -> go.Figure:
    """Small multiples: one trajectory panel per factor showing group divergence."""
    from components.utils import get_group_trajectories

    n_panels = len(factor_indices)
    cols = min(3, n_panels)
    rows = (n_panels + cols - 1) // cols

    fig = make_subplots(
        rows=rows, cols=cols,
        subplot_titles=[factor_names[k] for k in factor_indices],
        horizontal_spacing=0.08,
        vertical_spacing=0.12,
    )

    for panel_idx, k in enumerate(factor_indices):
        row = panel_idx // cols + 1
        col = panel_idx % cols + 1
        z_k = z[:, :, k]

        group_data = get_group_trajectories(
            z_k, covariate_values, patient_masks, time_points, cov_type
        )

        for i, (label, gd) in enumerate(group_data.items()):
            color = QUALITATIVE[i % len(QUALITATIVE)]
            valid = ~np.isnan(gd["mean"])
            t_valid = time_points[valid]
            mean_valid = gd["mean"][valid]

            fig.add_trace(go.Scatter(
                x=t_valid, y=mean_valid,
                mode="lines+markers",
                line=dict(color=color, width=2),
                marker=dict(size=4),
                name=label,
                showlegend=(panel_idx == 0),
                legendgroup=label,
                hovertemplate=f"{label}<br>t=%{{x:.2f}}<br>z=%{{y:.3f}}<extra></extra>",
            ), row=row, col=col)

    fig.update_layout(
        template="simple_white",
        height=300 * rows,
        margin=dict(l=50, r=20, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_covariate_comparison(
    covariate_names_sel, covariate_summary, gamma, all_covariate_names, factor_names,
) -> go.Figure:
    """Side-by-side comparison of selected covariates: TIR + |gamma| profiles."""
    n_sel = len(covariate_names_sel)

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["TIR Comparison", "|γ| Profile Across Factors"],
        horizontal_spacing=0.12,
    )

    # TIR bars
    for i, cov_name in enumerate(covariate_names_sel):
        if cov_name in covariate_summary.index:
            tir = covariate_summary.loc[cov_name, "TIR"]
        else:
            tir = 0.0
        fig.add_trace(go.Bar(
            x=[cov_name], y=[tir],
            marker_color=QUALITATIVE[i % len(QUALITATIVE)],
            name=cov_name, legendgroup=cov_name,
            showlegend=True,
            hovertemplate=f"{cov_name}<br>TIR: {tir:.4f}<extra></extra>",
        ), row=1, col=1)

    # |gamma| profiles
    for i, cov_name in enumerate(covariate_names_sel):
        c_idx = all_covariate_names.index(cov_name)
        abs_gamma = np.abs(gamma[c_idx, :])
        fig.add_trace(go.Scatter(
            x=factor_names, y=abs_gamma,
            mode="lines+markers",
            line=dict(color=QUALITATIVE[i % len(QUALITATIVE)], width=2),
            marker=dict(size=5),
            name=cov_name, legendgroup=cov_name,
            showlegend=False,
            hovertemplate=f"{cov_name}<br>Factor: %{{x}}<br>|γ|: %{{y:.4f}}<extra></extra>",
        ), row=1, col=2)

    fig.update_layout(
        template="simple_white",
        height=400,
        margin=dict(l=60, r=20, t=60, b=100),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1),
    )
    fig.update_xaxes(tickangle=-45, row=1, col=2)
    return fig
