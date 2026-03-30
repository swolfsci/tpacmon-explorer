"""Page 3: Covariate Explorer — understand how covariates relate to latent factors."""

import numpy as np
import streamlit as st

from components.plots import (
    plot_tir_bars,
    plot_associated_factors,
    plot_temporal_divergence_grid,
    plot_covariate_comparison,
)


def render(model, factor_data, summary, enrichment=None):
    """Render the Covariate Explorer page."""

    if not summary["covariate_names"] or factor_data["gamma"] is None:
        st.info("This model has no covariates. The Covariate Explorer requires a model trained with covariates.")
        return

    covariate_names = summary["covariate_names"]
    factor_names = summary["factor_names"]
    gamma = factor_data["gamma"]  # (C, K)
    zeta = factor_data["zeta"]    # (K,)

    # -- TIR overview --
    st.subheader("Temporal Interaction Ratio (TIR)")
    if enrichment is not None and enrichment.covariate_summary is not None:
        fig_tir = plot_tir_bars(enrichment.covariate_summary)
        st.plotly_chart(fig_tir, use_container_width=True)
        st.caption("TIR > 0 indicates temporal interaction. Higher = more dynamic effect.")
    else:
        st.caption("TIR requires enrichment results. Load enrichment from the sidebar.")

    st.divider()

    # -- Covariate selection --
    default_idx = 0
    if "selected_covariate" in st.session_state and st.session_state["selected_covariate"] in covariate_names:
        default_idx = covariate_names.index(st.session_state["selected_covariate"])

    selected_cov = st.selectbox(
        "Select covariate",
        covariate_names,
        index=default_idx,
        key="cov_selector",
    )
    st.session_state["selected_covariate"] = selected_cov
    c_idx = covariate_names.index(selected_cov)

    # -- Associated factors --
    st.subheader(f"Factors Associated with '{selected_cov}'")
    fig_assoc = plot_associated_factors(
        gamma[c_idx, :], factor_names, zeta,
        covariate_name=selected_cov,
    )
    st.plotly_chart(fig_assoc, use_container_width=True)

    # Click to jump to Factor Explorer
    factor_jump = st.selectbox(
        "Jump to Factor Explorer",
        options=[""] + factor_names,
        index=0,
        key="cov_factor_jump",
    )
    if factor_jump:
        st.session_state["selected_factor"] = factor_jump
        st.session_state["active_tab"] = 1
        st.rerun()

    st.divider()

    # -- Temporal divergence --
    st.subheader("Temporal Divergence")
    if model.covariates is not None:
        cov_vals = model.covariates[:, c_idx]
        unique_vals = np.unique(cov_vals[~np.isnan(cov_vals)])
        cov_type = "categorical" if len(unique_vals) <= 5 else "continuous"

        # Show top associated factors (by |gamma|)
        abs_gamma_c = np.abs(gamma[c_idx, :])
        n_top_factors = st.slider("Number of top factors to show", 2, min(8, len(factor_names)), min(4, len(factor_names)), key="cov_n_top")
        top_k_indices = np.argsort(-abs_gamma_c)[:n_top_factors]

        fig_div = plot_temporal_divergence_grid(
            factor_data["z"],
            summary["time_points"],
            model.patient_masks_np,
            cov_vals,
            factor_names,
            top_k_indices,
            cov_type=cov_type,
        )
        st.plotly_chart(fig_div, use_container_width=True)
        st.caption("Each panel shows group mean trajectories. Parallel lines = static effect; diverging = dynamic.")
    else:
        st.caption("Covariate data not available in the loaded model.")

    st.divider()

    # -- Covariate comparison --
    st.subheader("Covariate Comparison")
    if len(covariate_names) >= 2:
        selected_covs = st.multiselect(
            "Select covariates to compare",
            covariate_names,
            default=covariate_names[:min(2, len(covariate_names))],
            key="cov_compare",
        )

        if len(selected_covs) >= 2:
            cov_summary = enrichment.covariate_summary if (enrichment is not None and enrichment.covariate_summary is not None) else None

            if cov_summary is not None:
                fig_comp = plot_covariate_comparison(
                    selected_covs, cov_summary, gamma, covariate_names, factor_names,
                )
                st.plotly_chart(fig_comp, use_container_width=True)
            else:
                # Fallback: just show gamma profiles
                import plotly.graph_objects as go
                from components.utils import QUALITATIVE

                fig = go.Figure()
                for i, cov_name in enumerate(selected_covs):
                    ci = covariate_names.index(cov_name)
                    fig.add_trace(go.Scatter(
                        x=factor_names,
                        y=np.abs(gamma[ci, :]),
                        mode="lines+markers",
                        name=cov_name,
                        line=dict(color=QUALITATIVE[i % len(QUALITATIVE)], width=2),
                    ))
                fig.update_layout(
                    title="|γ| Profile Comparison",
                    xaxis_title="Factor", yaxis_title="|γ|",
                    template="simple_white", height=400,
                    xaxis=dict(tickangle=-45),
                )
                st.plotly_chart(fig, use_container_width=True)
        elif len(selected_covs) == 1:
            st.caption("Select at least 2 covariates to compare.")
    else:
        st.caption("Need at least 2 covariates for comparison.")
