"""Page 1: Model Overview — at-a-glance summary of the trained model."""

import streamlit as st
import pandas as pd

from components.plots import plot_elbo_curve, plot_r2_heatmap
from components.utils import SPARSE_COLOR, DENSE_COLOR


def render(model, factor_data, summary):
    """Render the Model Overview page."""

    # -- Model configuration panel --
    st.subheader("Model Configuration")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Patients", summary["n_patients"])
    col2.metric("Timepoints", summary["n_timepoints"])
    col3.metric("Factors", f"{summary['n_factors']} ({summary['n_sparse_factors']}S + {summary['n_dense_factors']}D)")
    col4.metric("Kernel", summary["kernel"])

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Views", len(summary["view_names"]))
    col6.metric("Covariates", summary["n_covariates"])
    if summary["training_history"]:
        col7.metric("Epochs", len(summary["training_history"]))
        col8.metric("Final ELBO", f"{summary['training_history'][-1]:.1f}")

    # Data dimensions table
    dim_rows = [{"View": vn, "Features": summary["n_features"][vn]} for vn in summary["view_names"]]
    if summary["covariate_names"]:
        st.caption(f"Covariates: {', '.join(summary['covariate_names'])}")
    st.dataframe(pd.DataFrame(dim_rows), use_container_width=True, hide_index=True)

    st.divider()

    # -- Main content: ELBO + R2 heatmap + Factor table --
    left_col, right_col = st.columns([1, 1.5])

    # Training convergence
    with left_col:
        if summary["training_history"]:
            fig_elbo = plot_elbo_curve(summary["training_history"])
            st.plotly_chart(fig_elbo, use_container_width=True)
        else:
            st.info("No training history available.")

    # Variance explained heatmap
    with right_col:
        if factor_data["r2"] is not None:
            fig_r2 = plot_r2_heatmap(
                factor_data["r2"], summary["factor_names"], summary["view_names"]
            )
            st.plotly_chart(fig_r2, use_container_width=True)
        else:
            st.info("Variance explained not available (observations may not have been saved with the model).")

    st.divider()

    # -- Factor summary table --
    st.subheader("Factor Summary")
    from components.data_loader import build_factor_summary_df
    factor_df = build_factor_summary_df(model, factor_data)

    # Style the dataframe
    def _highlight_type(val):
        if val == "sparse":
            return f"color: {SPARSE_COLOR}; font-weight: bold"
        elif val == "dense":
            return f"color: {DENSE_COLOR}; font-weight: bold"
        return ""

    styled = factor_df.style.map(_highlight_type, subset=["Type"])

    # Format numeric columns
    fmt = {}
    for c in factor_df.columns:
        if c.startswith("R2"):
            fmt[c] = "{:.1f}%"
        elif c in ("Zeta", "Temporal Strength", "Lengthscale", "Amplitude"):
            fmt[c] = "{:.3f}"
    styled = styled.format(fmt)

    st.dataframe(styled, use_container_width=True, hide_index=True)

    # Click-to-navigate: select a factor to jump to Factor Explorer
    factor_to_explore = st.selectbox(
        "Jump to Factor Explorer",
        options=[""] + factor_df["Factor"].tolist(),
        index=0,
        key="overview_factor_jump",
    )
    if factor_to_explore:
        st.session_state["selected_factor"] = factor_to_explore
        st.session_state["active_tab"] = 1
        st.rerun()
