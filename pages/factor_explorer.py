"""Page 2: Factor Explorer — deep-dive into a single latent factor."""

import numpy as np
import streamlit as st
import pandas as pd

from components.plots import (
    plot_temporal_trajectories,
    plot_loading_bars,
    plot_covariate_gamma_bars,
    plot_fidelity_refinement,
)
from components.utils import (
    SPARSE_COLOR, DENSE_COLOR, get_group_trajectories, sort_factors_by,
)


def render(model, factor_data, summary, enrichment=None):
    """Render the Factor Explorer page."""

    factor_names = summary["factor_names"]
    n_sparse = summary["n_sparse_factors"]

    # -- Factor selection with sort/filter --
    st.subheader("Factor Selection")
    sort_col, cov_col, factor_col = st.columns([1, 1, 2])

    with sort_col:
        sort_by = st.selectbox(
            "Sort factors by",
            ["R² (variance explained)", "Temporal strength", "Covariate association"],
            key="factor_sort",
        )

    covariate_idx = None
    with cov_col:
        if sort_by == "Covariate association" and summary["covariate_names"]:
            cov_name = st.selectbox(
                "Covariate",
                summary["covariate_names"],
                key="factor_sort_cov",
            )
            covariate_idx = summary["covariate_names"].index(cov_name)
        else:
            st.empty()

    # Sort factor names
    criterion_map = {
        "R² (variance explained)": "r2",
        "Temporal strength": "temporal",
        "Covariate association": "covariate",
    }
    sorted_names = sort_factors_by(
        factor_names, factor_data,
        criterion_map[sort_by],
        model=model,
        covariate_idx=covariate_idx,
    )

    # Pre-select from session state if navigated here
    default_idx = 0
    if "selected_factor" in st.session_state and st.session_state["selected_factor"] in sorted_names:
        default_idx = sorted_names.index(st.session_state["selected_factor"])

    with factor_col:
        selected_factor = st.selectbox(
            "Select factor",
            sorted_names,
            index=default_idx,
            key="factor_selector",
        )
    st.session_state["selected_factor"] = selected_factor
    k = factor_names.index(selected_factor)

    # -- Factor summary card --
    st.divider()
    is_sparse = k < n_sparse
    type_label = f"**Sparse** (prior: {selected_factor})" if is_sparse else "**Dense**"

    card_cols = st.columns(6)
    card_cols[0].markdown(f"**{selected_factor}**")
    card_cols[1].markdown(type_label)
    card_cols[2].metric("Zeta", f"{factor_data['zeta'][k]:.3f}")
    card_cols[3].metric("Lengthscale", f"{factor_data['lengthscales'][k]:.3f}")
    card_cols[4].metric("Amplitude", f"{factor_data['amplitudes'][k]:.3f}")

    if factor_data["r2"] is not None:
        total_r2 = sum(factor_data["r2"]["per_factor"][vn][k] for vn in summary["view_names"])
        card_cols[5].metric("R² Total", f"{total_r2:.1f}%")

    # Fidelity badge for sparse factors
    if is_sparse and enrichment is not None and enrichment.fidelity is not None:
        if selected_factor in enrichment.fidelity.index:
            fid_row = enrichment.fidelity.loc[selected_factor]
            fid_cols = st.columns(4)
            fid_cols[0].metric("Fidelity (AUROC)", f"{fid_row['fidelity']:.3f}")
            fid_cols[1].metric("Deviation", f"{fid_row['deviation']:.3f}")
            fid_cols[2].metric("Gini", f"{fid_row['gini']:.3f}")
            fid_cols[3].metric("Retained / Pruned / Recruited",
                               f"{int(fid_row['retained'])} / {int(fid_row['pruned'])} / {int(fid_row['recruited'])}")

    st.divider()

    # -- Main content: trajectories + loadings --
    traj_col, load_col = st.columns([1.2, 1])

    # Temporal trajectories
    with traj_col:
        z_k = factor_data["z"][:, :, k]  # (P, T)
        time_points = summary["time_points"]
        patient_masks = model.patient_masks_np

        # Grouping toggle
        group_mode = st.radio(
            "Display mode",
            ["All patients", "Group by covariate"],
            horizontal=True,
            key="traj_mode",
        )

        group_data = None
        show_individual = True
        if group_mode == "Group by covariate" and summary["covariate_names"] and model.covariates is not None:
            traj_cov = st.selectbox(
                "Group by",
                summary["covariate_names"],
                key="traj_group_cov",
            )
            c_idx = summary["covariate_names"].index(traj_cov)
            cov_vals = model.covariates[:, c_idx]

            # Detect categorical vs continuous
            unique_vals = np.unique(cov_vals[~np.isnan(cov_vals)])
            cov_type = "categorical" if len(unique_vals) <= 5 else "continuous"

            group_data = get_group_trajectories(
                z_k, cov_vals, patient_masks, time_points, cov_type
            )
            show_individual = st.checkbox("Show individual patients", value=True, key="traj_show_ind")

        fig_traj = plot_temporal_trajectories(
            z_k, time_points, patient_masks, summary["sample_names"],
            group_data=group_data,
            show_individual=show_individual,
            factor_name=selected_factor,
        )
        st.plotly_chart(fig_traj, use_container_width=True)

    # Loading composition
    with load_col:
        # View selector
        view_name = summary["view_names"][0]
        if len(summary["view_names"]) > 1:
            view_name = st.selectbox("View", summary["view_names"], key="loading_view")

        n_top = st.slider("Top N features", 5, 50, 20, key="loading_n_top")

        loadings_k = factor_data["loadings"][view_name][k, :]
        feat_names = summary["feature_names"][view_name]

        # Prior mask for sparse factors
        prior_mask_k = None
        if is_sparse and model.prior_masks is not None and view_name in model.prior_masks:
            prior_mask_k = model.prior_masks[view_name][k, :]

        fig_load = plot_loading_bars(
            loadings_k, feat_names, n_top=n_top,
            prior_mask_k=prior_mask_k,
            factor_name=selected_factor,
            view_name=view_name,
        )
        st.plotly_chart(fig_load, use_container_width=True)

    st.divider()

    # -- Enrichment results --
    enrich_col, cov_assoc_col = st.columns([1, 1])

    with enrich_col:
        st.subheader("Enrichment")
        if enrichment is not None:
            # Fidelity refinement bar for sparse factors
            if is_sparse and enrichment.fidelity is not None and selected_factor in enrichment.fidelity.index:
                fig_fid = plot_fidelity_refinement(
                    enrichment.fidelity.loc[selected_factor],
                    selected_factor,
                )
                st.plotly_chart(fig_fid, use_container_width=True)

            # Top enriched gene sets
            if enrichment.enrichment is not None:
                enr_df = enrichment.enrichment[enrichment.enrichment["factor"] == selected_factor].copy()
                if not enr_df.empty:
                    enr_df = enr_df.sort_values("pvalue").head(10)
                    display_cols = ["gene_set", "pvalue", "padj", "auroc"]
                    display_cols = [c for c in display_cols if c in enr_df.columns]

                    # Highlight the prior gene set
                    def _highlight_prior(row):
                        if is_sparse and row.get("gene_set") == selected_factor:
                            return ["background-color: rgba(106, 204, 101, 0.2)"] * len(row)
                        return [""] * len(row)

                    styled = enr_df[display_cols].style.apply(_highlight_prior, axis=1)
                    styled = styled.format({"pvalue": "{:.2e}", "padj": "{:.2e}", "auroc": "{:.3f}"})
                    st.dataframe(styled, use_container_width=True, hide_index=True)
                else:
                    st.caption("No enrichment results for this factor.")
            else:
                st.caption("No gene set enrichment results available.")
        else:
            st.info("No enrichment results loaded. Load enrichment results from the sidebar.")

    # -- Covariate association panel --
    with cov_assoc_col:
        st.subheader("Covariate Associations")
        if summary["covariate_names"] and factor_data["gamma"] is not None:
            gamma_k = factor_data["gamma"][:, k]

            # Get TD values if enrichment available
            td_k = None
            if enrichment is not None and enrichment.covariate is not None:
                cov_df = enrichment.covariate[enrichment.covariate["factor"] == selected_factor]
                if not cov_df.empty:
                    td_k = np.array([
                        cov_df.loc[cov_df["covariate"] == cn, "TD"].values[0]
                        if cn in cov_df["covariate"].values else 0.0
                        for cn in summary["covariate_names"]
                    ])

            fig_gamma = plot_covariate_gamma_bars(
                gamma_k, summary["covariate_names"],
                td_k=td_k, factor_name=selected_factor,
            )
            st.plotly_chart(fig_gamma, use_container_width=True)

            # Click to jump to Covariate Explorer
            cov_to_explore = st.selectbox(
                "Jump to Covariate Explorer",
                options=[""] + summary["covariate_names"],
                index=0,
                key="factor_cov_jump",
            )
            if cov_to_explore:
                st.session_state["selected_covariate"] = cov_to_explore
                st.session_state["active_tab"] = 2
                st.rerun()
        else:
            st.caption("No covariates in model.")
