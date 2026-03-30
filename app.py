"""tpacmon-explorer: Interactive Streamlit app for exploring trained tpacmon models."""

import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="tpacmon explorer",
    page_icon=":microscope:",
    layout="wide",
    initial_sidebar_state="expanded",
)

from components.data_loader import (
    load_model, load_enrichment, extract_model_summary, get_factor_data,
)


def main():
    # -- Sidebar: model loading + global controls --
    with st.sidebar:
        st.title("tpacmon explorer")
        st.caption("Interactive model exploration")

        st.subheader("Load Model")
        model_dir = st.text_input(
            "Model directory",
            value=st.session_state.get("model_dir", ""),
            placeholder="/path/to/saved_model/",
            key="model_dir_input",
        )

        load_btn = st.button("Load Model", type="primary", use_container_width=True)

        if load_btn and model_dir:
            model_path = Path(model_dir)
            if not model_path.exists():
                st.error(f"Directory not found: {model_dir}")
            elif not (model_path / "metadata.json").exists():
                st.error("Not a valid tpacmon model directory (missing metadata.json).")
            else:
                with st.spinner("Loading model..."):
                    try:
                        model = load_model(model_dir)
                        st.session_state["model"] = model
                        st.session_state["model_dir"] = model_dir
                        st.session_state["summary"] = extract_model_summary(model)
                        st.session_state["factor_data"] = get_factor_data(model)
                        st.success("Model loaded.")
                    except Exception as e:
                        st.error(f"Failed to load model: {e}")

        # Enrichment loading
        st.subheader("Enrichment Results")
        enrichment_path = st.text_input(
            "Enrichment file (.pkl or .json)",
            value=st.session_state.get("enrichment_path", ""),
            placeholder="/path/to/enrichment.pkl",
            key="enrichment_path_input",
        )
        load_enr_btn = st.button("Load Enrichment", use_container_width=True)

        if load_enr_btn and enrichment_path:
            enr_path = Path(enrichment_path)
            if not enr_path.exists():
                st.error(f"File not found: {enrichment_path}")
            else:
                with st.spinner("Loading enrichment..."):
                    try:
                        enrichment = load_enrichment(enrichment_path)
                        st.session_state["enrichment"] = enrichment
                        st.session_state["enrichment_path"] = enrichment_path
                        st.success("Enrichment loaded.")
                    except Exception as e:
                        st.error(f"Failed to load enrichment: {e}")

        # Run enrichment on demand
        if "model" in st.session_state and "enrichment" not in st.session_state:
            if st.button("Run Enrichment (no gene sets)", use_container_width=True):
                with st.spinner("Computing enrichment..."):
                    try:
                        from tpacmon.tools.enrichment import enrich_factors
                        model = st.session_state["model"]
                        enrichment = enrich_factors(model)
                        st.session_state["enrichment"] = enrichment
                        st.success("Enrichment computed.")
                    except Exception as e:
                        st.error(f"Enrichment failed: {e}")

        st.divider()
        if "model" in st.session_state:
            s = st.session_state["summary"]
            st.caption(
                f"**Loaded**: {s['n_patients']}P x {s['n_timepoints']}T x {s['n_factors']}K | "
                f"{', '.join(s['view_names'])}"
            )

    # -- Main area --
    if "model" not in st.session_state:
        st.markdown("## Welcome to tpacmon explorer")
        st.markdown(
            "Load a trained tpacmon model from the sidebar to begin exploring.\n\n"
            "Point to a directory containing `metadata.json`, `params.npz`, and `structure.npz` "
            "produced by `model.save()`."
        )
        return

    model = st.session_state["model"]
    factor_data = st.session_state["factor_data"]
    summary = st.session_state["summary"]
    enrichment = st.session_state.get("enrichment")

    # Tab navigation with linked selection
    active_tab = st.session_state.get("active_tab", 0)
    tab_names = ["Model Overview", "Factor Explorer", "Covariate Explorer"]
    tabs = st.tabs(tab_names)

    with tabs[0]:
        from pages.overview import render as render_overview
        render_overview(model, factor_data, summary)

    with tabs[1]:
        from pages.factor_explorer import render as render_factor
        render_factor(model, factor_data, summary, enrichment)

    with tabs[2]:
        from pages.covariate_explorer import render as render_covariate
        render_covariate(model, factor_data, summary, enrichment)


if __name__ == "__main__":
    main()
