"""NetGuard AI — Machine Learning-Based Network Anomaly Detection System.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import DATASET_DIR, MODEL_DISPLAY_NAMES, THEME
from src.data_loader import (
    discover_dataset_files,
    get_missing_dataset_files,
    load_feature_descriptions,
    load_traffic_csv,
)
from src.database import DetectionHistoryDB
from src.prediction import (
    ModelBundle,
    load_model_bundle,
    predict_traffic,
    predictions_to_csv_bytes,
)
from src.preprocessing import validate_upload_schema
from src.visualization import (
    plot_anomaly_score_histogram,
    plot_attack_category_distribution,
    plot_confusion_matrix_plotly,
    plot_feature_importance,
    plot_model_comparison_bar,
    plot_normal_vs_malicious,
    plot_protocol_distribution,
    plot_roc_curves,
    plot_traffic_trends,
    plot_traffic_volume,
)

# ---------------------------------------------------------------------------
# Page config & custom dark cybersecurity styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="NETGUARD AI — Network Anomaly Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = f"""
<style>
    .stApp {{
        background: radial-gradient(circle at top right, #0F1A2E 0%, {THEME['bg_primary']} 52%);
        color: {THEME['text_primary']};
    }}
    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #0D1424 0%, #090E1A 100%);
        border-right: 1px solid {THEME['border']};
    }}
    .ng-hero {{
        padding: 1.25rem 1.6rem;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(6,182,212,0.14) 0%, rgba(17,24,39,0.92) 55%, rgba(59,130,246,0.10) 100%);
        border: 1px solid {THEME['border']};
        margin-bottom: 1.2rem;
    }}
    .ng-hero-title {{
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        color: #F8FAFC;
        margin: 0;
    }}
    .ng-hero-sub {{
        font-size: 0.95rem;
        color: {THEME['accent_cyan']};
        margin: 0.25rem 0 0 0;
        font-weight: 500;
    }}
    .ng-kpi {{
        background: linear-gradient(180deg, {THEME['bg_card']} 0%, #101726 100%);
        border: 1px solid {THEME['border']};
        border-radius: 12px;
        padding: 1rem 1.1rem;
        height: 100%;
    }}
    .ng-kpi-label {{
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: {THEME['text_secondary']};
        margin-bottom: 0.35rem;
        font-weight: 600;
    }}
    .ng-kpi-value {{
        font-size: 1.55rem;
        font-weight: 700;
        color: {THEME['text_primary']};
        line-height: 1.2;
    }}
    .ng-kpi-foot {{
        font-size: 0.78rem;
        color: {THEME['text_secondary']};
        margin-top: 0.25rem;
    }}
    .ng-card {{
        background: rgba(21, 30, 46, 0.78);
        border: 1px solid {THEME['border']};
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 1rem;
    }}
    .ng-badge {{
        display: inline-block;
        padding: 0.22rem 0.6rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.03em;
    }}
    .ng-badge-ok {{ background: rgba(16,185,129,0.16); color: #34D399; border: 1px solid rgba(16,185,129,0.4); }}
    .ng-badge-warn {{ background: rgba(245,158,11,0.15); color: #FBBF24; border: 1px solid rgba(245,158,11,0.4); }}
    .ng-badge-err {{ background: rgba(239,68,68,0.15); color: #F87171; border: 1px solid rgba(239,68,68,0.4); }}
    .ng-badge-info {{ background: rgba(6,182,212,0.15); color: #22D3EE; border: 1px solid rgba(6,182,212,0.4); }}
    div.stDownloadButton > button, div.stButton > button {{
        border-radius: 8px;
        font-weight: 600;
    }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached resource loaders & helpers
# ---------------------------------------------------------------------------
@st.cache_resource
def get_db() -> DetectionHistoryDB:
    return DetectionHistoryDB()


@st.cache_resource
def get_model_bundle() -> ModelBundle:
    return load_model_bundle()


@st.cache_data(show_spinner=False)
def get_feature_dict_df() -> pd.DataFrame:
    return load_feature_descriptions()


def kpi_card(label: str, value: str, foot: str = "", accent: str | None = None) -> None:
    color_style = f"color: {accent};" if accent else ""
    st.markdown(
        f"""
        <div class="ng-kpi">
            <div class="ng-kpi-label">{label}</div>
            <div class="ng-kpi-value" style="{color_style}">{value}</div>
            <div class="ng-kpi-foot">{foot}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_header(page_title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="ng-hero">
            <div class="ng-hero-title">NETGUARD AI &nbsp;<span style="color:{THEME['text_secondary']};font-weight:400;font-size:1.1rem;">/ {page_title}</span></div>
            <div class="ng-hero-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_missing_data_banner(missing_files: list[str], bundle: ModelBundle) -> None:
    if missing_files:
        files_html = ", ".join(f"<code>{f}</code>" for f in missing_files)
        st.warning(
            f"**Dataset Required:** Missing {len(missing_files)} UNSW-NB15 traffic file(s): "
            f"{', '.join(missing_files)}. Place them in `{DATASET_DIR}` and run "
            f"`python train_model.py`. NetGuard AI will **never** generate fake traffic records "
            f"or invent evaluation results."
        )
        st.markdown(
            f"""
            <div class="ng-card">
                <span class="ng-badge ng-badge-warn">DATA PENDING</span>
                <p style="margin:0.6rem 0 0.2rem 0;color:{THEME['text_primary']};">
                    Required CSV files not yet detected: {files_html}
                </p>
                <p style="margin:0;color:{THEME['text_secondary']};font-size:0.88rem;">
                    Note: <code>NUSW-NB15_features.csv</code> is preserved as the feature dictionary
                    reference only and cannot be used as training data.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif not bundle.is_ready:
        st.info(
            "Dataset files detected! Run **`python train_model.py`** in your terminal once to train "
            "Random Forest, Decision Tree, and Isolation Forest, then refresh this page."
        )


def _format_pct(val: float | None) -> str:
    return f"{val * 100:.2f}%" if val is not None else "N/A"


def _format_num(val: float | None, decimals: int = 4) -> str:
    return f"{val:.{decimals}f}" if val is not None else "N/A"


# ---------------------------------------------------------------------------
# Sidebar navigation & system status
# ---------------------------------------------------------------------------
bundle = get_model_bundle()
db = get_db()
discovered = discover_dataset_files()
missing_files = get_missing_dataset_files()

with st.sidebar:
    st.markdown(
        f"""
        <div style="padding:0.4rem 0 0.8rem 0;">
            <div style="font-size:1.35rem;font-weight:800;letter-spacing:0.06em;color:#F8FAFC;">🛡️ NETGUARD AI</div>
            <div style="font-size:0.78rem;color:{THEME['text_secondary']};margin-top:0.15rem;">
                ML-Based Network Anomaly Detection
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        options=[
            "Dashboard",
            "Traffic Analysis",
            "Threat Detection",
            "Model Performance",
            "Detection History",
            "About Project",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(f"<div class='ng-kpi-label'>Active Model Selector</div>", unsafe_allow_html=True)
    if bundle.is_ready:
        selected_model_key = st.selectbox(
            "Model",
            options=bundle.available_model_keys,
            format_func=lambda k: MODEL_DISPLAY_NAMES.get(k, k),
            label_visibility="collapsed",
        )
    else:
        selected_model_key = None
        st.caption("No trained models loaded yet.")

    st.markdown("---")
    st.markdown(f"<div class='ng-kpi-label'>System Status</div>", unsafe_allow_html=True)
    if discovered["features"]:
        st.markdown("<span class='ng-badge ng-badge-info'>Features Ref: Loaded</span>", unsafe_allow_html=True)
    if not missing_files:
        st.markdown("<span class='ng-badge ng-badge-ok'>Traffic CSVs: Ready</span>", unsafe_allow_html=True)
    else:
        st.markdown("<span class='ng-badge ng-badge-warn'>Traffic CSVs: Missing</span>", unsafe_allow_html=True)

    if bundle.is_ready:
        st.markdown(
            f"<span class='ng-badge ng-badge-ok'>Models: {len(bundle.models)} Ready</span>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown("<span class='ng-badge ng-badge-err'>Models: Not Trained</span>", unsafe_allow_html=True)

    if st.button("↻ Reload Models & Status", width="stretch"):
        get_model_bundle.clear()
        get_feature_dict_df.clear()
        st.rerun()

    st.markdown(
        f"""
        <div style="margin-top:1.2rem;font-size:0.74rem;color:{THEME['text_secondary']};line-height:1.45;">
            <b>Scope:</b> Offline recorded traffic CSV analysis only. Not a live packet sniffer
            or future attack predictor.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# PAGE 1: DASHBOARD
# ---------------------------------------------------------------------------
def page_dashboard() -> None:
    render_header("Dashboard", "Machine Learning-Based Network Anomaly Detection System")
    render_missing_data_banner(missing_files, bundle)

    # Prefer latest live uploaded session predictions if available; otherwise show official test split metrics
    latest_results: pd.DataFrame | None = st.session_state.get("latest_results")
    latest_summary: dict | None = st.session_state.get("latest_summary")
    latest_raw_df: pd.DataFrame | None = st.session_state.get("latest_raw_df")

    if latest_results is not None and latest_summary is not None:
        st.caption(
            f"Showing actual prediction statistics from your latest analyzed upload: "
            f"**{st.session_state.get('latest_filename', 'uploaded.csv')}** "
            f"({latest_summary['model_name']})"
        )
        total_rec = latest_summary["total_records"]
        norm_cnt = latest_summary["normal_count"]
        mal_cnt = latest_summary["malicious_count"]
        anom_pct = latest_summary["anomaly_percentage"]
        top_cat = latest_summary["top_attack_category"]
        model_label = latest_summary["model_name"]
        cat_counts = latest_results["attack_category_pred"].value_counts()
        source_df = latest_raw_df if latest_raw_df is not None else latest_results
    elif bundle.metrics.get("dataset", {}).get("test_profile"):
        test_prof = bundle.metrics["dataset"]["test_profile"]
        st.caption("Showing factual statistics from the **official UNSW-NB15 testing split** (upload a CSV on Traffic Analysis to analyze new records).")
        total_rec = int(test_prof["rows"])
        bin_dist = test_prof.get("binary_distribution", {})
        norm_cnt = int(bin_dist.get("0", bin_dist.get("0.0", 0)))
        mal_cnt = int(bin_dist.get("1", bin_dist.get("1.0", 0)))
        anom_pct = (mal_cnt / total_rec * 100.0) if total_rec else 0.0
        raw_cats = test_prof.get("attack_category_distribution", {})
        attack_only = {k: v for k, v in raw_cats.items() if str(k).lower() not in {"normal", "unknown"}}
        top_cat = max(attack_only, key=attack_only.get) if attack_only else "N/A"
        model_label = MODEL_DISPLAY_NAMES.get(selected_model_key or "", "N/A")
        cat_counts = pd.Series(raw_cats) if raw_cats else pd.Series(dtype="int64")
        source_df = None
        if discovered["test"] is not None:
            try:
                source_df = load_traffic_csv(discovered["test"])
            except Exception:
                source_df = None
    else:
        # Clean empty state with zero fake numbers
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_card("Total Analyzed Records", "—", "Awaiting dataset / upload")
        with c2:
            kpi_card("Normal Traffic", "—", "No data loaded", THEME["normal_green"])
        with c3:
            kpi_card("Malicious / Flagged", "—", "No data loaded", THEME["attack_red"])
        with c4:
            kpi_card("Active Model", "Not Loaded", "Run train_model.py", THEME["warning_amber"])

        st.markdown("### Loaded Reference Metadata (`NUSW-NB15_features.csv`)")
        feat_df = get_feature_dict_df()
        if not feat_df.empty:
            st.caption(
                f"Verified **{len(feat_df)}** feature definitions from the uploaded reference CSV "
                "(displayed for documentation only — NOT used as training data)."
            )
            st.dataframe(feat_df.drop(columns=["canonical_name"], errors="ignore"), width="stretch", height=340)
        return

    # KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        kpi_card("Total Analyzed Records", f"{total_rec:,}", "Actual loaded / predicted")
    with c2:
        kpi_card("Normal Traffic", f"{norm_cnt:,}", "Classified benign", THEME["normal_green"])
    with c3:
        kpi_card("Malicious / Flagged", f"{mal_cnt:,}", "Requires analyst review", THEME["attack_red"])
    with c4:
        kpi_card("Anomaly / Attack %", f"{anom_pct:.2f}%", "Share of total records", THEME["warning_amber"])
    with c5:
        kpi_card("Top Attack Category", str(top_cat), f"Model: {model_label}", THEME["accent_cyan"])

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    # Row 1 charts
    col_l, col_r = st.columns(2)
    with col_l:
        st.plotly_chart(plot_normal_vs_malicious(norm_cnt, mal_cnt), width="stretch")
    with col_r:
        if not cat_counts.empty:
            st.plotly_chart(plot_attack_category_distribution(cat_counts), width="stretch")
        else:
            st.info("Attack category distribution is unavailable for this dataset.")

    # Row 2 charts: Protocol + Traffic Volume
    col_a, col_b = st.columns(2)
    with col_a:
        if source_df is not None:
            proto_fig = plot_protocol_distribution(source_df)
            if proto_fig is not None:
                st.plotly_chart(proto_fig, width="stretch")
            else:
                st.info("No `proto` column found for protocol distribution.")
    with col_b:
        if source_df is not None:
            vol_fig = plot_traffic_volume(source_df)
            if vol_fig is not None:
                st.plotly_chart(vol_fig, width="stretch")
            else:
                st.info("No `sbytes`/`dbytes` columns found for traffic volume analysis.")

    # Timestamp trends (only if timestamps exist in data)
    if source_df is not None:
        trend_fig = plot_traffic_trends(source_df)
        if trend_fig is not None:
            st.plotly_chart(trend_fig, width="stretch")

    # Model performance overview
    binary_models = bundle.metrics.get("binary_models", {})
    if binary_models:
        st.plotly_chart(plot_model_comparison_bar(binary_models), width="stretch")


# ---------------------------------------------------------------------------
# PAGE 2: TRAFFIC ANALYSIS
# ---------------------------------------------------------------------------
def page_traffic_analysis() -> None:
    render_header("Traffic Analysis", "Upload recorded network traffic CSVs for schema validation & ML inference")

    if not bundle.is_ready:
        render_missing_data_banner(missing_files, bundle)
        return

    with st.expander("Required Feature Schema", expanded=False):
        req = bundle.preprocessor.required_features if bundle.preprocessor else []
        st.write(f"Expecting **{len(req)}** input feature columns (targets and identifiers are automatically excluded):")
        st.code(", ".join(req), language="text")

    uploaded = st.file_uploader("Upload Network Traffic CSV", type=["csv"])

    col_sel, col_btn = st.columns([2, 1])
    with col_sel:
        model_key = st.selectbox(
            "Select Trained Model for Analysis",
            options=bundle.available_model_keys,
            index=bundle.available_model_keys.index(selected_model_key) if selected_model_key in bundle.available_model_keys else 0,
            format_func=lambda k: MODEL_DISPLAY_NAMES.get(k, k),
        )

    if uploaded is None:
        st.info("Upload a UNSW-NB15 compatible CSV file to preview records, validate columns, and run predictions.")
        return

    try:
        raw_df = load_traffic_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read uploaded CSV: {exc}")
        return

    st.success(f"Loaded **{uploaded.name}** — **{len(raw_df):,}** rows, **{raw_df.shape[1]}** columns.")

    # Preview & schema validation
    tab_preview, tab_cols, tab_schema = st.tabs(["Data Preview", "Available Columns", "Schema Validation"])
    with tab_preview:
        st.dataframe(raw_df.head(100), width="stretch")
    with tab_cols:
        col_info = pd.DataFrame(
            {
                "Column": raw_df.columns,
                "Dtype": raw_df.dtypes.astype(str).values,
                "Missing": raw_df.isna().sum().values,
                "Unique": raw_df.nunique(dropna=True).values,
            }
        )
        st.dataframe(col_info, width="stretch", height=320)
    with tab_schema:
        validation = validate_upload_schema(raw_df, bundle.preprocessor.required_features)
        if validation["is_valid"]:
            st.success(
                f"Schema valid: all **{validation['required_count']}** required model features are present."
            )
            if validation["extra_columns"]:
                st.caption(f"Ignored extra column(s): {', '.join(validation['extra_columns'][:20])}")
        else:
            st.error(
                f"Schema mismatch: missing **{len(validation['missing_features'])}** required column(s): "
                + ", ".join(validation["missing_features"])
            )
            return

    run_clicked = st.button("▶ Analyze Network Traffic", type="primary")
    if run_clicked:
        with st.spinner("Running preprocessing pipeline and model inference..."):
            try:
                results_df, summary = predict_traffic(raw_df, bundle, model_key)
                st.session_state["latest_results"] = results_df
                st.session_state["latest_summary"] = summary
                st.session_state["latest_raw_df"] = raw_df
                st.session_state["latest_filename"] = uploaded.name

                db.log_analysis(
                    filename=uploaded.name,
                    total_records=summary["total_records"],
                    normal_count=summary["normal_count"],
                    malicious_count=summary["malicious_count"],
                    selected_model=summary["model_name"],
                    top_attack_category=summary["top_attack_category"],
                    notes=summary.get("note", ""),
                )
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                return

    if st.session_state.get("latest_results") is not None and st.session_state.get("latest_filename") == uploaded.name:
        res = st.session_state["latest_results"]
        summ = st.session_state["latest_summary"]

        st.markdown("### Prediction Summary")
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            kpi_card("Analyzed Records", f"{summ['total_records']:,}", summ["model_name"])
        with s2:
            kpi_card("Normal", f"{summ['normal_count']:,}", "No attack flag", THEME["normal_green"])
        with s3:
            kpi_card("Flagged / Anomalous", f"{summ['malicious_count']:,}", "Needs review", THEME["attack_red"])
        with s4:
            kpi_card("Flagged Share", f"{summ['anomaly_percentage']:.2f}%", summ["top_attack_category"], THEME["warning_amber"])

        st.caption(summ.get("note", ""))

        display_cols = [
            c
            for c in [
                "record_id",
                "predicted_class",
                "prediction_confidence",
                "anomaly_score",
                "prediction_status",
                "proto",
                "service",
                "state",
                "sbytes",
                "dbytes",
            ]
            if c in res.columns
        ]
        st.dataframe(res[display_cols].head(500), width="stretch", height=400)
        if len(res) > 500:
            st.caption(f"Showing first 500 of {len(res):,} rows in table. Download CSV for full results.")

        st.download_button(
            label="⬇ Download Prediction Results (CSV)",
            data=predictions_to_csv_bytes(res),
            file_name=f"netguard_predictions_{uploaded.name}",
            mime="text/csv",
            type="primary",
        )


# ---------------------------------------------------------------------------
# PAGE 3: THREAT DETECTION
# ---------------------------------------------------------------------------
def page_threat_detection() -> None:
    render_header("Threat Detection", "Inspect flagged potentially malicious or statistically anomalous traffic records")

    st.info(
        "**Important Distinction:** Flagged records below are **Machine Learning predictions or "
        "statistical anomalies**, NOT confirmed security incidents. Human analyst verification is required."
    )

    res: pd.DataFrame | None = st.session_state.get("latest_results")
    summ: dict | None = st.session_state.get("latest_summary")

    if res is None or summ is None:
        st.warning(
            "No uploaded traffic predictions exist in the current session yet. "
            "Go to **Traffic Analysis** to upload a CSV and run a model."
        )
        return

    flagged = res[res["is_malicious_flag"] == 1].copy()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Total Analyzed", f"{len(res):,}", summ["model_name"])
    with c2:
        kpi_card("Suspicious / Flagged", f"{len(flagged):,}", "Predicted attack or outlier", THEME["attack_red"])
    with c3:
        kpi_card("Normal Records", f"{len(res) - len(flagged):,}", "No flag raised", THEME["normal_green"])
    with c4:
        avg_conf = flagged["prediction_confidence"].dropna().mean() if "prediction_confidence" in flagged else None
        kpi_card(
            "Avg. Confidence",
            f"{avg_conf * 100:.1f}%" if pd.notna(avg_conf) else "N/A (Unsupervised)",
            "On flagged records",
            THEME["accent_cyan"],
        )

    if flagged.empty:
        st.success("No records were flagged as malicious or anomalous in this analysis run.")
        return

    col_l, col_r = st.columns(2)
    with col_l:
        cat_vc = flagged["attack_category_pred"].value_counts()
        st.plotly_chart(plot_attack_category_distribution(cat_vc, title="Flagged Records by Predicted Category"), width="stretch")
    with col_r:
        if "anomaly_score" in res.columns and res["anomaly_score"].notna().any():
            st.plotly_chart(
                plot_anomaly_score_histogram(res["anomaly_score"].to_numpy(), res["is_malicious_flag"].to_numpy()),
                width="stretch",
            )
        else:
            st.plotly_chart(plot_normal_vs_malicious(len(res) - len(flagged), len(flagged)), width="stretch")

    st.markdown("### Flagged Record Explorer")
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        cats = ["All"] + sorted(flagged["attack_category_pred"].astype(str).unique().tolist())
        chosen_cat = st.selectbox("Filter by Attack Category", cats)
    with f_col2:
        if "prediction_confidence" in flagged.columns and flagged["prediction_confidence"].notna().any():
            min_conf = st.slider("Minimum Prediction Confidence", 0.0, 1.0, 0.0, 0.05)
        else:
            min_conf = 0.0

    filtered = flagged.copy()
    if chosen_cat != "All":
        filtered = filtered[filtered["attack_category_pred"] == chosen_cat]
    if min_conf > 0 and "prediction_confidence" in filtered.columns:
        filtered = filtered[filtered["prediction_confidence"].fillna(0) >= min_conf]

    view_cols = [
        c
        for c in [
            "record_id",
            "attack_category_pred",
            "prediction_confidence",
            "anomaly_score",
            "prediction_status",
            "proto",
            "service",
            "state",
            "dur",
            "sbytes",
            "dbytes",
            "spkts",
            "dpkts",
        ]
        if c in filtered.columns
    ]
    st.dataframe(filtered[view_cols].head(500), width="stretch", height=380)
    st.caption(f"Displaying {min(len(filtered), 500):,} of {len(filtered):,} filtered suspicious records.")
    st.download_button(
        "⬇ Export Flagged Records (CSV)",
        data=predictions_to_csv_bytes(filtered),
        file_name="netguard_flagged_records.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# PAGE 4: MODEL PERFORMANCE
# ---------------------------------------------------------------------------
def page_model_performance() -> None:
    render_header("Model Performance", "Genuine evaluation metrics from the official UNSW-NB15 testing split")

    metrics = bundle.metrics
    if not metrics or not metrics.get("binary_models"):
        render_missing_data_banner(missing_files, bundle)
        return

    st.caption(
        f"Evaluated on official test split — Generated: **{metrics.get('generated_at', 'N/A')}** | "
        f"Scikit-learn: **{metrics.get('sklearn_version', 'N/A')}**"
    )

    leakage = metrics.get("dataset", {}).get("leakage_check", {})
    if leakage.get("overlap_warning"):
        st.warning(
            f"Leakage Audit Notice: {leakage.get('test_rows_matching_train', 0):,} test rows "
            f"({leakage.get('overlap_percentage', 0):.2f}%) match exact feature vectors in the training set."
        )

    tab_bin, tab_multi, tab_iso, tab_data = st.tabs(
        ["Binary Classifiers", "Multiclass Attack Categories", "Isolation Forest (Unsupervised)", "Dataset & Leakage Audit"]
    )

    with tab_bin:
        bin_models = metrics.get("binary_models", {})
        comp_rows = []
        for m in bin_models.values():
            comp_rows.append(
                {
                    "Model": m["model_name"],
                    "Accuracy": _format_pct(m.get("accuracy")),
                    "Precision": _format_pct(m.get("precision")),
                    "Recall": _format_pct(m.get("recall")),
                    "F1-Score": _format_pct(m.get("f1_score")),
                    "FPR": _format_pct(m.get("false_positive_rate")),
                    "ROC-AUC": _format_num(m.get("roc_auc")),
                    "Train Time (s)": _format_num(m.get("train_time_sec"), 2),
                    "Predict Time (s)": _format_num(m.get("predict_time_sec"), 3),
                }
            )
        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

        st.info(
            "**Why Accuracy Alone Is Insufficient:** In intrusion detection, class imbalance can "
            "mask poor threat recall or excessive false alarms. Evaluate **Precision** (alarm trustworthiness), "
            "**Recall** (attack detection coverage), **F1-score** (balance), and **False Positive Rate (FPR)** together."
        )

        col_l, col_r = st.columns(2)
        with col_l:
            st.plotly_chart(plot_model_comparison_bar(bin_models), width="stretch")
        with col_r:
            roc_fig = plot_roc_curves(bin_models)
            if roc_fig:
                st.plotly_chart(roc_fig, width="stretch")

        cm_cols = st.columns(len(bin_models))
        for col, m in zip(cm_cols, bin_models.values()):
            with col:
                st.plotly_chart(
                    plot_confusion_matrix_plotly(m["confusion_matrix"], m["labels"], f"{m['model_name']} Confusion Matrix"),
                    width="stretch",
                )

        # Feature importances from Random Forest
        rf_top = bin_models.get("random_forest", {}).get("top_features")
        if rf_top:
            fi_fig = plot_feature_importance(rf_top)
            if fi_fig:
                st.plotly_chart(fi_fig, width="stretch")

        with st.expander("Detailed Classification Reports (Binary)"):
            for m in bin_models.values():
                st.markdown(f"**{m['model_name']}**")
                st.dataframe(pd.DataFrame(m["classification_report"]).T.round(4), width="stretch")

    with tab_multi:
        multi_models = metrics.get("multiclass_models", {})
        if not multi_models:
            st.info("Multiclass evaluation is not available (dataset lacked valid `attack_cat` labels).")
        else:
            m_rows = []
            for m in multi_models.values():
                m_rows.append(
                    {
                        "Model": m["model_name"],
                        "Accuracy": _format_pct(m.get("accuracy")),
                        "Precision (Macro)": _format_pct(m.get("precision_macro")),
                        "Recall (Macro)": _format_pct(m.get("recall_macro")),
                        "F1 (Macro)": _format_pct(m.get("f1_macro")),
                        "F1 (Weighted)": _format_pct(m.get("f1_weighted")),
                        "ROC-AUC (OvR W.)": _format_num(m.get("roc_auc_weighted_ovr")),
                        "Train Time (s)": _format_num(m.get("train_time_sec"), 2),
                    }
                )
            st.dataframe(pd.DataFrame(m_rows), width="stretch", hide_index=True)

            chosen_m = st.selectbox(
                "Inspect Multiclass Matrix & Report",
                list(multi_models.keys()),
                format_func=lambda k: multi_models[k]["model_name"],
            )
            entry = multi_models[chosen_m]
            st.plotly_chart(
                plot_confusion_matrix_plotly(entry["confusion_matrix"], entry["labels"], f"{entry['model_name']} Confusion Matrix"),
                width="stretch",
            )
            st.dataframe(pd.DataFrame(entry["classification_report"]).T.round(4), width="stretch")

    with tab_iso:
        iso_m = metrics.get("unsupervised_models", {}).get("isolation_forest")
        if not iso_m:
            st.info("No Isolation Forest evaluation found.")
        else:
            st.warning(iso_m.get("note", ""))
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                kpi_card("Total Evaluated", f"{iso_m['total_records']:,}")
            with c2:
                kpi_card("Flagged Anomalies", f"{iso_m['flagged_anomalies']:,}", f"{iso_m['anomaly_rate_pct']:.2f}%", THEME["anomaly_purple"])
            with c3:
                kpi_card("Normal Inliers", f"{iso_m['normal_inliers']:,}", accent=THEME["normal_green"])
            with c4:
                kpi_card("Train Time", f"{iso_m.get('train_time_sec', 0):.2f}s", f"Contamination: {iso_m.get('contamination', 'auto')}")

            st.markdown("#### Anomaly Score Summary")
            st.json(iso_m.get("score_summary", {}))

            post_hoc = iso_m.get("post_hoc_comparison_with_labels")
            if post_hoc:
                st.markdown("#### Post-Hoc Academic Comparison vs. Test Labels")
                st.caption(post_hoc.get("caveat", ""))
                ph_cols = st.columns(5)
                for col, (lbl, val) in zip(
                    ph_cols,
                    [
                        ("Precision", _format_pct(post_hoc.get("precision"))),
                        ("Recall", _format_pct(post_hoc.get("recall"))),
                        ("F1-Score", _format_pct(post_hoc.get("f1_score"))),
                        ("FPR", _format_pct(post_hoc.get("false_positive_rate"))),
                        ("ROC-AUC (Score)", _format_num(post_hoc.get("roc_auc_from_anomaly_score"))),
                    ],
                ):
                    with col:
                        kpi_card(lbl, val)
                st.plotly_chart(
                    plot_confusion_matrix_plotly(
                        post_hoc["confusion_matrix"],
                        post_hoc["labels"],
                        "Isolation Forest Post-Hoc Outlier vs. Label Matrix",
                    ),
                    width="stretch",
                )

    with tab_data:
        tr_p = metrics["dataset"]["train_profile"]
        te_p = metrics["dataset"]["test_profile"]
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Split": "Training",
                        "Rows": tr_p["rows"],
                        "Cols": tr_p["columns"],
                        "Duplicates": tr_p["duplicate_rows"],
                        "Missing Values": tr_p["total_missing_values"],
                        "Infinite Values": tr_p["infinite_values"],
                    },
                    {
                        "Split": "Testing",
                        "Rows": te_p["rows"],
                        "Cols": te_p["columns"],
                        "Duplicates": te_p["duplicate_rows"],
                        "Missing Values": te_p["total_missing_values"],
                        "Infinite Values": te_p["infinite_values"],
                    },
                ]
            ),
            width="stretch",
            hide_index=True,
        )
        st.markdown("**Excluded Columns (Leakage Prevention):**")
        st.code(", ".join(metrics.get("preprocessing", {}).get("excluded_columns", [])), language="text")


# ---------------------------------------------------------------------------
# PAGE 5: DETECTION HISTORY
# ---------------------------------------------------------------------------
def page_detection_history() -> None:
    render_header("Detection History", "SQLite-backed audit log of Traffic Analysis runs (no sensitive PII stored)")

    stats = db.get_summary_stats()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Saved Runs", f"{stats['total_runs']:,}")
    with c2:
        kpi_card("Total Records Logged", f"{stats['total_records']:,}")
    with c3:
        kpi_card("Normal Predictions", f"{stats['total_normal']:,}", accent=THEME["normal_green"])
    with c4:
        kpi_card("Flagged Predictions", f"{stats['total_malicious']:,}", accent=THEME["attack_red"])

    history_df = db.fetch_history()
    if history_df.empty:
        st.info("No analysis runs logged yet. Upload and analyze a CSV on **Traffic Analysis** to record history.")
        return

    st.dataframe(history_df, width="stretch", hide_index=True, height=380)

    col_dl, col_clr = st.columns([2, 1])
    with col_dl:
        st.download_button(
            "⬇ Export History (CSV)",
            data=db.export_csv_bytes(),
            file_name="netguard_detection_history.csv",
            mime="text/csv",
        )
    with col_clr:
        with st.popover("🗑 Clear History"):
            st.warning("This permanently deletes all saved run summaries.")
            if st.button("Confirm Clear All", type="primary"):
                db.clear_history()
                st.rerun()


# ---------------------------------------------------------------------------
# PAGE 6: ABOUT PROJECT
# ---------------------------------------------------------------------------
def page_about() -> None:
    render_header("About Project", "System architecture, methodology, dataset attribution, and honest limitations")

    st.markdown(
        f"""
        <div class="ng-card">
            <h3 style="margin-top:0;color:{THEME['accent_cyan']};">Project Introduction</h3>
            <p style="color:{THEME['text_primary']};line-height:1.6;">
                <b>NetGuard AI</b> is a Machine Learning-based network anomaly detection and classification
                application built for analyzing recorded network flow datasets (CSV format) using the
                <b>UNSW-NB15</b> benchmark. It pairs reproducible, leakage-free model training with an
                interactive cybersecurity dashboard designed for academic evaluation and transparent analysis.
            </p>
            <h4 style="color:{THEME['accent_cyan']};">Problem Statement & Objectives</h4>
            <ul style="color:{THEME['text_primary']};line-height:1.65;">
                <li>Separate normal from malicious network traffic using supervised ensemble and tree models.</li>
                <li>Support multiclass attack category classification where reliable labels exist.</li>
                <li>Detect unusual statistical outliers using label-free unsupervised anomaly detection.</li>
                <li>Prevent target leakage, handle unseen categories safely, and evaluate honestly beyond raw accuracy.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_s, col_u = st.columns(2)
    with col_s:
        st.markdown(
            f"""
            <div class="ng-card">
                <h4 style="margin-top:0;color:{THEME['normal_green']};">Supervised Learning</h4>
                <p style="color:{THEME['text_secondary']};font-size:0.92rem;line-height:1.55;">
                    <b>Random Forest</b> and <b>Decision Tree</b> learn directly from labeled training
                    records (<code>label</code> for binary, <code>attack_cat</code> for multiclass).
                    They excel at recognizing known attack signatures and flow patterns represented
                    in the training data.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_u:
        st.markdown(
            f"""
            <div class="ng-card">
                <h4 style="margin-top:0;color:{THEME['anomaly_purple']};">Unsupervised Learning</h4>
                <p style="color:{THEME['text_secondary']};font-size:0.92rem;line-height:1.55;">
                    <b>Isolation Forest</b> trains strictly <b>without</b> attack labels. It isolates
                    unusual feature combinations using random partitions and outputs an anomaly score.
                    Outliers are statistically unusual — they are <b>not</b> automatically confirmed attacks.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="ng-card">
            <h4 style="margin-top:0;color:{THEME['warning_amber']};">System Workflow</h4>
            <p style="color:{THEME['text_primary']};font-family:monospace;font-size:0.9rem;">
                UNSW-NB15 CSVs &rarr; Validation &amp; Profiling &rarr; Leakage-Free ColumnTransformer
                &rarr; Random Forest / Decision Tree / Isolation Forest &rarr; Official Test Evaluation
                &rarr; Joblib Artifacts &rarr; Streamlit Dashboard + SQLite History + CSV Export
            </p>
            <h4 style="color:{THEME['attack_red']};">Honest Limitations</h4>
            <ul style="color:{THEME['text_secondary']};line-height:1.6;">
                <li>Processes <b>recorded CSV traffic files only</b>; does not monitor live network interfaces or packets.</li>
                <li>Does <b>not</b> predict future cyberattacks; classifies and scores observed traffic records.</li>
                <li>Flagged records are probabilistic ML outputs, never confirmed security incidents.</li>
                <li>Model generalization is bounded by UNSW-NB15's 2015 cyber-range traffic distribution.</li>
            </ul>
            <p style="font-size:0.84rem;color:{THEME['text_secondary']};margin-bottom:0;">
                <b>Technologies:</b> Python 3, Pandas, NumPy, Scikit-learn, Plotly, Matplotlib, Seaborn,
                Streamlit, Joblib, SQLite3, Pytest, ReportLab.<br/>
                <b>Dataset Attribution:</b> Moustafa, N., &amp; Slay, J. (2015). <i>UNSW-NB15: a comprehensive
                data set for network intrusion detection systems.</i> MilCIS, IEEE.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    feat_df = get_feature_dict_df()
    if not feat_df.empty:
        with st.expander(f"UNSW-NB15 Feature Dictionary ({len(feat_df)} entries from NUSW-NB15_features.csv)"):
            st.dataframe(feat_df.drop(columns=["canonical_name"], errors="ignore"), width="stretch", height=340)


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
PAGE_ROUTER = {
    "Dashboard": page_dashboard,
    "Traffic Analysis": page_traffic_analysis,
    "Threat Detection": page_threat_detection,
    "Model Performance": page_model_performance,
    "Detection History": page_detection_history,
    "About Project": page_about,
}
PAGE_ROUTER[page]()
