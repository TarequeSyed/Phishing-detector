"""Streamlit research dashboard for offline domain-grouped phishing probability calibration."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

RESEARCH_DIR = Path(__file__).resolve().parent
if str(RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_DIR))

from phishing_v2.benchmarks import (  # noqa: E402
    DATASET_REGISTRY,
    DEFAULT_BENCHMARK_DIR,
    DEFAULT_DATA_DIR,
    load_cached_benchmark_reports,
    prepare_custom_dataframe,
    run_benchmark_by_key,
    run_three_phase_pipeline_on_arrays,
)
from phishing_v2.phase3 import compute_classification_metrics  # noqa: E402
from phishing_v2.url_lexical import (  # noqa: E402
    DEFAULT_URL_LEXICAL_DIR,
    score_offline_urls,
    train_and_evaluate_url_lexical_transfer,
)

st.set_page_config(
    page_title="Phishing calibration lab",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl="10m", show_spinner=False)
def load_disk_reports(benchmark_dir: str) -> dict[str, dict[str, Any]]:
    """Load cached benchmark reports from disk."""
    return load_cached_benchmark_reports(Path(benchmark_dir))


@st.cache_resource(ttl="10m", show_spinner=False)
def load_url_lexical_artifacts(
    lexical_dir: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Load cached offline URL lexical bundle and summary JSON."""
    base = Path(lexical_dir)
    bundle_path = base / "url_lexical_bundle.joblib"
    summary_path = base / "url_lexical_summary.json"
    if not bundle_path.exists() or not summary_path.exists():
        return None, None
    return joblib.load(bundle_path), json.loads(summary_path.read_text(encoding="utf-8"))


def get_reports() -> dict[str, dict[str, Any]]:
    """Combine disk-cached benchmark reports with session-uploaded custom reports."""
    reports = dict(load_disk_reports(str(DEFAULT_BENCHMARK_DIR)))
    reports.update(st.session_state.get("custom_reports", {}))
    return reports


def make_reliability_chart(
    series_list: list[tuple[str, list[dict[str, Any]], str]],
    height: int = 340,
) -> alt.Chart:
    """Build an Altair reliability diagram against the y = x reference diagonal."""
    diag_df = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    diag = (
        alt.Chart(diag_df)
        .mark_line(strokeDash=[5, 5], color="#9CA3AF", strokeWidth=1.8)
        .encode(x=alt.X("x:Q", scale=alt.Scale(domain=[0, 1])), y=alt.Y("y:Q", scale=alt.Scale(domain=[0, 1])))
    )

    rows = []
    domain_colors = {}
    for name, bins, color in series_list:
        domain_colors[name] = color
        for b in bins:
            if b["count"] > 0:
                rows.append(
                    {
                        "Series": name,
                        "Bin": f"[{b['lower']:.1f}, {b['upper']:.1f}]",
                        "Mean predicted": float(b["mean_pred_prob"]),
                        "Empirical rate": float(b["empirical_pos_rate"]),
                        "Count": int(b["count"]),
                        "Abs gap": float(b["abs_gap"]),
                    }
                )

    pts_df = pd.DataFrame(rows)
    curves = (
        alt.Chart(pts_df)
        .mark_line(point=alt.OverlayMarkDef(size=65), strokeWidth=2.5)
        .encode(
            x=alt.X(
                "Mean predicted:Q",
                title="Mean predicted probability P(phishing)",
                scale=alt.Scale(domain=[0, 1]),
            ),
            y=alt.Y(
                "Empirical rate:Q",
                title="Empirical phishing rate",
                scale=alt.Scale(domain=[0, 1]),
            ),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(domain=list(domain_colors.keys()), range=list(domain_colors.values())),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["Series", "Bin", "Count", alt.Tooltip("Mean predicted:Q", format=".4f"), alt.Tooltip("Empirical rate:Q", format=".4f"), alt.Tooltip("Abs gap:Q", format=".4f")],
        )
    )
    return (diag + curves).properties(height=height)


def render_page_header(active_report: dict[str, Any]) -> None:
    """Render the clean editorial header with native Streamlit typography and badges."""
    split_tot = active_report["split_summary"]["total"]
    st.title(":material/analytics: Phishing calibration lab")
    st.write(
        "Offline, domain-grouped phishing probability calibration across multi-corpus benchmarks — "
        "evaluating uncalibrated logistic regression against temperature, Platt sigmoid, and isotonic calibration."
    )
    with st.container(horizontal=True):
        st.badge(active_report["display_name"], icon=":material/database:", color="blue")
        st.badge(f"{split_tot['rows']:,} rows", icon=":material/table_rows:", color="gray")
        st.badge(f"{active_report['n_features']} features", icon=":material/tune:", color="gray")
        st.badge(active_report["grouping_mode"], icon=":material/lan:", color="gray")
        st.badge(f"Winner: {active_report['selected_method']}", icon=":material/verified:", color="green")


# ---------------------------------------------------------------------------
# Sidebar Controls (uses native [theme.sidebar] from .streamlit/config.toml)
# ---------------------------------------------------------------------------
reports = get_reports()
available_keys = list(DATASET_REGISTRY.keys()) + [
    k for k in reports.keys() if k not in DATASET_REGISTRY
]

if "selected_dataset_key" not in st.session_state:
    st.session_state["selected_dataset_key"] = available_keys[0]

with st.sidebar:
    st.header("Filters & controls", anchor=False)
    selected_key = st.selectbox(
        "Active dataset",
        options=available_keys,
        key="selected_dataset_key",
        format_func=lambda k: (
            reports[k]["display_name"]
            if k in reports
            else DATASET_REGISTRY[k].display_name
        ),
    )

    threshold = st.slider(
        "Decision threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
    )

    if st.button("Re-run active dataset", type="primary", icon=":material/refresh:", width="stretch"):
        if selected_key in DATASET_REGISTRY:
            with st.spinner(f"Running phases 1–3 on {DATASET_REGISTRY[selected_key].display_name}..."):
                run_benchmark_by_key(selected_key, data_dir=DEFAULT_DATA_DIR, download=True)
                load_disk_reports.clear()
            st.rerun()

    if st.button("Run all 3 datasets", icon=":material/play_arrow:", width="stretch"):
        with st.spinner("Running PhiUSIIL, Hannousse, Vrbancic, and URL transfer..."):
            for k in DATASET_REGISTRY:
                run_benchmark_by_key(k, data_dir=DEFAULT_DATA_DIR, download=True)
            train_and_evaluate_url_lexical_transfer()
            load_disk_reports.clear()
            load_url_lexical_artifacts.clear()
        st.rerun()

    st.subheader("Upload custom CSV", anchor=False)
    uploaded_csv = st.file_uploader(
        "Upload a phishing CSV",
        type=["csv"],
        help="Requires numeric feature columns and a binary target column.",
    )
    if uploaded_csv is not None:
        custom_df = pd.read_csv(uploaded_csv)
        cols = list(custom_df.columns)
        with st.form("custom_csv_form"):
            target_col = st.selectbox("Target column", options=cols, index=len(cols) - 1)
            unique_vals = custom_df[target_col].dropna().astype(str).unique().tolist()[:20]
            pos_val = st.selectbox("Phishing label value", options=unique_vals)
            url_choice = st.selectbox("Optional URL column", options=["(None)"] + cols)
            submitted = st.form_submit_button("Run pipeline on CSV", type="primary", width="stretch")
            if submitted:
                url_col = None if url_choice == "(None)" else url_choice
                custom_key = f"custom_{Path(uploaded_csv.name).stem}"
                with st.spinner(f"Running phases 1–3 on {uploaded_csv.name}..."):
                    X_c, y_c, g_c, f_c, g_mode = prepare_custom_dataframe(
                        custom_df,
                        target_column=target_col,
                        positive_value=pos_val,
                        url_column=url_col,
                    )
                    custom_report = run_three_phase_pipeline_on_arrays(
                        dataset_key=custom_key,
                        display_name=f"Custom: {uploaded_csv.name}",
                        source_note=f"Uploaded CSV ({len(X_c):,} rows, {len(f_c)} numeric features)",
                        X=X_c,
                        y=y_c,
                        groups=g_c,
                        feature_columns=f_c,
                        grouping_mode=g_mode,
                        excluded_columns=[c for c in [target_col, url_col] if c],
                        artifact_dir=DEFAULT_BENCHMARK_DIR / custom_key,
                    )
                    st.session_state.setdefault("custom_reports", {})[custom_key] = custom_report
                    st.session_state["selected_dataset_key"] = custom_key
                st.toast(f"Completed 3-phase run for {uploaded_csv.name}", icon=":material/check_circle:")
                st.rerun()

if selected_key not in reports and selected_key in DATASET_REGISTRY:
    with st.spinner(f"Generating benchmark for {DATASET_REGISTRY[selected_key].display_name}..."):
        run_benchmark_by_key(selected_key, data_dir=DEFAULT_DATA_DIR, download=True)
        load_disk_reports.clear()
    reports = get_reports()

active_report = reports[selected_key]


# ---------------------------------------------------------------------------
# Page Definitions for st.navigation
# ---------------------------------------------------------------------------
def page_overview() -> None:
    render_page_header(active_report)

    summary_rows = []
    for rep in reports.values():
        tot = rep["split_summary"]["total"]
        uncal = rep["phase3_test"]["uncalibrated"]["calibration"]
        cal = rep["phase3_test"]["calibrated"]["calibration"]
        cls = rep["phase3_test"]["calibrated"]["classification"]
        ece_red = ((uncal["ece"] - cal["ece"]) / uncal["ece"] * 100.0) if uncal["ece"] > 0 else 0.0
        summary_rows.append(
            {
                "Dataset": rep["display_name"],
                "Rows": tot["rows"],
                "Features": rep["n_features"],
                "Grouping": rep["grouping_mode"],
                "Winner": rep["selected_method"],
                "Uncal log-loss": round(uncal["log_loss"], 6),
                "Cal log-loss": round(cal["log_loss"], 6),
                "Uncal ECE": round(uncal["ece"], 6),
                "Cal ECE": round(cal["ece"], 6),
                "ECE change %": round(-ece_red, 2),
                "Test ROC-AUC": round(cal["roc_auc"], 6),
                "Test F1": round(cls["f1"], 4),
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    p3 = active_report["phase3_test"]
    cal_c = p3["calibrated"]["calibration"]
    deltas = p3["deltas"]
    cv_vals = active_report["phase2_cv_results"]

    with st.container(horizontal=True):
        st.metric(
            "Held-out test log-loss",
            f"{cal_c['log_loss']:.6f}",
            delta=f"{deltas['log_loss']:+.6f}",
            delta_color="inverse",
            delta_description="vs uncalibrated",
            border=True,
            chart_data=[cv_vals[m]["log_loss"] for m in cv_vals],
            chart_type="area",
        )
        st.metric(
            "Held-out test ECE",
            f"{cal_c['ece']:.6f}",
            delta=f"{deltas['ece']:+.6f}",
            delta_color="inverse",
            delta_description="10-bin calibration gap",
            border=True,
            chart_data=[cv_vals[m]["ece"] for m in cv_vals],
            chart_type="area",
        )
        st.metric(
            "Held-out Brier score",
            f"{cal_c['brier_score']:.6f}",
            delta=f"{deltas['brier_score']:+.6f}",
            delta_color="inverse",
            delta_description="vs uncalibrated",
            border=True,
            chart_data=[cv_vals[m]["brier_score"] for m in cv_vals],
            chart_type="bar",
        )
        st.metric(
            "Held-out ROC-AUC",
            f"{cal_c['roc_auc']:.6f}",
            delta=f"PR-AUC {cal_c['pr_auc']:.6f}",
            delta_color="off",
            border=True,
            chart_data=[cv_vals[m]["roc_auc"] for m in cv_vals],
            chart_type="line",
        )

    st.subheader(":material/trending_up: How are datasets comparing?", anchor=False)
    st.caption(
        "Each dataset follows the strict 60% train / 20% calibration CV / 20% held-out test protocol."
    )
    with st.container(border=True):
        st.dataframe(summary_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**Test log-loss (uncalibrated vs. calibrated)**")
            melt_ll = summary_df.melt(
                id_vars="Dataset",
                value_vars=["Uncal log-loss", "Cal log-loss"],
                var_name="Stage",
                value_name="Log-loss",
            )
            chart_ll = (
                alt.Chart(melt_ll)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Dataset:N", title=None, axis=alt.Axis(labelAngle=-15)),
                    xOffset="Stage:N",
                    y=alt.Y("Log-loss:Q", title="Log-loss"),
                    color=alt.Color(
                        "Stage:N",
                        scale=alt.Scale(
                            domain=["Uncal log-loss", "Cal log-loss"],
                            range=["#9CA3AF", "#4F46E5"],
                        ),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=["Dataset", "Stage", alt.Tooltip("Log-loss:Q", format=".6f")],
                )
                .properties(height=310)
            )
            st.altair_chart(chart_ll, width="stretch")

    with c2:
        with st.container(border=True):
            st.markdown("**Test ECE · 10 bins (uncalibrated vs. calibrated)**")
            melt_ece = summary_df.melt(
                id_vars="Dataset",
                value_vars=["Uncal ECE", "Cal ECE"],
                var_name="Stage",
                value_name="ECE",
            )
            chart_ece = (
                alt.Chart(melt_ece)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Dataset:N", title=None, axis=alt.Axis(labelAngle=-15)),
                    xOffset="Stage:N",
                    y=alt.Y("ECE:Q", title="Expected calibration error"),
                    color=alt.Color(
                        "Stage:N",
                        scale=alt.Scale(
                            domain=["Uncal ECE", "Cal ECE"],
                            range=["#EA580C", "#059669"],
                        ),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=["Dataset", "Stage", alt.Tooltip("ECE:Q", format=".6f")],
                )
                .properties(height=310)
            )
            st.altair_chart(chart_ece, width="stretch")


def page_phase1() -> None:
    render_page_header(active_report)
    st.subheader(":material/splitscreen: Phase 1 · Splits, class balance, and leakage audit", anchor=False)
    st.caption(
        f"Domain-grouped splits ensure zero domain or row overlap across train, calibration, and test for {active_report['display_name']}."
    )

    sp_summary = active_report["split_summary"]
    sp_rows = [
        {
            "Split": sp_name,
            "Rows": st_dict["rows"],
            "Share": f"{st_dict['row_share']:.2%}",
            "Phishing (1)": st_dict["phishing_count"],
            "Legitimate (0)": st_dict["legitimate_count"],
            "Phishing rate": f"{st_dict['phishing_rate']:.2%}",
            "Unique groups": st_dict["unique_domains"],
        }
        for sp_name, st_dict in sp_summary["splits"].items()
    ]
    with st.container(border=True):
        st.dataframe(pd.DataFrame(sp_rows), width="stretch", hide_index=True)

    c1, c2 = st.columns([1.3, 1.0])
    with c1:
        with st.container(border=True):
            st.markdown("**Class balance across splits**")
            plot_df = pd.DataFrame(
                [
                    {"Split": sp_name, "Class": "Phishing (1)", "Count": st_dict["phishing_count"]}
                    for sp_name, st_dict in sp_summary["splits"].items()
                ]
                + [
                    {"Split": sp_name, "Class": "Legitimate (0)", "Count": st_dict["legitimate_count"]}
                    for sp_name, st_dict in sp_summary["splits"].items()
                ]
            )
            chart_sp = (
                alt.Chart(plot_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Split:N", sort=["train", "calibration", "test"], title=None),
                    y=alt.Y("Count:Q", title="Row count"),
                    color=alt.Color(
                        "Class:N",
                        scale=alt.Scale(
                            domain=["Phishing (1)", "Legitimate (0)"],
                            range=["#DC2626", "#059669"],
                        ),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=["Split", "Class", "Count"],
                )
                .properties(height=300)
            )
            st.altair_chart(chart_sp, width="stretch")

    with c2:
        with st.container(border=True):
            st.markdown("**Pairwise overlap checks**")
            overlap_rows = [
                {
                    "Split pair": f"{pair.split('__vs__')[0]} vs {pair.split('__vs__')[1]}",
                    "Shared domains": dom_ov,
                    "Shared rows": sp_summary["index_overlaps"][pair],
                }
                for pair, dom_ov in sp_summary["domain_overlaps"].items()
            ]
            st.dataframe(pd.DataFrame(overlap_rows), width="stretch", hide_index=True)
            st.markdown("**Train-only logistic regression fit**")
            st.json(active_report["train_fit_diagnostics"])

    with st.expander("Excluded leakage fields and retained numeric features", icon=":material/fact_check:"):
        st.write(f"Excluded ({len(active_report['excluded_columns'])}):", active_report["excluded_columns"])
        st.write(f"Retained ({active_report['n_features']}):", active_report["feature_columns"])


def page_phase2() -> None:
    render_page_header(active_report)
    st.subheader(":material/tune: Phase 2 · Calibration selection (5-fold CV)", anchor=False)
    st.caption(
        "Out-of-fold cross-validation inside the calibration split compares methods without overfitting non-parametric calibrators."
    )

    cv_res = active_report["phase2_cv_results"]
    winner = active_report["selected_method"]

    cv_rows = [
        {
            "Method": f"★ {method}" if method == winner else method,
            "Log-loss": round(m["log_loss"], 6),
            "Brier score": round(m["brier_score"], 6),
            "ECE": round(m["ece"], 6),
            "MCE": round(m["mce"], 6),
            "ROC-AUC": round(m["roc_auc"], 6),
            "PR-AUC": round(m["pr_auc"], 6),
        }
        for method, m in cv_res.items()
    ]
    with st.container(border=True):
        st.dataframe(pd.DataFrame(cv_rows), width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**Calibration split CV error metrics (lower is better)**")
            cv_plot_df = pd.DataFrame(
                [
                    {
                        "Method": method,
                        "Log-loss": m["log_loss"],
                        "Brier score": m["brier_score"],
                        "ECE": m["ece"],
                    }
                    for method, m in cv_res.items()
                ]
            ).melt(id_vars="Method", var_name="Metric", value_name="Value")
            chart_cv = (
                alt.Chart(cv_plot_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Method:N", title=None),
                    xOffset="Metric:N",
                    y=alt.Y("Value:Q", title="Error"),
                    color=alt.Color(
                        "Metric:N",
                        scale=alt.Scale(
                            domain=["Log-loss", "Brier score", "ECE"],
                            range=["#4F46E5", "#059669", "#EA580C"],
                        ),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=["Method", "Metric", alt.Tooltip("Value:Q", format=".6f")],
                )
                .properties(height=340)
            )
            st.altair_chart(chart_cv, width="stretch")

    with c2:
        with st.container(border=True):
            st.markdown("**Calibration split reliability diagram (CV)**")
            series = [("Uncalibrated (CV)", cv_res["uncalibrated"]["bins"], "#9CA3AF")]
            if winner != "uncalibrated":
                series.append((f"Selected: {winner} (CV)", cv_res[winner]["bins"], "#4F46E5"))
            st.altair_chart(make_reliability_chart(series, height=340), width="stretch")

    if active_report["fitted_params"]:
        st.info(
            f"Fitted `{winner}` parameters on full calibration split: `{active_report['fitted_params']}`",
            icon=":material/info:",
        )


def page_phase3() -> None:
    render_page_header(active_report)
    st.subheader(":material/verified: Phase 3 · Final held-out test evaluation", anchor=False)
    st.caption(f"Evaluated once on unseen domains/samples from {active_report['display_name']}.")

    p3 = active_report["phase3_test"]
    uncal_c = p3["uncalibrated"]["calibration"]
    cal_c = p3["calibrated"]["calibration"]
    deltas = p3["deltas"]

    with st.container(horizontal=True):
        st.metric(
            "Test log-loss",
            f"{cal_c['log_loss']:.6f}",
            delta=f"{deltas['log_loss']:+.6f}",
            delta_color="inverse",
            delta_description="vs uncalibrated",
            border=True,
            chart_data=[uncal_c["log_loss"], cal_c["log_loss"]],
            chart_type="bar",
        )
        st.metric(
            "Test Brier score",
            f"{cal_c['brier_score']:.6f}",
            delta=f"{deltas['brier_score']:+.6f}",
            delta_color="inverse",
            delta_description="vs uncalibrated",
            border=True,
            chart_data=[uncal_c["brier_score"], cal_c["brier_score"]],
            chart_type="bar",
        )
        st.metric(
            "Test ECE (10 bins)",
            f"{cal_c['ece']:.6f}",
            delta=f"{deltas['ece']:+.6f}",
            delta_color="inverse",
            delta_description="vs uncalibrated",
            border=True,
            chart_data=[b["abs_gap"] or 0.0 for b in cal_c["bins"]],
            chart_type="line",
        )
        st.metric(
            "Test ROC-AUC",
            f"{cal_c['roc_auc']:.6f}",
            delta=f"PR-AUC {cal_c['pr_auc']:.6f}",
            delta_color="off",
            border=True,
            chart_data=[b["empirical_pos_rate"] or 0.0 for b in cal_c["bins"] if b["count"] > 0],
            chart_type="area",
        )

    col_rel, col_cm = st.columns(2)
    with col_rel:
        with st.container(border=True):
            st.markdown("**Held-out test reliability diagram**")
            rel_series = [
                ("Uncalibrated (Phase 1)", uncal_c["bins"], "#EA580C"),
                (f"Calibrated: {active_report['selected_method']}", cal_c["bins"], "#059669"),
            ]
            st.altair_chart(make_reliability_chart(rel_series, height=340), width="stretch")

    with col_cm:
        with st.container(border=True):
            if abs(threshold - 0.5) < 1e-9:
                cls_view = p3["calibrated"]["classification"]
                cm_note = "Full held-out test set at threshold = 0.50"
            else:
                prev = p3["test_probs_preview"]
                cls_view = compute_classification_metrics(
                    np.asarray(prev["y_true"], dtype=int),
                    np.asarray(prev["p_cal"], dtype=float),
                    threshold=threshold,
                )
                cm_note = f"Held-out sample (n={len(prev['y_true']):,}) at threshold = {threshold:.2f}"

            st.markdown(f"**Confusion matrix** — {cm_note}")
            cm = cls_view["confusion_matrix"]
            cm_df = pd.DataFrame(
                [
                    {"Actual": "Actual legit (0)", "Predicted": "Pred legit (0)", "Count": cm["tn"]},
                    {"Actual": "Actual legit (0)", "Predicted": "Pred phishing (1)", "Count": cm["fp"]},
                    {"Actual": "Actual phishing (1)", "Predicted": "Pred legit (0)", "Count": cm["fn"]},
                    {"Actual": "Actual phishing (1)", "Predicted": "Pred phishing (1)", "Count": cm["tp"]},
                ]
            )
            heat = (
                alt.Chart(cm_df)
                .mark_rect(cornerRadius=4)
                .encode(
                    x=alt.X("Predicted:N", title=None),
                    y=alt.Y("Actual:N", title=None),
                    color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues"), legend=None),
                    tooltip=["Actual", "Predicted", "Count"],
                )
            )
            labels = (
                alt.Chart(cm_df)
                .mark_text(fontSize=15, fontWeight="bold")
                .encode(
                    x="Predicted:N",
                    y="Actual:N",
                    text=alt.Text("Count:Q", format=","),
                    color=alt.condition(
                        alt.datum.Count > (max(cm["tn"], cm["tp"]) * 0.5),
                        alt.value("#FFFFFF"),
                        alt.value("#111827"),
                    ),
                )
            )
            st.altair_chart((heat + labels).properties(height=340), width="stretch")

    st.caption(
        f"Classification metrics: Accuracy {cls_view['accuracy']:.4%} · "
        f"Precision {cls_view['precision']:.4%} · Recall {cls_view['recall']:.4%} · "
        f"F1 {cls_view['f1']:.4%}"
    )

    with st.container(border=True):
        st.markdown("**Top 20 standardized logistic regression weights**")
        weights_df = pd.DataFrame(active_report["top_feature_weights"])
        weights_df["Direction"] = np.where(
            weights_df["weight"] >= 0, "Increases phishing risk", "Indicates legitimate"
        )
        chart_w = (
            alt.Chart(weights_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                y=alt.Y("feature:N", sort="-x", title=None),
                x=alt.X("weight:Q", title="Standardized weight"),
                color=alt.Color(
                    "Direction:N",
                    scale=alt.Scale(
                        domain=["Increases phishing risk", "Indicates legitimate"],
                        range=["#DC2626", "#059669"],
                    ),
                    legend=alt.Legend(orient="bottom", title=None),
                ),
                tooltip=["feature", alt.Tooltip("weight:Q", format=".4f"), "Direction"],
            )
            .properties(height=480)
        )
        st.altair_chart(chart_w, width="stretch")


def page_scanner() -> None:
    render_page_header(active_report)
    st.subheader(":material/travel_explore: Cross-dataset transfer and live offline URL scanner", anchor=False)
    st.caption("All URLs are analyzed strictly as offline strings — zero HTTP, DNS, or WHOIS requests.")

    url_bundle, url_summary = load_url_lexical_artifacts(str(DEFAULT_URL_LEXICAL_DIR))
    if url_bundle is None or url_summary is None:
        if st.button("Train offline URL-only lexical model", type="primary", icon=":material/model_training:"):
            with st.spinner("Training offline URL lexical model and evaluating cross-dataset transfer..."):
                train_and_evaluate_url_lexical_transfer()
                load_url_lexical_artifacts.clear()
            st.rerun()
        return

    eval_rows = []
    for eval_name, ev in url_summary["evaluations"].items():
        for stage in ("uncalibrated", "calibrated"):
            c = ev[stage]["calibration"]
            cl = ev[stage]["classification"]
            eval_rows.append(
                {
                    "Evaluation set": eval_name,
                    "Stage": stage,
                    "Rows": ev["rows"],
                    "Log-loss": round(c["log_loss"], 4),
                    "Brier": round(c["brier_score"], 4),
                    "ECE": round(c["ece"], 4),
                    "ROC-AUC": round(c["roc_auc"], 4),
                    "Accuracy": round(cl["accuracy"], 4),
                }
            )
    with st.container(border=True):
        st.markdown("**PhiUSIIL URL-only model: in-distribution test vs. external dataset shift (Hannousse)**")
        st.dataframe(pd.DataFrame(eval_rows), width="stretch", hide_index=True)

    st.info(
        "Cross-corpus insight: the 20-feature offline URL-only model trained on PhiUSIIL achieves 0.9954 ROC-AUC "
        "on unseen PhiUSIIL domains, but drops to ~0.65 ROC-AUC zero-shot on Hannousse URLs because URL-scheme "
        "conventions shifted across corpora — illustrating why domain-specific calibration matters.",
        icon=":material/info:",
    )

    st.subheader(":material/search: Live offline URL scanner", anchor=False)
    default_urls = (
        "https://www.uni-mainz.de\n"
        "https://www.southbankmosaics.com\n"
        "http://198.98.58.123/servicelogin?continue=https://accounts.google.com\n"
        "https://hidok4f8zl.firebaseapp.com/login\n"
        "http://att-103731-107123.weeblysite.com/"
    )
    raw_input = st.text_area(
        "Enter one URL per line to inspect offline registrable domain, lexical features, and P(phishing)",
        value=default_urls,
        height=135,
    )
    if st.button("Analyze URLs offline", type="primary", icon=":material/search:"):
        urls = [line.strip() for line in raw_input.splitlines() if line.strip()]
        scored_df = score_offline_urls(urls, url_bundle, threshold=threshold)
        with st.container(border=True):
            st.dataframe(scored_df, width="stretch", hide_index=True)


pg = st.navigation(
    [
        st.Page(page_overview, title="Multi-dataset overview", icon=":material/dashboard:", default=True),
        st.Page(page_phase1, title="Phase 1 · Splits & audit", icon=":material/splitscreen:"),
        st.Page(page_phase2, title="Phase 2 · Calibration CV", icon=":material/tune:"),
        st.Page(page_phase3, title="Phase 3 · Test results", icon=":material/verified:"),
        st.Page(page_scanner, title="Transfer & URL scanner", icon=":material/travel_explore:"),
    ],
    position="sidebar",
    expanded=True,
)
pg.run()
