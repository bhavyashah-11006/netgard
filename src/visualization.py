"""Interactive Plotly and Matplotlib/Seaborn visualization helpers for NetGuard AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns

from src.config import THEME, TIMESTAMP_COLUMNS

_BASE_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(17,24,39,0.55)",
    font=dict(family="Inter, Segoe UI, sans-serif", color=THEME["text_primary"], size=12),
    margin=dict(l=40, r=24, t=48, b=40),
    xaxis=dict(gridcolor=THEME["border"], zerolinecolor=THEME["border"]),
    yaxis=dict(gridcolor=THEME["border"], zerolinecolor=THEME["border"]),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=THEME["text_secondary"])),
)

_ATTACK_PALETTE = [
    "#EF4444",
    "#F97316",
    "#F59E0B",
    "#A855F7",
    "#EC4899",
    "#06B6D4",
    "#3B82F6",
    "#6366F1",
    "#14B8A6",
    "#10B981",
]


def _apply_theme(fig: go.Figure, title: str, height: int = 340) -> go.Figure:
    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(text=title, font=dict(size=15, color=THEME["text_primary"]), x=0.02),
        height=height,
    )
    return fig


def plot_normal_vs_malicious(normal_count: int, malicious_count: int, title: str = "Normal vs. Malicious Traffic") -> go.Figure:
    """Donut chart showing binary traffic class balance."""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Normal", "Malicious / Flagged"],
                values=[int(normal_count), int(malicious_count)],
                hole=0.58,
                marker=dict(
                    colors=[THEME["normal_green"], THEME["attack_red"]],
                    line=dict(color=THEME["bg_primary"], width=2),
                ),
                textinfo="percent+label",
                textfont=dict(size=12, color=THEME["text_primary"]),
                hovertemplate="<b>%{label}</b><br>Records: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    total = int(normal_count) + int(malicious_count)
    fig.update_layout(
        annotations=[
            dict(
                text=f"<b>{total:,}</b><br>records",
                x=0.5,
                y=0.5,
                font=dict(size=14, color=THEME["text_primary"]),
                showarrow=False,
            )
        ]
    )
    return _apply_theme(fig, title, height=340)


def plot_attack_category_distribution(
    category_counts: dict[str, int] | pd.Series,
    title: str = "Attack Category Distribution",
) -> go.Figure:
    """Horizontal bar chart of traffic/attack categories sorted descending."""
    if isinstance(category_counts, dict):
        s = pd.Series(category_counts, dtype="int64")
    else:
        s = category_counts.copy()
    s = s.sort_values(ascending=True)

    colors = [
        THEME["normal_green"] if str(lbl).lower() == "normal" else _ATTACK_PALETTE[i % (len(_ATTACK_PALETTE) - 1)]
        for i, lbl in enumerate(s.index)
    ]

    fig = go.Figure(
        go.Bar(
            x=s.values,
            y=[str(x) for x in s.index],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{int(v):,}" for v in s.values],
            textposition="outside",
            textfont=dict(color=THEME["text_secondary"], size=11),
            hovertemplate="<b>%{y}</b><br>Records: %{x:,}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Record Count", yaxis_title="")
    return _apply_theme(fig, title, height=360)


def plot_protocol_distribution(df: pd.DataFrame, top_n: int = 12) -> go.Figure | None:
    """Bar chart of the top network protocols present in the traffic DataFrame."""
    if "proto" not in df.columns or df.empty:
        return None
    counts = df["proto"].astype(str).str.strip().str.lower().value_counts().head(top_n)
    fig = go.Figure(
        go.Bar(
            x=counts.index.str.upper().tolist(),
            y=counts.values.tolist(),
            marker=dict(color=THEME["accent_cyan"], opacity=0.9),
            text=[f"{int(v):,}" for v in counts.values],
            textposition="outside",
            textfont=dict(color=THEME["text_secondary"], size=11),
            hovertemplate="<b>Protocol: %{x}</b><br>Records: %{y:,}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Protocol", yaxis_title="Record Count")
    return _apply_theme(fig, f"Top {min(top_n, len(counts))} Network Protocols", height=340)


def plot_traffic_volume(df: pd.DataFrame) -> go.Figure | None:
    """Compare source vs. destination byte volumes across protocols or normal/attack."""
    if not {"sbytes", "dbytes"}.issubset(df.columns) or df.empty:
        return None

    tmp = df[["sbytes", "dbytes"]].copy()
    tmp["sbytes"] = pd.to_numeric(tmp["sbytes"], errors="coerce").fillna(0)
    tmp["dbytes"] = pd.to_numeric(tmp["dbytes"], errors="coerce").fillna(0)

    group_col = "label" if "label" in df.columns else ("predicted_class" if "predicted_class" in df.columns else None)
    if group_col:
        tmp["group"] = df[group_col].astype(str)
        if group_col == "label":
            tmp["group"] = tmp["group"].map({"0": "Normal", "1": "Malicious", "0.0": "Normal", "1.0": "Malicious"}).fillna(tmp["group"])
        agg = tmp.groupby("group", as_index=False)[["sbytes", "dbytes"]].mean().head(10)
        x_labels = agg["group"].tolist()
        y_src = agg["sbytes"].tolist()
        y_dst = agg["dbytes"].tolist()
        title = "Average Traffic Volume (Bytes) by Class"
    elif "proto" in df.columns:
        tmp["proto"] = df["proto"].astype(str).str.upper()
        agg = tmp.groupby("proto", as_index=False)[["sbytes", "dbytes"]].sum()
        agg["total"] = agg["sbytes"] + agg["dbytes"]
        agg = agg.sort_values("total", ascending=False).head(8)
        x_labels = agg["proto"].tolist()
        y_src = agg["sbytes"].tolist()
        y_dst = agg["dbytes"].tolist()
        title = "Total Traffic Volume (Bytes) by Protocol"
    else:
        x_labels = ["All Traffic"]
        y_src = [float(tmp["sbytes"].mean())]
        y_dst = [float(tmp["dbytes"].mean())]
        title = "Average Traffic Volume (Bytes)"

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Source Bytes (sbytes)",
            x=x_labels,
            y=y_src,
            marker_color=THEME["accent_blue"],
        )
    )
    fig.add_trace(
        go.Bar(
            name="Dest Bytes (dbytes)",
            x=x_labels,
            y=y_dst,
            marker_color=THEME["anomaly_purple"],
        )
    )
    fig.update_layout(barmode="group", yaxis_title="Bytes")
    return _apply_theme(fig, title, height=340)


def plot_traffic_trends(df: pd.DataFrame) -> go.Figure | None:
    """Plot record count trend over time when a timestamp column (e.g., stime) is available."""
    ts_col = next((c for c in TIMESTAMP_COLUMNS if c in df.columns), None)
    if ts_col is None or df.empty:
        return None

    series = df[ts_col]
    if pd.api.types.is_numeric_dtype(series):
        parsed = pd.to_datetime(series, unit="s", errors="coerce", utc=True)
    else:
        parsed = pd.to_datetime(series, errors="coerce", utc=True)

    parsed = parsed.dropna()
    if parsed.nunique() < 2:
        return None

    counts = parsed.dt.floor("h").value_counts().sort_index()
    if len(counts) < 2:
        counts = parsed.dt.floor("min").value_counts().sort_index()

    fig = go.Figure(
        go.Scatter(
            x=counts.index,
            y=counts.values,
            mode="lines+markers",
            line=dict(color=THEME["accent_cyan"], width=2.2),
            fill="tozeroy",
            fillcolor="rgba(6, 182, 212, 0.14)",
            hovertemplate="%{x}<br>Records: %{y:,}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title=f"Timestamp ({ts_col})", yaxis_title="Traffic Records")
    return _apply_theme(fig, "Network Traffic Trend Over Time", height=320)


def plot_model_comparison_bar(binary_models: dict[str, Any]) -> go.Figure | None:
    """Grouped bar chart comparing supervised models on Accuracy, Precision, Recall, F1."""
    if not binary_models:
        return None

    metric_keys = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1_score", "F1-Score"),
    ]
    colors = [THEME["accent_cyan"], THEME["accent_blue"], THEME["anomaly_purple"], THEME["normal_green"]]
    fig = go.Figure()

    for idx, (m_key, m_label) in enumerate(metric_keys):
        model_names = []
        vals = []
        for entry in binary_models.values():
            model_names.append(entry.get("model_name", "Model"))
            vals.append(float(entry.get(m_key, 0.0)) * 100.0)
        fig.add_trace(
            go.Bar(
                name=m_label,
                x=model_names,
                y=vals,
                marker_color=colors[idx],
                text=[f"{v:.2f}%" for v in vals],
                textposition="outside",
                textfont=dict(size=10, color=THEME["text_secondary"]),
            )
        )

    fig.update_layout(barmode="group", yaxis=dict(range=[0, 112], title="Score (%)"))
    return _apply_theme(fig, "Binary Supervised Model Comparison", height=360)


def plot_roc_curves(binary_models: dict[str, Any]) -> go.Figure | None:
    """Plot overlaid ROC curves for binary supervised classifiers."""
    fig = go.Figure()
    added = False
    palette = [THEME["accent_cyan"], THEME["warning_amber"], THEME["anomaly_purple"]]

    for idx, entry in enumerate(binary_models.values()):
        roc = entry.get("roc_curve")
        auc_val = entry.get("roc_auc")
        if roc and "fpr" in roc and "tpr" in roc:
            added = True
            label = f"{entry.get('model_name', 'Model')} (AUC = {auc_val:.4f})" if auc_val is not None else entry.get("model_name", "Model")
            fig.add_trace(
                go.Scatter(
                    x=roc["fpr"],
                    y=roc["tpr"],
                    mode="lines",
                    name=label,
                    line=dict(color=palette[idx % len(palette)], width=2.4),
                )
            )

    if not added:
        return None

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(color=THEME["text_secondary"], dash="dash", width=1.4),
        )
    )
    fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    return _apply_theme(fig, "ROC Curves (Binary Classification)", height=360)


def plot_confusion_matrix_plotly(
    cm: list[list[int]] | np.ndarray,
    labels: list[str],
    title: str = "Confusion Matrix",
) -> go.Figure:
    """Interactive dark-themed confusion matrix heatmap."""
    arr = np.asarray(cm)
    fig = go.Figure(
        data=go.Heatmap(
            z=arr,
            x=[f"Pred: {l}" for l in labels],
            y=[f"True: {l}" for l in labels],
            colorscale=[[0, "#111827"], [0.5, "#0E7490"], [1, "#06B6D4"]],
            text=arr.astype(str),
            texttemplate="%{text}",
            textfont=dict(size=12 if len(labels) <= 3 else 9, color="#FFFFFF"),
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z:,}<extra></extra>",
        )
    )
    fig.update_layout(yaxis=dict(autorange="reversed"))
    return _apply_theme(fig, title, height=360 if len(labels) <= 3 else 480)


def plot_feature_importance(top_features: list[dict[str, Any]], max_items: int = 15) -> go.Figure | None:
    """Horizontal bar chart of Random Forest feature importances."""
    if not top_features:
        return None
    items = list(reversed(top_features[:max_items]))
    fig = go.Figure(
        go.Bar(
            x=[float(i["importance"]) for i in items],
            y=[str(i["feature"]) for i in items],
            orientation="h",
            marker=dict(color=THEME["accent_blue"]),
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Gini Importance", yaxis_title="")
    return _apply_theme(fig, "Top Random Forest Feature Importances", height=400)


def plot_anomaly_score_histogram(scores: pd.Series | np.ndarray, flags: pd.Series | np.ndarray | None = None) -> go.Figure:
    """Histogram of Isolation Forest anomaly scores (higher = more unusual)."""
    s = np.asarray(scores, dtype=float)
    s = s[np.isfinite(s)]
    fig = go.Figure()
    if flags is not None:
        f = np.asarray(flags, dtype=int)
        mask_norm = (f == 0) & np.isfinite(scores)
        mask_anom = (f == 1) & np.isfinite(scores)
        if mask_norm.any():
            fig.add_trace(
                go.Histogram(
                    x=np.asarray(scores)[mask_norm],
                    name="Normal / Inlier",
                    marker_color=THEME["normal_green"],
                    opacity=0.65,
                    nbinsx=40,
                )
            )
        if mask_anom.any():
            fig.add_trace(
                go.Histogram(
                    x=np.asarray(scores)[mask_anom],
                    name="Flagged / Anomaly",
                    marker_color=THEME["anomaly_purple"],
                    opacity=0.75,
                    nbinsx=40,
                )
            )
        fig.update_layout(barmode="overlay")
    else:
        fig.add_trace(
            go.Histogram(
                x=s,
                name="Anomaly Score",
                marker_color=THEME["anomaly_purple"],
                opacity=0.8,
                nbinsx=40,
            )
        )
    fig.update_layout(xaxis_title="Anomaly Score (higher = more unusual)", yaxis_title="Count")
    return _apply_theme(fig, "Isolation Forest Anomaly Score Distribution", height=340)


def save_confusion_matrix_png(
    cm: list[list[int]] | np.ndarray,
    labels: list[str],
    title: str,
    output_path: Path,
) -> Path:
    """Save a crisp Matplotlib/Seaborn confusion matrix PNG for reporting."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm)
    figsize = (5.5, 4.5) if len(labels) <= 3 else (8.5, 7.0)
    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")
    sns.heatmap(
        arr,
        annot=True,
        fmt="d",
        cmap="mako",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        ax=ax,
        annot_kws={"size": 10 if len(labels) <= 3 else 7},
    )
    ax.set_title(title, color="#F8FAFC", fontsize=12, pad=12)
    ax.set_xlabel("Predicted Label", color="#CBD5E1")
    ax.set_ylabel("True Label", color="#CBD5E1")
    ax.tick_params(colors="#CBD5E1", labelsize=8)
    plt.tight_layout()
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path
