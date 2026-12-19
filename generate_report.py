"""Generate the NetGuard AI academic project report PDF from actual workspace artifacts.

All sections backed by missing datasets or unexecuted runs are transparently marked
as PENDING rather than populated with fabricated metrics or screenshots.

Usage:
    python generate_report.py
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import METRICS_JSON_PATH, REPORT_PDF_PATH, REPORTS_DIR
from src.data_loader import discover_dataset_files, load_feature_descriptions


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "NGTitle",
            parent=base["Title"],
            fontSize=28,
            leading=34,
            textColor=colors.HexColor("#0F172A"),
            spaceAfter=10,
            fontName="Helvetica-Bold",
        ),
        "subtitle": ParagraphStyle(
            "NGSubtitle",
            parent=base["Heading2"],
            fontSize=14,
            leading=19,
            textColor=colors.HexColor("#0284C7"),
            spaceAfter=16,
            fontName="Helvetica",
        ),
        "h1": ParagraphStyle(
            "NGH1",
            parent=base["Heading1"],
            fontSize=15,
            leading=20,
            textColor=colors.HexColor("#0F172A"),
            spaceBefore=14,
            spaceAfter=6,
            fontName="Helvetica-Bold",
        ),
        "body": ParagraphStyle(
            "NGBody",
            parent=base["Normal"],
            fontSize=10,
            leading=14.5,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=6,
        ),
        "pending": ParagraphStyle(
            "NGPending",
            parent=base["Normal"],
            fontSize=9.5,
            leading=13.5,
            textColor=colors.HexColor("#92400E"),
            backColor=colors.HexColor("#FEF3C7"),
            borderPadding=8,
            borderColor=colors.HexColor("#F59E0B"),
            borderWidth=0.75,
            spaceAfter=8,
        ),
        "small": ParagraphStyle(
            "NGSmall",
            parent=base["Normal"],
            fontSize=8.5,
            leading=11.5,
            textColor=colors.HexColor("#475569"),
        ),
    }


def _styled_table(rows: list[list[str]], col_widths: list[float] | None = None) -> Table:
    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def _add_footer(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(0.7 * inch, 0.45 * inch, "NetGuard AI — Machine Learning-Based Network Anomaly Detection System")
    canvas.drawRightString(A4[0] - 0.7 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdf_report(output_path: Path = REPORT_PDF_PATH) -> Path:
    """Create the academic project report PDF reflecting actual project state."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    styles = _build_styles()
    discovered = discover_dataset_files()

    metrics: dict[str, Any] | None = None
    if METRICS_JSON_PATH.is_file():
        try:
            metrics = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
        except Exception:
            metrics = None

    feat_df = load_feature_descriptions(discovered["features"]) if discovered["features"] else None

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.75 * inch,
        title="NetGuard AI — Project Report",
    )

    story: list[Any] = []

    # 1. Title Page
    story.append(Spacer(1, 1.5 * inch))
    story.append(Paragraph("NETGUARD AI", styles["title"]))
    story.append(
        Paragraph(
            "Machine Learning-Based Network Anomaly Detection and Classification System",
            styles["subtitle"],
        )
    )
    story.append(Spacer(1, 0.4 * inch))
    status_text = (
        "Complete with Trained Model Metrics"
        if metrics is not None
        else "Draft / Implementation Complete — Dataset & Training Metrics PENDING"
    )
    meta_rows = [
        ["Field", "Details"],
        ["Project Title", "NetGuard AI — Network Anomaly Detection System"],
        ["Dataset", "UNSW-NB15 (Official Training & Testing Splits)"],
        ["ML Algorithms", "Random Forest, Decision Tree, Isolation Forest"],
        ["Technology Stack", "Python 3, Pandas, NumPy, Scikit-learn, Streamlit, Plotly, SQLite"],
        ["Report Status", status_text],
        ["Generated On", datetime.now().strftime("%Y-%m-%d %H:%M")],
    ]
    story.append(_styled_table(meta_rows, col_widths=[1.8 * inch, 4.9 * inch]))
    story.append(Spacer(1, 1.2 * inch))
    story.append(
        Paragraph(
            "<b>Note on Academic Integrity:</b> This report contains only genuine metrics, "
            "artifacts, and dataset inspections produced by the NetGuard AI codebase. "
            "Any section awaiting the UNSW-NB15 traffic CSV files or user-captured dashboard "
            "screenshots is explicitly labeled <b>PENDING</b>.",
            styles["small"],
        )
    )
    story.append(PageBreak())

    # 2. Abstract
    story.append(Paragraph("1. Abstract", styles["h1"]))
    story.append(
        Paragraph(
            "NetGuard AI is a modular, locally runnable Machine Learning application designed "
            "to analyze recorded network traffic flows (CSV datasets) and classify connections "
            "as Normal or Malicious/Attack, alongside multiclass attack categorization and "
            "unsupervised anomaly detection. Built with Scikit-learn and an interactive six-page "
            "Streamlit dashboard, the system provides leakage-free preprocessing, reproducible "
            "model training using the official UNSW-NB15 train/test split, SQLite-backed detection "
            "history, CSV export, and comprehensive evaluation diagnostics. It explicitly operates "
            "on recorded CSV traffic logs rather than claiming live packet capture or future "
            "attack forecasting.",
            styles["body"],
        )
    )

    # 3. Introduction
    story.append(Paragraph("2. Introduction", styles["h1"]))
    story.append(
        Paragraph(
            "Modern enterprise networks generate high volumes of flow records containing both "
            "routine communications and malicious activity such as Denial-of-Service (DoS), "
            "Exploits, Fuzzers, and Reconnaissance. Signature-based intrusion detection systems "
            "struggle with unseen traffic patterns. Machine Learning offers complementary "
            "approaches: supervised classifiers learn discriminative boundaries from labeled "
            "historical traffic, while unsupervised anomaly detectors flag statistically unusual "
            "flows without requiring attack labels.",
            styles["body"],
        )
    )

    # 4. Problem Statement
    story.append(Paragraph("3. Problem Statement", styles["h1"]))
    story.append(
        Paragraph(
            "Security analysts and students studying network intrusion detection need an "
            "accessible, transparent, and reproducible tool that avoids common ML pitfalls such "
            "as data leakage, random mixing of predefined benchmark splits, misleading accuracy "
            "metrics on imbalanced classes, and unvalidated CSV uploads. NetGuard AI addresses "
            "these challenges through strict preprocessing isolation, honest multi-metric "
            "evaluation, and clear separation between ML predictions and confirmed incidents.",
            styles["body"],
        )
    )

    # 5. Objectives
    story.append(Paragraph("4. Project Objectives", styles["h1"]))
    for bullet in [
        "Build a reusable, leakage-free ColumnTransformer preprocessing pipeline for UNSW-NB15 traffic features.",
        "Implement Random Forest and Decision Tree classifiers for binary and multiclass intrusion classification.",
        "Implement Isolation Forest trained strictly without labels for unsupervised anomaly scoring.",
        "Evaluate models honestly on the official predefined UNSW-NB15 testing split using Precision, Recall, F1-score, FPR, ROC-AUC, and confusion matrices.",
        "Deliver a modern dark-themed 6-page Streamlit interface for traffic upload, prediction export, threat review, model comparison, and SQLite history tracking.",
        "Verify pipeline robustness through automated pytest unit and integration tests.",
    ]:
        story.append(Paragraph(f"&bull; {bullet}", styles["body"]))

    # 6. Dataset Description
    story.append(Paragraph("5. Dataset Description (UNSW-NB15)", styles["h1"]))
    story.append(
        Paragraph(
            "The UNSW-NB15 dataset was created by the IXIA PerfectStorm tool in the Cyber Range Lab "
            "of the Australian Centre for Cyber Security (ACCS), combining real modern normal "
            "activities with nine synthetic attack categories: Fuzzers, Analysis, Backdoors, DoS, "
            "Exploits, Generic, Reconnaissance, Shellcode, and Worms.",
            styles["body"],
        )
    )
    ds_status_rows = [
        ["File", "Role", "Status"],
        [
            "NUSW-NB15_features.csv",
            "Feature dictionary / metadata (NOT training data)",
            f"Present ({len(feat_df)} feature entries)" if feat_df is not None else "Missing",
        ],
        [
            "UNSW_NB15_training-set.csv",
            "Official training traffic records",
            f"Present ({discovered['train'].name})" if discovered["train"] else "PENDING (Missing)",
        ],
        [
            "UNSW_NB15_testing-set.csv",
            "Official testing traffic records",
            f"Present ({discovered['test'].name})" if discovered["test"] else "PENDING (Missing)",
        ],
    ]
    story.append(_styled_table(ds_status_rows, col_widths=[2.1 * inch, 2.7 * inch, 1.9 * inch]))
    story.append(Spacer(1, 0.1 * inch))
    if metrics is None:
        story.append(
            Paragraph(
                "<b>PENDING:</b> Detailed row counts, duplicate counts, missing-value summaries, "
                "and class distributions from UNSW_NB15_training-set.csv and "
                "UNSW_NB15_testing-set.csv will populate automatically once the dataset files are "
                "placed in dataset/ and `python train_model.py` is executed.",
                styles["pending"],
            )
        )
    else:
        tr = metrics["dataset"]["train_profile"]
        te = metrics["dataset"]["test_profile"]
        prof_rows = [
            ["Metric", "Training Set", "Testing Set"],
            ["Rows", f"{tr['rows']:,}", f"{te['rows']:,}"],
            ["Columns", str(tr["columns"]), str(te["columns"])],
            ["Duplicate Rows", f"{tr['duplicate_rows']:,}", f"{te['duplicate_rows']:,}"],
            ["Missing Values", f"{tr['total_missing_values']:,}", f"{te['total_missing_values']:,}"],
            ["Infinite Values", f"{tr['infinite_values']:,}", f"{te['infinite_values']:,}"],
        ]
        story.append(_styled_table(prof_rows, col_widths=[2.3 * inch, 2.2 * inch, 2.2 * inch]))

    # 7. Software & Hardware Requirements
    story.append(Paragraph("6. Software and Hardware Requirements", styles["h1"]))
    req_rows = [
        ["Category", "Specification"],
        ["Operating System", "Windows 10 / 11 (64-bit)"],
        ["Python Runtime", "Python 3.10+ (tested on Python 3.13)"],
        ["RAM", "Minimum 8 GB (16 GB recommended for full UNSW-NB15 training)"],
        ["Storage", "At least 1 GB free space for dataset, models, and reports"],
        ["Browser", "Modern browser (Chrome, Edge, Firefox) for Streamlit UI"],
    ]
    story.append(_styled_table(req_rows, col_widths=[2.0 * inch, 4.7 * inch]))

    # 8. Technologies Used
    story.append(Paragraph("7. Technologies Used", styles["h1"]))
    tech_rows = [
        ["Layer", "Libraries / Tools"],
        ["Data Processing", "Pandas, NumPy"],
        ["Machine Learning", "Scikit-learn (RandomForestClassifier, DecisionTreeClassifier, IsolationForest)"],
        ["Preprocessing", "ColumnTransformer, Pipeline, SimpleImputer, StandardScaler, OneHotEncoder"],
        ["Frontend Dashboard", "Streamlit (custom dark cybersecurity theme)"],
        ["Visualization", "Plotly, Matplotlib, Seaborn"],
        ["Model Persistence & Storage", "Joblib, SQLite3"],
        ["Testing & Reporting", "Pytest, ReportLab"],
    ]
    story.append(_styled_table(tech_rows, col_widths=[2.2 * inch, 4.5 * inch]))

    # 9. System Architecture
    story.append(Paragraph("8. System Architecture", styles["h1"]))
    story.append(
        Paragraph(
            "NetGuard AI separates offline training from interactive inference: "
            "<b>src/data_loader.py</b> discovers and validates UNSW-NB15 CSV files (explicitly "
            "rejecting the feature-dictionary CSV as training data). "
            "<b>src/preprocessing.py</b> builds a reusable ColumnTransformer fitted only on the "
            "training split. <b>train_model.py</b> orchestrates model fitting, evaluation, "
            "confusion matrix export, and Joblib persistence. "
            "<b>src/prediction.py</b> validates uploaded CSV schemas and performs inference, "
            "logging run summaries into <b>src/database.py</b> (SQLite). "
            "<b>app.py</b> renders the 6-page Streamlit dashboard.",
            styles["body"],
        )
    )

    # 10. Data Preprocessing
    story.append(Paragraph("9. Data Preprocessing & Leakage Prevention", styles["h1"]))
    for item in [
        "Column names are normalized to canonical lowercase UNSW-NB15 names (handling raw aliases such as smeansz -> smean and res_bdy_len -> response_body_len).",
        "Target columns (label, attack_cat) are extracted prior to pipeline construction and programmatically asserted absent from feature lists.",
        "Non-predictive identifiers (id, srcip, dstip, sport, dsport) and capture timestamps (stime, ltime) are excluded from ML features to prevent topology/time memorization.",
        "Numerical columns undergo infinite-value replacement with NaN, median imputation, and StandardScaler normalization.",
        "Categorical columns (proto, service, state) undergo missing-token normalization, most-frequent imputation, and OneHotEncoder(handle_unknown='infrequent_if_exist', max_categories=30) so unseen categories in uploads never crash inference.",
        "The preprocessor is fitted strictly on the official training split and applied verbatim to testing and uploaded CSV files.",
    ]:
        story.append(Paragraph(f"&bull; {item}", styles["body"]))

    # 11. Machine Learning Algorithms
    story.append(Paragraph("10. Machine Learning Algorithms", styles["h1"]))
    story.append(
        Paragraph(
            "<b>Random Forest Classifier (Supervised):</b> Ensemble of decision trees trained with "
            "bootstrap aggregation and balanced subsample class weights. Serves as the primary "
            "supervised model for binary and multiclass classification.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Decision Tree Classifier (Supervised):</b> Single interpretable tree model trained "
            "on identical preprocessed features to provide a direct performance and speed baseline.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Isolation Forest (Unsupervised):</b> Isolates observations via random feature "
            "partitions without using any attack labels. Produces anomaly scores (higher values "
            "indicate rarer patterns). Outliers indicate statistical novelty and are explicitly "
            "NOT treated as confirmed attacks.",
            styles["body"],
        )
    )

    # 12. Model Training Methodology
    story.append(Paragraph("11. Model Training Methodology", styles["h1"]))
    story.append(
        Paragraph(
            "Models are trained independently via `python train_model.py` rather than inside the "
            "Streamlit UI lifecycle. Predefined official UNSW-NB15 training and testing splits are "
            "preserved without random mixing. Exact duplicate overlap between train and test rows "
            "is automatically audited during training. Fitted models, preprocessing pipelines, "
            "metadata, and evaluation metrics are serialized with Joblib and JSON.",
            styles["body"],
        )
    )

    # 13. Model Evaluation
    story.append(Paragraph("12. Model Evaluation Results", styles["h1"]))
    if metrics is None:
        story.append(
            Paragraph(
                "<b>PENDING:</b> No real model evaluation metrics exist yet because "
                "UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv have not been added "
                "and `python train_model.py` has not been executed. No fabricated values are shown.",
                styles["pending"],
            )
        )
    else:
        rows = [["Model", "Accuracy", "Precision", "Recall", "F1-Score", "FPR", "ROC-AUC"]]
        for m in metrics.get("binary_models", {}).values():
            rows.append(
                [
                    m["model_name"],
                    f"{m['accuracy']:.4f}",
                    f"{m['precision']:.4f}",
                    f"{m['recall']:.4f}",
                    f"{m['f1_score']:.4f}",
                    f"{m['false_positive_rate']:.4f}",
                    f"{m['roc_auc']:.4f}" if m.get("roc_auc") is not None else "N/A",
                ]
            )
        story.append(_styled_table(rows, col_widths=[1.4 * inch, 0.85 * inch, 0.85 * inch, 0.8 * inch, 0.85 * inch, 0.8 * inch, 0.85 * inch]))
        story.append(Spacer(1, 0.1 * inch))

        # Embed confusion matrix PNGs if generated
        for cm_file in ("cm_random_forest_binary.png", "cm_decision_tree_binary.png"):
            p = REPORTS_DIR / cm_file
            if p.is_file():
                story.append(Image(str(p), width=4.0 * inch, height=3.2 * inch))
                story.append(Spacer(1, 0.08 * inch))

    # 14. Screenshots
    story.append(Paragraph("13. Application Screenshots", styles["h1"]))
    screenshots_dir = REPORTS_DIR / "screenshots"
    found_shots = sorted(screenshots_dir.glob("*.png")) if screenshots_dir.is_dir() else []
    if found_shots:
        for img_path in found_shots:
            story.append(Paragraph(img_path.stem.replace("_", " ").title(), styles["small"]))
            story.append(Image(str(img_path), width=6.4 * inch, height=3.6 * inch))
            story.append(Spacer(1, 0.12 * inch))
    else:
        story.append(
            Paragraph(
                "<b>PENDING:</b> Actual dashboard screenshots are not yet captured in "
                "reports/screenshots/. After running `python train_model.py` and `streamlit run app.py`, "
                "save screenshots of each page into reports/screenshots/ and re-run "
                "`python generate_report.py` to embed them automatically.",
                styles["pending"],
            )
        )

    # 15. Results & Discussion
    story.append(Paragraph("14. Results and Discussion", styles["h1"]))
    if metrics is None:
        story.append(
            Paragraph(
                "<b>PENDING:</b> Comparative discussion of Random Forest vs. Decision Tree vs. "
                "Isolation Forest results will be completed after executing training on the "
                "official UNSW-NB15 dataset. Key evaluation focus includes precision, recall, "
                "F1-score, and false positive rate rather than accuracy alone due to class imbalance.",
                styles["pending"],
            )
        )
    else:
        rf = metrics["binary_models"].get("random_forest", {})
        dt = metrics["binary_models"].get("decision_tree", {})
        iso = metrics["unsupervised_models"].get("isolation_forest", {})
        story.append(
            Paragraph(
                f"On the official UNSW-NB15 test split, Random Forest achieved an F1-score of "
                f"{rf.get('f1_score', 0):.4f} with FPR {rf.get('false_positive_rate', 0):.4f}, "
                f"while Decision Tree achieved an F1-score of {dt.get('f1_score', 0):.4f} with "
                f"FPR {dt.get('false_positive_rate', 0):.4f}. Isolation Forest (trained without "
                f"labels) flagged {iso.get('flagged_anomalies', 0):,} records "
                f"({iso.get('anomaly_rate_pct', 0):.2f}%) as statistical anomalies.",
                styles["body"],
            )
        )

    # 16. Limitations
    story.append(Paragraph("15. Limitations", styles["h1"]))
    for item in [
        "Analyzes offline recorded traffic CSVs only; does not perform live packet sniffing or inline blocking.",
        "Does not predict future cyberattacks; it classifies and scores observed traffic records.",
        "ML predictions and unsupervised anomaly scores are probabilistic indicators, not confirmed security incidents.",
        "Performance reflects UNSW-NB15 synthetic/lab traffic characteristics and may not generalize unchanged to modern encrypted enterprise traffic.",
        "Rare attack classes (e.g., Worms, Shellcode, Analysis) have fewer training samples, affecting macro recall.",
    ]:
        story.append(Paragraph(f"&bull; {item}", styles["body"]))

    # 17. Future Scope
    story.append(Paragraph("16. Future Scope", styles["h1"]))
    for item in [
        "Integrate optional PCAP-to-flow feature extraction pipelines (e.g., CICFlowMeter/Zeek offline logs).",
        "Add hyperparameter tuning and cross-validation scripts using StratifiedKFold within the training split.",
        "Incorporate SHAP/LIME local feature explanations for flagged individual records.",
        "Evaluate additional gradient-boosted ensembles (e.g., HistGradientBoostingClassifier) and threshold calibration.",
    ]:
        story.append(Paragraph(f"&bull; {item}", styles["body"]))

    # 18. Conclusion
    story.append(Paragraph("17. Conclusion", styles["h1"]))
    story.append(
        Paragraph(
            "NetGuard AI demonstrates a complete, modular, and academically defensible approach "
            "to network anomaly detection and classification. By pairing strict leakage-free "
            "preprocessing and reproducible evaluation with an accessible six-page Streamlit "
            "dashboard and SQLite audit history, the system bridges Machine Learning engineering "
            "and practical cybersecurity traffic analysis.",
            styles["body"],
        )
    )

    # 19. References
    story.append(Paragraph("18. References", styles["h1"]))
    for ref in [
        "Moustafa, N., & Slay, J. (2015). UNSW-NB15: a comprehensive data set for network intrusion detection systems. MilCIS, IEEE.",
        "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825-2830.",
        "Liu, F. T., Ting, K. M., & Zhou, Z. H. (2008). Isolation Forest. Eighth IEEE International Conference on Data Mining (ICDM).",
        "Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5-32.",
        "Streamlit Documentation: https://docs.streamlit.io/",
    ]:
        story.append(Paragraph(f"&bull; {ref}", styles["body"]))

    doc.build(story, onFirstPage=_add_footer, onLaterPages=_add_footer)
    return output_path


if __name__ == "__main__":
    out = generate_pdf_report()
    print(f"Generated project report PDF: {out}")
