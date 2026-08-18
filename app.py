"""
ML Assignment 2 - Streamlit Web Application
Interactive Machine Learning Classification Studio for Bank Customer Churn Prediction.

Assignment Requirements Covered:
  a. Dataset upload option (CSV)
  b. Model selection dropdown
  c. Display of evaluation metrics (Accuracy, AUC, Precision, Recall, F1, MCC)
  d. Confusion matrix and classification report
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
    roc_curve,
)

# ─────────────────────────────────────────────
# 1. Page Configuration & Professional Theme
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="FinPulse Analytics | Bank Customer Churn Classification",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for Professional Corporate/Fintech Aesthetic
st.markdown(
    """
    <style>
    .metric-card {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.9), rgba(30, 41, 59, 0.8));
        border: 1px solid rgba(16, 185, 129, 0.25);
        border-radius: 8px;
        padding: 14px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.15);
        transition: border-color 0.2s ease;
    }
    .metric-card:hover {
        border-color: #10b981;
    }
    .metric-title {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #f8fafc;
    }
    .hero-banner {
        background: linear-gradient(120deg, #064e3b 0%, #0f172a 60%, #1e1b4b 100%);
        border-radius: 10px;
        padding: 22px 26px;
        margin-bottom: 22px;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0;
    }
    .hero-subtitle {
        font-size: 0.92rem;
        color: #cbd5e1;
        margin-top: 6px;
        margin-bottom: 0;
    }
    .badge-tag {
        background: #0f766e;
        color: #e6fffa;
        padding: 3px 10px;
        border-radius: 4px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        display: inline-block;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# 2. Directory & Model Setup
# ─────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")

MODELS = {
    "Random Forest (Ensemble)": "random_forest.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Logistic Regression": "logistic_regression.pkl",
    "K-Nearest Neighbors (KNN)": "knn.pkl",
    "Naive Bayes (Gaussian)": "naive_bayes.pkl",
}


@st.cache_resource
def load_model(model_name):
    """Load a trained model artifact."""
    model_file = MODELS[model_name]
    model_path = os.path.join(MODEL_DIR, model_file)
    return joblib.load(model_path)


@st.cache_resource
def load_scaler():
    """Load fitted standard scaler."""
    return joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))


@st.cache_resource
def load_feature_names():
    """Load feature column names."""
    return joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))


def calculate_metrics(y_true, y_pred, y_prob):
    """Compute all 6 assignment-mandated classification metrics."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "AUC Score": roc_auc_score(y_true, y_prob),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }


# ─────────────────────────────────────────────
# 3. Sidebar Controls
# ─────────────────────────────────────────────
st.sidebar.markdown("### Control Panel")

# a. Dataset upload option (CSV)
st.sidebar.markdown("#### 1. Evaluation Dataset (CSV)")
uploaded_file = st.sidebar.file_uploader(
    "Upload custom test CSV (with 'target' column)",
    type=["csv"],
    help="Upload an evaluation CSV containing customer features and the binary target column (1=Churned, 0=Retained).",
)

# b. Model selection dropdown
st.sidebar.markdown("#### 2. Classifier Selection")
selected_model = st.sidebar.selectbox(
    "Active Model for Deep-Dive:",
    list(MODELS.keys()),
    index=0,
)

st.sidebar.markdown("---")
theme_palette = st.sidebar.selectbox(
    "Heatmap Color Palette:",
    ["viridis", "mako", "crest", "magma", "Blues"],
    index=0,
)

st.sidebar.markdown(
    """
    <div style='margin-top: 18px; padding: 12px; background: rgba(16, 185, 129, 0.08); border-left: 3px solid #10b981; border-radius: 4px; font-size: 0.8rem; color: #cbd5e1;'>
        <b>Benchmark Summary:</b> Random Forest delivers the highest overall classification performance (AUC: 0.8647, Precision: 0.8505).
    </div>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# 4. Data Processing & Validation
# ─────────────────────────────────────────────
if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.sidebar.success(f"File Loaded: {uploaded_file.name} ({data.shape[0]} rows)")
else:
    default_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_data.csv")
    if os.path.exists(default_path):
        data = pd.read_csv(default_path)
        st.sidebar.info(f"Using default test_data.csv ({data.shape[0]} samples)")
    else:
        st.error("Default test_data.csv not found. Please upload a test dataset.")
        st.stop()

if "target" not in data.columns:
    st.error("Uploaded CSV must contain a 'target' column (0 = Retained, 1 = Churned).")
    st.stop()

feature_names = load_feature_names()
missing_features = [f for f in feature_names if f not in data.columns]
if missing_features:
    st.error(f"Missing required feature columns: {missing_features}")
    st.stop()

X_test = data[feature_names]
y_test = data["target"]

scaler = load_scaler()
X_test_scaled = scaler.transform(X_test)

# ─────────────────────────────────────────────
# 5. Header Banner
# ─────────────────────────────────────────────
st.markdown(
    """
    <div class="hero-banner">
        <span class="badge-tag">Machine Learning Evaluation Studio</span>
        <h1 class="hero-title" style="margin-top: 8px;">FinPulse Analytics — Bank Customer Churn Classification</h1>
        <p class="hero-subtitle">
            Comparative evaluation platform analyzing 5 machine learning classification models across 14 customer behavioral attributes.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# 6. Tabbed Navigation Layout
# ─────────────────────────────────────────────
tab_eval, tab_compare, tab_data = st.tabs(
    ["Model Evaluation", "Model Comparison Leaderboard", "Dataset Explorer"]
)

# ─────────────────────────────────────────────
# TAB 1: Single Model Evaluation
# ─────────────────────────────────────────────
with tab_eval:
    st.subheader(f"Diagnostic Evaluation: {selected_model}")

    model = load_model(selected_model)
    y_pred = model.predict(X_test_scaled)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
    else:
        y_prob = model.decision_function(X_test_scaled)

    # c. Display of 6 evaluation metrics
    metrics = calculate_metrics(y_test, y_pred, y_prob)

    c1, c2, c3, c4, c5, c6 = st.columns(6)

    def render_metric_card(col, title, val):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">{title}</div>
                    <div class="metric-value">{val:.4f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    render_metric_card(c1, "Accuracy", metrics["Accuracy"])
    render_metric_card(c2, "AUC Score", metrics["AUC Score"])
    render_metric_card(c3, "Precision", metrics["Precision"])
    render_metric_card(c4, "Recall", metrics["Recall"])
    render_metric_card(c5, "F1 Score", metrics["F1 Score"])
    render_metric_card(c6, "MCC", metrics["MCC"])

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    # d. Confusion Matrix + ROC Curve / Classification Report
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.5), facecolor="none")
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=theme_palette,
            cbar=False,
            xticklabels=["Retained (0)", "Churned (1)"],
            yticklabels=["Retained (0)", "Churned (1)"],
            ax=ax_cm,
            annot_kws={"size": 13, "weight": "bold"},
        )
        ax_cm.set_xlabel("Predicted Label", fontsize=10, fontweight="bold", color="#94a3b8")
        ax_cm.set_ylabel("Actual Label", fontsize=10, fontweight="bold", color="#94a3b8")
        ax_cm.tick_params(colors="#94a3b8")
        plt.tight_layout()
        st.pyplot(fig_cm)

    with col_right:
        st.markdown("#### Receiver Operating Characteristic (ROC)")
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        fig_roc, ax_roc = plt.subplots(figsize=(5.5, 4.5))
        ax_roc.plot(fpr, tpr, color="#10b981", lw=2.2, label=f"AUC = {metrics['AUC Score']:.4f}")
        ax_roc.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", lw=1.2, label="Random Guess (0.50)")
        ax_roc.set_xlabel("False Positive Rate", fontsize=10)
        ax_roc.set_ylabel("True Positive Rate", fontsize=10)
        ax_roc.set_title(f"ROC Curve — {selected_model}", fontsize=11, fontweight="bold")
        ax_roc.legend(loc="lower right", fontsize=9)
        ax_roc.grid(alpha=0.25)
        plt.tight_layout()
        st.pyplot(fig_roc)

    st.markdown("#### Detailed Classification Report")
    report = classification_report(
        y_test, y_pred, target_names=["Retained (0)", "Churned (1)"], output_dict=True
    )
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(
        report_df.style.format("{:.4f}").background_gradient(cmap="viridis", subset=["f1-score"]),
        use_container_width=True,
    )

# ─────────────────────────────────────────────
# TAB 2: Leaderboard & Model Comparison
# ─────────────────────────────────────────────
with tab_compare:
    st.subheader("Comparative Performance Across All 5 Classifiers")

    all_results = []
    for model_name in MODELS:
        m = load_model(model_name)
        preds = m.predict(X_test_scaled)
        if hasattr(m, "predict_proba"):
            probs = m.predict_proba(X_test_scaled)[:, 1]
        else:
            probs = m.decision_function(X_test_scaled)
        mets = calculate_metrics(y_test, preds, probs)
        mets["Model"] = model_name
        all_results.append(mets)

    results_df = pd.DataFrame(all_results)[
        ["Model", "Accuracy", "AUC Score", "Precision", "Recall", "F1 Score", "MCC"]
    ]

    # Styled Leaderboard Table
    st.dataframe(
        results_df.style.highlight_max(
            subset=["Accuracy", "AUC Score", "Precision", "Recall", "F1 Score", "MCC"],
            color="#10b981",
        ).format({
            "Accuracy": "{:.4f}",
            "AUC Score": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1 Score": "{:.4f}",
            "MCC": "{:.4f}",
        }),
        use_container_width=True,
    )

    st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)

    # Comparison Bar Chart
    st.markdown("#### Multi-Metric Benchmark Comparison")
    fig_bar, ax_bar = plt.subplots(figsize=(11, 4.5))
    metrics_list = ["Accuracy", "AUC Score", "Precision", "Recall", "F1 Score", "MCC"]
    x = np.arange(len(metrics_list))
    width = 0.15
    colors = ["#10b981", "#06b6d4", "#6366f1", "#f59e0b", "#ec4899"]

    for i, (_, row) in enumerate(results_df.iterrows()):
        vals = [row[m] for m in metrics_list]
        ax_bar.bar(x + i * width, vals, width, label=row["Model"], color=colors[i % len(colors)])

    ax_bar.set_xticks(x + width * 2)
    ax_bar.set_xticklabels(metrics_list, fontsize=10, fontweight="bold")
    ax_bar.set_ylim(0, 1.08)
    ax_bar.set_ylabel("Score", fontsize=10)
    ax_bar.set_title("Benchmark Comparison of All Classifiers", fontsize=12, fontweight="bold")
    ax_bar.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=9)
    ax_bar.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig_bar)

# ─────────────────────────────────────────────
# TAB 3: Data Explorer
# ─────────────────────────────────────────────
with tab_data:
    st.subheader("Evaluation Dataset Inspection & Behavioral Features")
    col_d1, col_d2, col_d3 = st.columns(3)
    col_d1.metric("Total Test Instances", f"{data.shape[0]:,}")
    col_d2.metric("Input Attributes", len(feature_names))
    col_d3.metric("Churn Ratio (Positive Class)", f"{y_test.mean():.1%}")

    st.markdown("#### Sample Records")
    st.dataframe(data.head(25), use_container_width=True)

    st.markdown("#### Feature Statistics Breakdown")
    st.dataframe(data.describe().style.format("{:.2f}"), use_container_width=True)

# ─────────────────────────────────────────────
# 7. Footer
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #64748b; font-size: 0.85rem; padding: 10px;'>
        <b>BITS Pilani — Work Integrated Learning Programmes (WILP)</b> | M.Tech AIML / DSE<br>
        Machine Learning Assignment 2 • Bank Customer Churn Classifier
    </div>
    """,
    unsafe_allow_html=True,
)
