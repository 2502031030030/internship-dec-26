"""
Student Placement & Salary Package Prediction — Single-File Streamlit App
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Placement & Salary Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CAT_COLS = ["branch", "college_tier"]
NUM_COLS = [
    "cgpa",
    "backlogs",
    "coding_skills",
    "dsa_score",
    "aptitude_score",
    "communication_skills",
    "ml_knowledge",
    "system_design",
    "internships",
    "projects_count",
    "certifications",
    "hackathons",
    "open_source_contributions",
    "extracurriculars",
]
FEATURE_COLS = CAT_COLS + NUM_COLS
TARGET_CLS = "placement_status"
TARGET_REG = "salary_package_lpa"

DEFAULT_CSV_PATHS = [
    Path(__file__).resolve().parent / "student_placement_synthetic.csv",
    Path.cwd() / "student_placement_synthetic.csv",
    Path(r"c:\Users\Saumya\Downloads\student_placement_synthetic.csv"),
]

PRESETS: dict[str, dict[str, Any]] = {
    "High Achiever (Tier-1 CSE)": {
        "branch": "CSE",
        "college_tier": "Tier-1",
        "cgpa": 8.9,
        "backlogs": 0,
        "coding_skills": 8.8,
        "dsa_score": 8.6,
        "aptitude_score": 82.0,
        "communication_skills": 8.2,
        "ml_knowledge": 7.5,
        "system_design": 7.2,
        "internships": 2,
        "projects_count": 4,
        "certifications": 3,
        "hackathons": 2,
        "open_source_contributions": 2,
        "extracurriculars": 2,
    },
    "Balanced Profile (Tier-2 ECE)": {
        "branch": "ECE",
        "college_tier": "Tier-2",
        "cgpa": 7.3,
        "backlogs": 0,
        "coding_skills": 6.4,
        "dsa_score": 5.8,
        "aptitude_score": 66.0,
        "communication_skills": 6.5,
        "ml_knowledge": 4.5,
        "system_design": 4.0,
        "internships": 1,
        "projects_count": 3,
        "certifications": 2,
        "hackathons": 1,
        "open_source_contributions": 0,
        "extracurriculars": 1,
    },
    "Needs Improvement (Tier-3 ME)": {
        "branch": "ME",
        "college_tier": "Tier-3",
        "cgpa": 5.9,
        "backlogs": 2,
        "coding_skills": 4.2,
        "dsa_score": 3.5,
        "aptitude_score": 48.0,
        "communication_skills": 4.8,
        "ml_knowledge": 2.0,
        "system_design": 1.8,
        "internships": 0,
        "projects_count": 1,
        "certifications": 0,
        "hackathons": 0,
        "open_source_contributions": 0,
        "extracurriculars": 1,
    },
}

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .result-card {
        padding: 1.25rem 1.4rem;
        border-radius: 0.75rem;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background: rgba(128, 128, 128, 0.05);
        margin-bottom: 1rem;
    }
    .placed-badge {
        display: inline-block;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.95rem;
        background: rgba(16, 185, 129, 0.16);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.4);
    }
    .not-placed-badge {
        display: inline-block;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.95rem;
        background: rgba(239, 68, 68, 0.16);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.4);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data Loading & Model Training
# ---------------------------------------------------------------------------
def resolve_default_csv() -> Path | None:
    for path in DEFAULT_CSV_PATHS:
        if path.exists() and path.is_file():
            return path
    return None


@st.cache_data(show_spinner=False)
def load_dataset(file_bytes: bytes | None, file_path_str: str | None) -> pd.DataFrame:
    if file_bytes is not None:
        from io import BytesIO

        df = pd.read_csv(BytesIO(file_bytes))
    elif file_path_str is not None:
        df = pd.read_csv(file_path_str)
    else:
        raise FileNotFoundError("No CSV dataset found.")

    missing_cols = [c for c in FEATURE_COLS + [TARGET_CLS, TARGET_REG] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    return df


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
        ]
    )


@st.cache_resource(show_spinner="Training placement & salary prediction models...")
def train_models(
    df_hash: str,
    _df: pd.DataFrame,
    model_family: str,
    test_size: float,
) -> dict[str, Any]:
    """Train classification (placement) and regression (salary) pipelines."""
    X = _df[FEATURE_COLS]
    y_cls = _df[TARGET_CLS].astype(int)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_cls, test_size=test_size, random_state=42, stratify=y_cls
    )

    if model_family == "Linear (Logistic + Ridge)":
        cls_est = LogisticRegression(max_iter=500, random_state=42)
        reg_est = Ridge(alpha=1.0, random_state=42)
    else:
        cls_est = HistGradientBoostingClassifier(max_iter=200, random_state=42)
        reg_est = HistGradientBoostingRegressor(max_iter=200, random_state=42)

    cls_pipe = Pipeline([("pre", build_preprocessor()), ("model", cls_est)])
    cls_pipe.fit(X_tr, y_tr)

    y_pred_cls = cls_pipe.predict(X_te)
    y_prob_cls = cls_pipe.predict_proba(X_te)[:, 1]
    cls_metrics = {
        "accuracy": float(accuracy_score(y_te, y_pred_cls)),
        "roc_auc": float(roc_auc_score(y_te, y_prob_cls)),
        "f1": float(f1_score(y_te, y_pred_cls)),
        "precision": float(precision_score(y_te, y_pred_cls)),
        "recall": float(recall_score(y_te, y_pred_cls)),
        "confusion_matrix": confusion_matrix(y_te, y_pred_cls),
    }

    # Salary regressor trained only on placed students with valid salary
    placed_df = _df[(_df[TARGET_CLS] == 1) & (_df[TARGET_REG].notna())].copy()
    Xp = placed_df[FEATURE_COLS]
    yp = placed_df[TARGET_REG].astype(float)

    Xp_tr, Xp_te, yp_tr, yp_te = train_test_split(Xp, yp, test_size=test_size, random_state=42)
    reg_pipe = Pipeline([("pre", build_preprocessor()), ("model", reg_est)])
    reg_pipe.fit(Xp_tr, yp_tr)

    yp_pred = reg_pipe.predict(Xp_te)
    reg_metrics = {
        "r2": float(r2_score(yp_te, yp_pred)),
        "mae": float(mean_absolute_error(yp_te, yp_pred)),
        "rmse": float(root_mean_squared_error(yp_te, yp_pred)),
        "sample_eval": pd.DataFrame({"actual": yp_te.values, "predicted": yp_pred}).head(600),
    }

    # Extract feature weights if linear model is used, otherwise compute correlation proxy
    feature_names = list(cls_pipe.named_steps["pre"].get_feature_names_out())
    if model_family == "Linear (Logistic + Ridge)":
        cls_weights = cls_pipe.named_steps["model"].coef_[0]
        reg_weights = reg_pipe.named_steps["model"].coef_
    else:
        # Lightweight correlation magnitude fallback for tree model display
        enc_X = pd.DataFrame(
            cls_pipe.named_steps["pre"].transform(X_te), columns=feature_names
        )
        cls_weights = enc_X.apply(lambda col: np.corrcoef(col, y_te)[0, 1]).fillna(0.0).values
        enc_Xp = pd.DataFrame(
            reg_pipe.named_steps["pre"].transform(Xp_te), columns=feature_names
        )
        reg_weights = enc_Xp.apply(lambda col: np.corrcoef(col, yp_te)[0, 1]).fillna(0.0).values

    importance_df = pd.DataFrame(
        {
            "feature": [f.replace("cat__", "").replace("num__", "") for f in feature_names],
            "placement_effect": cls_weights,
            "salary_effect": reg_weights,
        }
    )

    return {
        "cls_pipe": cls_pipe,
        "reg_pipe": reg_pipe,
        "cls_metrics": cls_metrics,
        "reg_metrics": reg_metrics,
        "importance_df": importance_df,
        "n_train": len(X_tr),
        "n_test": len(X_te),
        "n_placed_train": len(Xp_tr),
        "model_family": model_family,
    }


def predict_student(
    models: dict[str, Any], profile: dict[str, Any], threshold: float
) -> tuple[float, bool, float]:
    row = pd.DataFrame([profile])[FEATURE_COLS]
    prob = float(models["cls_pipe"].predict_proba(row)[0, 1])
    placed = prob >= threshold
    salary = float(models["reg_pipe"].predict(row)[0])
    return prob, placed, max(0.0, salary)


def compute_what_if_suggestions(
    models: dict[str, Any], profile: dict[str, Any], threshold: float
) -> pd.DataFrame:
    base_prob, _, base_sal = predict_student(models, profile, threshold)
    candidates = [
        ("Clear all backlogs (0)", {"backlogs": 0}, profile["backlogs"] > 0),
        ("Add +1 Internship", {"internships": min(3, profile["internships"] + 1)}, profile["internships"] < 3),
        ("Improve CGPA by +0.5", {"cgpa": min(10.0, round(profile["cgpa"] + 0.5, 2))}, profile["cgpa"] < 10.0),
        ("Boost DSA Score by +1.5", {"dsa_score": min(10.0, round(profile["dsa_score"] + 1.5, 1))}, profile["dsa_score"] < 10.0),
        ("Boost Coding Skills by +1.5", {"coding_skills": min(10.0, round(profile["coding_skills"] + 1.5, 1))}, profile["coding_skills"] < 10.0),
        ("Boost ML Knowledge by +2.0", {"ml_knowledge": min(10.0, round(profile["ml_knowledge"] + 2.0, 1))}, profile["ml_knowledge"] < 10.0),
        ("Add +1 Project", {"projects_count": min(5, profile["projects_count"] + 1)}, profile["projects_count"] < 5),
        ("Boost Communication by +1.5", {"communication_skills": min(10.0, round(profile["communication_skills"] + 1.5, 1))}, profile["communication_skills"] < 10.0),
    ]

    rows = []
    for label, updates, applicable in candidates:
        if not applicable:
            continue
        mod_profile = {**profile, **updates}
        new_prob, _, new_sal = predict_student(models, mod_profile, threshold)
        rows.append(
            {
                "Action": label,
                "New Placement Prob": f"{new_prob * 100:.1f}%",
                "Prob Delta": (new_prob - base_prob) * 100,
                "New Est. Salary (LPA)": round(new_sal, 2),
                "Salary Delta (LPA)": round(new_sal - base_sal, 2),
            }
        )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("Prob Delta", ascending=False)


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Model & Data")
    uploaded_file = st.file_uploader(
        "Upload custom CSV (optional)",
        type=["csv"],
        help="Defaults to student_placement_synthetic.csv if present.",
    )

    default_path = resolve_default_csv()
    if uploaded_file is not None:
        df = load_dataset(uploaded_file.getvalue(), None)
        data_source_label = f"Uploaded: {uploaded_file.name}"
        df_sig = f"upload_{uploaded_file.name}_{uploaded_file.size}"
    elif default_path is not None:
        df = load_dataset(None, str(default_path))
        data_source_label = f"File: {default_path.name}"
        df_sig = f"path_{default_path}_{default_path.stat().st_mtime}"
    else:
        st.error(
            "Could not find `student_placement_synthetic.csv`. "
            "Please place it next to `app.py` or upload it above."
        )
        st.stop()

    st.caption(f"Loaded **{len(df):,}** student records ({data_source_label})")

    model_family = st.selectbox(
        "Model Architecture",
        options=["Linear (Logistic + Ridge)", "HistGradientBoosting"],
        index=0,
        help="Linear models train in <0.2s and achieve top accuracy on this dataset; HistGradientBoosting captures non-linear interactions.",
    )
    test_split = st.slider("Validation Split", min_value=0.10, max_value=0.35, value=0.20, step=0.05)
    threshold = st.slider(
        "Placement Decision Threshold",
        min_value=0.30,
        max_value=0.80,
        value=0.50,
        step=0.05,
        help="Minimum predicted probability required to classify a student as Placed.",
    )

models = train_models(df_sig, df, model_family, test_split)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🎓 Student Placement & Salary Package Prediction")
st.caption(
    f"Dual-model ML pipeline trained on **{len(df):,}** students — predicting **Placement Status** "
    f"(Accuracy: {models['cls_metrics']['accuracy']*100:.1f}%, ROC-AUC: {models['cls_metrics']['roc_auc']:.3f}) "
    f"and **Expected Salary Package in LPA** (R²: {models['reg_metrics']['r2']:.3f}, MAE: ±{models['reg_metrics']['mae']:.2f} LPA)."
)

# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab_predict, tab_explore, tab_perf, tab_batch = st.tabs(
    [
        "🎯 Predict Student",
        "📊 Dataset Explorer",
        "📈 Model Performance",
        "📂 Batch CSV Scoring",
    ]
)

# === TAB 1: PREDICT STUDENT ===
with tab_predict:
    def apply_preset(preset_values: dict[str, Any]) -> None:
        for field, val in preset_values.items():
            st.session_state[f"input_{field}"] = val

    default_preset = PRESETS["Balanced Profile (Tier-2 ECE)"]
    for field, val in default_preset.items():
        if f"input_{field}" not in st.session_state:
            st.session_state[f"input_{field}"] = val

    preset_cols = st.columns([1.2, 1.2, 1.2, 2.4])
    with preset_cols[0]:
        st.button(
            "🌟 High Achiever",
            width="stretch",
            on_click=apply_preset,
            args=(PRESETS["High Achiever (Tier-1 CSE)"],),
        )
    with preset_cols[1]:
        st.button(
            "⚖️ Balanced Profile",
            width="stretch",
            on_click=apply_preset,
            args=(PRESETS["Balanced Profile (Tier-2 ECE)"],),
        )
    with preset_cols[2]:
        st.button(
            "🔧 Needs Improvement",
            width="stretch",
            on_click=apply_preset,
            args=(PRESETS["Needs Improvement (Tier-3 ME)"],),
        )

    branches = sorted(df["branch"].unique().tolist())
    tiers = sorted(df["college_tier"].unique().tolist())

    c_acad, c_skills, c_exp = st.columns(3, gap="large")

    with c_acad:
        st.subheader("🏫 Academic Profile")
        branch = st.selectbox("Branch", options=branches, key="input_branch")
        college_tier = st.selectbox("College Tier", options=tiers, key="input_college_tier")
        cgpa = st.slider("CGPA", min_value=4.0, max_value=10.0, step=0.05, key="input_cgpa")
        backlogs = st.number_input("Active / Past Backlogs", min_value=0, max_value=10, step=1, key="input_backlogs")

    with c_skills:
        st.subheader("💻 Technical & Soft Skills")
        coding_skills = st.slider("Coding Skills (1–10)", 1.0, 10.0, step=0.1, key="input_coding_skills")
        dsa_score = st.slider("DSA Score (1–10)", 1.0, 10.0, step=0.1, key="input_dsa_score")
        aptitude_score = st.slider("Aptitude Score (20–100)", 20.0, 100.0, step=0.5, key="input_aptitude_score")
        communication_skills = st.slider("Communication Skills (1–10)", 1.0, 10.0, step=0.1, key="input_communication_skills")
        ml_knowledge = st.slider("ML Knowledge (0–10)", 0.0, 10.0, step=0.1, key="input_ml_knowledge")
        system_design = st.slider("System Design (0–10)", 0.0, 10.0, step=0.1, key="input_system_design")

    with c_exp:
        st.subheader("🚀 Experience & Activities")
        internships = st.slider("Internships Completed", 0, 5, step=1, key="input_internships")
        projects_count = st.slider("Projects Count", 0, 10, step=1, key="input_projects_count")
        certifications = st.slider("Certifications", 0, 10, step=1, key="input_certifications")
        hackathons = st.slider("Hackathons Participated", 0, 10, step=1, key="input_hackathons")
        open_source = st.slider("Open Source Contributions", 0, 10, step=1, key="input_open_source_contributions")
        extracurriculars = st.slider("Extracurriculars", 0, 10, step=1, key="input_extracurriculars")

    current_profile = {
        "branch": branch,
        "college_tier": college_tier,
        "cgpa": cgpa,
        "backlogs": backlogs,
        "coding_skills": coding_skills,
        "dsa_score": dsa_score,
        "aptitude_score": aptitude_score,
        "communication_skills": communication_skills,
        "ml_knowledge": ml_knowledge,
        "system_design": system_design,
        "internships": internships,
        "projects_count": projects_count,
        "certifications": certifications,
        "hackathons": hackathons,
        "open_source_contributions": open_source,
        "extracurriculars": extracurriculars,
    }

    prob, is_placed, pred_salary = predict_student(models, current_profile, threshold)
    mae = models["reg_metrics"]["mae"]
    sal_low = max(0.0, pred_salary - mae)
    sal_high = pred_salary + mae

    st.divider()
    res_left, res_right = st.columns([1.15, 1.35], gap="large")

    with res_left:
        badge_html = (
            '<span class="placed-badge">✅ LIKELY TO BE PLACED</span>'
            if is_placed
            else '<span class="not-placed-badge">⚠️ AT RISK — NOT PLACED</span>'
        )
        st.markdown(
            f"""
            <div class="result-card">
                <div style="margin-bottom: 0.75rem;">{badge_html}</div>
                <div style="font-size: 0.9rem; opacity: 0.8;">Placement Probability (Threshold: {threshold*100:.0f}%)</div>
                <div style="font-size: 2.3rem; font-weight: 800; margin: 0.1rem 0 0.6rem 0;">{prob*100:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(prob, 0.0), 1.0))

        m1, m2 = st.columns(2)
        sal_label = "Predicted Salary Package" if is_placed else "Expected Salary (If Placed)"
        m1.metric(sal_label, f"₹ {pred_salary:.2f} LPA")
        m2.metric("Typical Range (±MAE)", f"{sal_low:.2f} – {sal_high:.2f} LPA")

        # Peer percentile comparison
        similar_peers = df[
            (df["branch"] == branch) & (df["college_tier"] == college_tier) & (df[TARGET_CLS] == 1)
        ][TARGET_REG]
        if len(similar_peers) > 0:
            pct = float((similar_peers < pred_salary).mean() * 100)
            st.info(
                f"Compared to placed **{branch} ({college_tier})** peers in the dataset "
                f"(avg ₹{similar_peers.mean():.2f} LPA), this estimate sits around the **{pct:.0f}th percentile**."
            )

    with res_right:
        st.subheader("💡 What-If Improvement Simulator")
        st.caption("Estimated impact of single targeted improvements on your current profile:")
        what_if_df = compute_what_if_suggestions(models, current_profile, threshold)
        if what_if_df.empty:
            st.success("All tracked attributes are already at or above dataset maxima!")
        else:
            st.dataframe(
                what_if_df.style.format(
                    {
                        "Prob Delta": "{:+.2f}%",
                        "New Est. Salary (LPA)": "{:.2f}",
                        "Salary Delta (LPA)": "{:+.2f}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )


# === TAB 2: DATASET EXPLORER ===
with tab_explore:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Students", f"{len(df):,}")
    k2.metric("Overall Placement Rate", f"{df[TARGET_CLS].mean()*100:.2f}%")
    k3.metric("Avg Package (Placed)", f"₹ {df[TARGET_REG].mean():.2f} LPA")
    k4.metric("Max Package", f"₹ {df[TARGET_REG].max():.2f} LPA")

    f1, f2 = st.columns(2)
    sel_tiers = f1.multiselect(
        "Filter College Tier",
        options=sorted(df["college_tier"].unique()),
        default=sorted(df["college_tier"].unique()),
    )
    sel_branches = f2.multiselect(
        "Filter Branch",
        options=sorted(df["branch"].unique()),
        default=sorted(df["branch"].unique()),
    )

    fdf = df[df["college_tier"].isin(sel_tiers) & df["branch"].isin(sel_branches)]
    if fdf.empty:
        st.warning("No records match the selected filters.")
    else:
        ch1, ch2 = st.columns(2)
        with ch1:
            st.subheader("Placement Rate by Branch & Tier")
            rate_df = (
                fdf.groupby(["branch", "college_tier"], as_index=False)[TARGET_CLS]
                .mean()
                .rename(columns={TARGET_CLS: "placement_rate"})
            )
            rate_df["placement_pct"] = rate_df["placement_rate"] * 100
            chart_rate = (
                alt.Chart(rate_df)
                .mark_bar()
                .encode(
                    x=alt.X("branch:N", title="Branch"),
                    y=alt.Y("placement_pct:Q", title="Placement Rate (%)", scale=alt.Scale(domain=[0, 100])),
                    color=alt.Color("college_tier:N", title="College Tier"),
                    xOffset="college_tier:N",
                    tooltip=["branch", "college_tier", alt.Tooltip("placement_pct:Q", format=".1f")],
                )
                .properties(height=340)
            )
            st.altair_chart(chart_rate, width="stretch")

        with ch2:
            st.subheader("Salary Distribution by Tier (Placed)")
            placed_fdf = fdf[fdf[TARGET_CLS] == 1]
            if not placed_fdf.empty:
                sample_box = placed_fdf.sample(min(5000, len(placed_fdf)), random_state=42)
                chart_sal = (
                    alt.Chart(sample_box)
                    .mark_boxplot(extent="min-max")
                    .encode(
                        x=alt.X("college_tier:N", title="College Tier"),
                        y=alt.Y("salary_package_lpa:Q", title="Salary Package (LPA)"),
                        color=alt.Color("college_tier:N", legend=None),
                    )
                    .properties(height=340)
                )
                st.altair_chart(chart_sal, width="stretch")

        ch3, ch4 = st.columns(2)
        with ch3:
            st.subheader("CGPA vs Salary Package (Sampled)")
            if not placed_fdf.empty:
                scatter_sample = placed_fdf.sample(min(2000, len(placed_fdf)), random_state=42)
                chart_scatter = (
                    alt.Chart(scatter_sample)
                    .mark_circle(size=35, opacity=0.45)
                    .encode(
                        x=alt.X("cgpa:Q", title="CGPA", scale=alt.Scale(zero=False)),
                        y=alt.Y("salary_package_lpa:Q", title="Salary (LPA)"),
                        color=alt.Color("college_tier:N", title="Tier"),
                        tooltip=["branch", "college_tier", "cgpa", "internships", "dsa_score", "salary_package_lpa"],
                    )
                    .properties(height=320)
                )
                st.altair_chart(chart_scatter, width="stretch")

        with ch4:
            st.subheader("Feature Correlations with Targets")
            corr_cls = fdf[NUM_COLS + [TARGET_CLS]].corr()[TARGET_CLS].drop(TARGET_CLS)
            corr_sal = placed_fdf[NUM_COLS + [TARGET_REG]].corr()[TARGET_REG].drop(TARGET_REG)
            corr_df = pd.DataFrame(
                {
                    "Feature": NUM_COLS,
                    "Placement Corr": corr_cls.values,
                    "Salary Corr": corr_sal.values,
                }
            ).melt(id_vars="Feature", var_name="Target", value_name="Correlation")
            chart_corr = (
                alt.Chart(corr_df)
                .mark_bar()
                .encode(
                    y=alt.Y("Feature:N", sort="-x"),
                    x=alt.X("Correlation:Q", title="Pearson Correlation"),
                    color="Target:N",
                    yOffset="Target:N",
                    tooltip=["Feature", "Target", alt.Tooltip("Correlation:Q", format=".3f")],
                )
                .properties(height=320)
            )
            st.altair_chart(chart_corr, width="stretch")


# === TAB 3: MODEL PERFORMANCE ===
with tab_perf:
    st.subheader(f"Validation Metrics — {models['model_family']}")
    st.caption(
        f"Evaluated on {models['n_test']:,} held-out students ({test_split*100:.0f}% split). "
        f"Salary regressor evaluated on placed students in the split."
    )

    cm_cls, cm_reg = st.columns(2, gap="large")
    with cm_cls:
        st.markdown("**Placement Classifier (`placement_status`)**")
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Accuracy", f"{models['cls_metrics']['accuracy']*100:.2f}%")
        mc2.metric("ROC-AUC", f"{models['cls_metrics']['roc_auc']:.3f}")
        mc3.metric("F1 Score", f"{models['cls_metrics']['f1']:.3f}")
        mc4.metric("Recall", f"{models['cls_metrics']['recall']:.3f}")

        cm = models["cls_metrics"]["confusion_matrix"]
        cm_df = pd.DataFrame(
            cm,
            index=["Actual: Not Placed (0)", "Actual: Placed (1)"],
            columns=["Pred: Not Placed (0)", "Pred: Placed (1)"],
        )
        st.dataframe(cm_df, width="stretch")

    with cm_reg:
        st.markdown("**Salary Package Regressor (`salary_package_lpa`)**")
        mr1, mr2, mr3 = st.columns(3)
        mr1.metric("R² Score", f"{models['reg_metrics']['r2']:.4f}")
        mr2.metric("MAE", f"{models['reg_metrics']['mae']:.2f} LPA")
        mr3.metric("RMSE", f"{models['reg_metrics']['rmse']:.2f} LPA")

        eval_df = models["reg_metrics"]["sample_eval"]
        line_min = float(min(eval_df["actual"].min(), eval_df["predicted"].min()))
        line_max = float(max(eval_df["actual"].max(), eval_df["predicted"].max()))
        diag_df = pd.DataFrame({"x": [line_min, line_max], "y": [line_min, line_max]})

        pts = (
            alt.Chart(eval_df)
            .mark_circle(size=30, opacity=0.4)
            .encode(
                x=alt.X("actual:Q", title="Actual Salary (LPA)"),
                y=alt.Y("predicted:Q", title="Predicted Salary (LPA)"),
                tooltip=[alt.Tooltip("actual:Q", format=".2f"), alt.Tooltip("predicted:Q", format=".2f")],
            )
        )
        diag = alt.Chart(diag_df).mark_line(color="#ef4444", strokeDash=[5, 5]).encode(x="x:Q", y="y:Q")
        st.altair_chart((pts + diag).properties(height=280), width="stretch")

    st.divider()
    st.subheader("Top Feature Drivers")
    imp_df = models["importance_df"].copy()
    imp_long = imp_df.melt(id_vars="feature", var_name="Model", value_name="Effect")
    imp_long["AbsEffect"] = imp_long["Effect"].abs()
    top_feats = imp_long.groupby("feature")["AbsEffect"].max().nlargest(14).index.tolist()
    imp_plot = (
        alt.Chart(imp_long[imp_long["feature"].isin(top_feats)])
        .mark_bar()
        .encode(
            y=alt.Y("feature:N", sort=alt.EncodingSortField(field="AbsEffect", op="max", order="descending")),
            x=alt.X("Effect:Q", title="Standardized Weight / Correlation Proxy"),
            color="Model:N",
            yOffset="Model:N",
            tooltip=["feature", "Model", alt.Tooltip("Effect:Q", format=".3f")],
        )
        .properties(height=360)
    )
    st.altair_chart(imp_plot, width="stretch")


# === TAB 4: BATCH CSV SCORING ===
with tab_batch:
    st.subheader("📂 Batch Student Placement & Salary Prediction")
    st.write(
        "Upload a CSV containing student profiles (matching the 16 input feature columns) "
        "to score all rows at once and download the results."
    )

    sample_template = df[FEATURE_COLS].head(10).to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Sample Input Template (10 rows)",
        data=sample_template,
        file_name="student_placement_template.csv",
        mime="text/csv",
    )

    batch_file = st.file_uploader("Upload CSV for Batch Prediction", type=["csv"], key="batch_uploader")
    if batch_file is not None:
        try:
            batch_df = pd.read_csv(batch_file)
            missing = [c for c in FEATURE_COLS if c not in batch_df.columns]
            if missing:
                st.error(f"Uploaded CSV is missing required feature columns: {missing}")
            else:
                probs = models["cls_pipe"].predict_proba(batch_df[FEATURE_COLS])[:, 1]
                preds = (probs >= threshold).astype(int)
                sals = np.maximum(0.0, models["reg_pipe"].predict(batch_df[FEATURE_COLS]))

                scored_df = batch_df.copy()
                scored_df["placement_probability"] = np.round(probs, 4)
                scored_df["predicted_placement"] = preds
                scored_df["predicted_salary_lpa"] = np.where(preds == 1, np.round(sals, 2), np.nan)
                scored_df["expected_salary_if_placed_lpa"] = np.round(sals, 2)

                b1, b2, b3 = st.columns(3)
                b1.metric("Rows Scored", f"{len(scored_df):,}")
                b2.metric("Predicted Placed", f"{int(preds.sum()):,} ({preds.mean()*100:.1f}%)")
                placed_sals = scored_df.loc[scored_df["predicted_placement"] == 1, "predicted_salary_lpa"]
                b3.metric(
                    "Avg Predicted Salary (Placed)",
                    f"₹ {placed_sals.mean():.2f} LPA" if len(placed_sals) > 0 else "N/A",
                )

                st.dataframe(scored_df.head(100), width="stretch")
                st.download_button(
                    "⬇️ Download Scored Predictions CSV",
                    data=scored_df.to_csv(index=False).encode("utf-8"),
                    file_name="student_placement_predictions.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.error(f"Failed to process batch CSV: {exc}")
