from __future__ import annotations

import io
import zipfile
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


st.set_page_config(
    page_title="Bank Customer Churn Research",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATASET_PAGE = (
    "https://www.kaggle.com/datasets/"
    "shantanudhakadd/bank-customer-churn-prediction"
)
DOWNLOAD_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "shantanudhakadd/bank-customer-churn-prediction"
)
RANDOM_STATE = 42
ID_COLUMNS = {"id", "customerid", "rownumber", "surname"}
MODEL_NAMES = ("Logistic Regression", "Decision Tree", "Random Forest")


def _read_csv_payload(payload: bytes) -> pd.DataFrame:
    """Read a CSV payload or the first suitable CSV from a downloaded archive."""
    if zipfile.is_zipfile(io.BytesIO(payload)):
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            csv_names = [
                name for name in archive.namelist()
                if name.lower().endswith(".csv") and not name.startswith("__MACOSX/")
            ]
            if not csv_names:
                raise ValueError("The downloaded archive does not contain a CSV file.")
            preferred = next(
                (name for name in csv_names if "churn" in name.lower()),
                csv_names[0],
            )
            with archive.open(preferred) as csv_file:
                return pd.read_csv(csv_file)
    return pd.read_csv(io.BytesIO(payload))


@st.cache_data(show_spinner=False)
def download_dataset() -> pd.DataFrame:
    response = requests.get(DOWNLOAD_URL, timeout=30)
    response.raise_for_status()
    return _read_csv_payload(response.content)


def find_target(data: pd.DataFrame) -> str | None:
    return next(
        (column for column in data.columns if column.strip().lower() == "exited"),
        None,
    )


def prepare_data(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    target = find_target(data)
    if target is None:
        raise ValueError("The CSV must include an 'Exited' target column.")

    original_rows, original_columns = data.shape
    missing_by_column = data.isna().sum()
    missing_total = int(missing_by_column.sum())
    duplicate_count = int(data.duplicated().sum())
    clean = data.drop_duplicates().copy()
    target_missing = int(clean[target].isna().sum())
    clean = clean.dropna(subset=[target]).copy()

    # Normalize the expected binary target while preserving its underlying meaning.
    values = set(clean[target].dropna().unique())
    if values != {0, 1} and values != {0.0, 1.0}:
        raise ValueError(
            "The 'Exited' column must contain binary 0/1 values "
            "(1 = churned, 0 = retained)."
        )
    clean[target] = clean[target].astype(int)
    if target != "Exited":
        clean = clean.rename(columns={target: "Exited"})
        target = "Exited"

    excluded = [
        column for column in clean.columns
        if column.strip().lower() in ID_COLUMNS or column == target
    ]
    features = clean.drop(columns=excluded)
    if features.empty:
        raise ValueError("No usable predictor columns remain after excluding IDs.")

    report = {
        "target": target,
        "original_rows": original_rows,
        "original_columns": original_columns,
        "missing_by_column": missing_by_column,
        "missing_total": missing_total,
        "duplicates": duplicate_count,
        "target_missing": target_missing,
        "excluded": excluded,
        "clean_rows": len(clean),
        "train_rows": len(clean) - (len(clean) + 4) // 5,
        "test_rows": (len(clean) + 4) // 5,
        "features": features.columns.tolist(),
        "data": clean,
        "X": features,
        "y": clean[target],
    }
    return clean, report


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    categorical = features.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()
    numeric = [column for column in features.columns if column not in categorical]

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                        ),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


@st.cache_resource(show_spinner="Training and evaluating the three models…")
def train_models(data: pd.DataFrame) -> dict[str, Any]:
    _, report = prepare_data(data)
    X_train, X_test, y_train, y_test = train_test_split(
        report["X"],
        report["y"],
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=report["y"],
    )
    estimators = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }
    results: dict[str, Any] = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "pipelines": {},
        "metrics": {},
        "probabilities": {},
        "predictions": {},
    }
    for name, estimator in estimators.items():
        pipeline = Pipeline(
            [("preprocess", build_preprocessor(X_train)), ("model", estimator)]
        )
        pipeline.fit(X_train, y_train)
        prediction = pipeline.predict(X_test)
        probability = pipeline.predict_proba(X_test)[:, 1]
        results["pipelines"][name] = pipeline
        results["predictions"][name] = prediction
        results["probabilities"][name] = probability
        results["metrics"][name] = {
            "Accuracy": accuracy_score(y_test, prediction),
            "Precision": precision_score(y_test, prediction, zero_division=0),
            "Recall": recall_score(y_test, prediction, zero_division=0),
            "F1 Score": f1_score(y_test, prediction, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, probability),
        }
    results["train_size"] = len(X_train)
    results["test_size"] = len(X_test)
    return results


def feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocess"]
    estimator = pipeline.named_steps["model"]
    names = preprocessor.get_feature_names_out()
    if isinstance(estimator, LogisticRegression):
        values = estimator.coef_[0]
        output = pd.DataFrame(
            {
                "Feature": names,
                "Importance": abs(values),
                "Coefficient": values,
            }
        )
        output["Direction"] = output["Coefficient"].map(
            lambda value: "Higher churn odds" if value > 0 else "Lower churn odds"
        )
    else:
        values = estimator.feature_importances_
        output = pd.DataFrame({"Feature": names, "Importance": values})
    return output.sort_values("Importance", ascending=False).head(15)


def association_test(data: pd.DataFrame, factor: str) -> dict[str, float]:
    table = pd.crosstab(data[factor], data["Exited"])
    chi2, p_value, _, _ = chi2_contingency(table)
    n = table.to_numpy().sum()
    denominator = n * min(table.shape[0] - 1, table.shape[1] - 1)
    cramer_v = (chi2 / denominator) ** 0.5 if denominator else 0.0
    return {"chi2": float(chi2), "p": float(p_value), "cramers_v": cramer_v}


def percent(value: float) -> str:
    return f"{value:.1%}"


def heading(title: str, subtitle: str | None = None) -> None:
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def show_dataset(data: pd.DataFrame, report: dict[str, Any]) -> None:
    heading("Dataset Explorer", "Inspect the loaded source data and preprocessing audit.")
    st.markdown(
        f"**Source:** [Kaggle — Bank Customer Churn Prediction]({DATASET_PAGE})  \n"
        "The app attempts a direct download; use the CSV upload in the sidebar if "
        "Kaggle restricts access."
    )
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Original rows", f"{report['original_rows']:,}")
    col2.metric("Original columns", report["original_columns"])
    col3.metric("Missing cells", f"{report['missing_total']:,}")
    col4.metric("Exact duplicate rows", f"{report['duplicates']:,}")

    with st.expander("Preprocessing audit", expanded=True):
        st.markdown(
            "- Removed exact duplicate rows and records with a missing target.\n"
            "- Excluded identifier-like columns and the target from predictors.\n"
            "- Split into stratified 80% training / 20% testing sets (random state 42).\n"
            "- Imputed missing values and fit scaling/one-hot encoding within each "
            "training pipeline; unknown test categories are ignored."
        )
        st.write(
            f"Rows available after duplicate/target cleanup: **{report['clean_rows']:,}**  \n"
            f"Excluded from predictors: **{', '.join(report['excluded'])}**  \n"
            f"Features retained: **{len(report['features'])}**"
        )
        st.write(
            f"Final split sizes: **{report['train_rows']:,} training** / "
            f"**{report['test_rows']:,} testing** (stratified 80/20 split)."
        )
        if report["missing_total"]:
            st.dataframe(
                report["missing_by_column"][report["missing_by_column"] > 0]
                .rename("Missing values")
                .to_frame(),
                use_container_width=True,
            )
        else:
            st.success("No missing cells found in the uploaded source data.")

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Column types and distributions")
        schema = pd.DataFrame(
            {
                "Column": data.columns,
                "Data type": data.dtypes.astype(str).values,
                "Distinct values": data.nunique(dropna=False).values,
                "Missing": data.isna().sum().values,
            }
        )
        st.dataframe(schema, use_container_width=True, hide_index=True)
    with right:
        st.subheader("Preview")
        st.dataframe(data.head(20), use_container_width=True, hide_index=True)
        numeric = data.select_dtypes(include="number").columns.tolist()
        if numeric:
            selected = st.selectbox("Numeric distribution", numeric)
            fig = px.histogram(data, x=selected, color_discrete_sequence=["#4f46e5"])
            fig.update_layout(height=300, margin=dict(t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)


def show_overview(data: pd.DataFrame, report: dict[str, Any]) -> None:
    heading(
        "Predicting Bank Customer Churn Using Machine Learning and Customer Engagement Analysis",
        "A reproducible, data-driven investigation of customer attrition and engagement.",
    )
    st.markdown("### Research objectives")
    objectives = [
        "Determine whether customer demographics and banking characteristics can predict attrition.",
        "Compare three supervised machine-learning classification models.",
        "Investigate whether customer inactivity is associated with increased churn risk.",
        "Examine whether banking product relationships influence customer retention.",
    ]
    st.markdown("\n".join(f"- {item}" for item in objectives))

    customers = len(data)
    churned = int(data["Exited"].sum())
    retained = customers - churned
    churn_rate = churned / customers if customers else 0
    kpis = st.columns(5)
    kpis[0].metric("Total customers", f"{customers:,}")
    kpis[1].metric("Churned", f"{churned:,}")
    kpis[2].metric("Retained", f"{retained:,}")
    kpis[3].metric("Overall churn", percent(churn_rate))
    kpis[4].metric("Available features", len(report["features"]))

    st.subheader("Customer outcome distribution")
    counts = data["Exited"].map({0: "Retained", 1: "Churned"}).value_counts()
    fig = px.pie(
        values=counts.values,
        names=counts.index,
        hole=0.55,
        color=counts.index,
        color_discrete_map={"Retained": "#16a085", "Churned": "#ef6c5b"},
    )
    fig.update_layout(height=330, margin=dict(t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"Dataset source: Kaggle. Source file contains {report['original_rows']:,} "
        f"rows and {report['original_columns']} columns; all displayed rates are "
        "calculated from the currently loaded data."
    )


def show_experiment_one(data: pd.DataFrame, results: dict[str, Any]) -> None:
    heading(
        "Experiment 1: Customer Churn Classification",
        "Research question: Can demographic and banking attributes predict customer churn?",
    )
    st.markdown(
        "All models use the same stratified train/test split. Preprocessing is fitted "
        "inside each training pipeline to prevent test-set leakage."
    )
    metric_frame = pd.DataFrame(results["metrics"]).T
    best_model = metric_frame["F1 Score"].idxmax()
    st.success(
        f"Best model by test F1 score: **{best_model}** "
        f"({metric_frame.loc[best_model, 'F1 Score']:.3f}). "
        "Precision, recall, and ROC-AUC are shown alongside F1 for balance."
    )
    st.dataframe(
        metric_frame.style.format("{:.3f}").highlight_max(
            subset=list(metric_frame.columns), color="#d9f2e6"
        ),
        use_container_width=True,
    )
    model_name = st.selectbox("Inspect a model", MODEL_NAMES, key="exp1_model")
    metrics = results["metrics"][model_name]
    cards = st.columns(5)
    for card, metric in zip(cards, ("Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC")):
        card.metric(metric, f"{metrics[metric]:.3f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        matrix = confusion_matrix(
            results["y_test"], results["predictions"][model_name], labels=[0, 1]
        )
        fig = px.imshow(
            matrix,
            text_auto=True,
            x=["Predicted retained", "Predicted churn"],
            y=["Actual retained", "Actual churn"],
            color_continuous_scale="Blues",
            aspect="auto",
        )
        fig.update_layout(height=350, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("ROC curves")
        fig = go.Figure()
        for name in MODEL_NAMES:
            fpr, tpr, _ = roc_curve(
                results["y_test"], results["probabilities"][name]
            )
            fig.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=f"{name} (AUC {results['metrics'][name]['ROC-AUC']:.3f})",
                    line=dict(width=3 if name == model_name else 2),
                )
            )
        fig.add_trace(
            go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                line=dict(dash="dash", color="#999"),
            )
        )
        fig.update_layout(
            xaxis_title="False positive rate",
            yaxis_title="True positive rate",
            height=350,
            margin=dict(t=20, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature associations in the loaded dataset")
    for column, title in (
        ("Age", "Churn by age group"),
        ("Geography", "Churn by geography"),
        ("Gender", "Churn by gender"),
        ("Balance", "Churn by account balance"),
        ("NumOfProducts", "Churn by number of products"),
    ):
        if column not in data:
            continue
        frame = data[[column, "Exited"]].dropna().copy()
        if column == "Age":
            frame["Group"] = pd.cut(
                frame[column],
                bins=[-float("inf"), 30, 40, 50, 60, float("inf")],
                labels=["≤30", "31–40", "41–50", "51–60", "61+"],
            )
        elif column == "Balance":
            frame["Group"] = pd.qcut(
                frame[column], q=5, duplicates="drop"
            ).astype(str)
        else:
            frame["Group"] = frame[column].astype(str)
        rates = (
            frame.groupby("Group", observed=True)["Exited"]
            .agg(churn_rate="mean", customers="size")
            .reset_index()
        )
        fig = px.bar(
            rates,
            x="Group",
            y="churn_rate",
            hover_data=["customers"],
            title=title,
            labels={"Group": column, "churn_rate": "Churn percentage"},
            color="churn_rate",
            color_continuous_scale="OrRd",
        )
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader(f"Feature importance — {model_name}")
    importance = feature_importance(results["pipelines"][model_name])
    fig = px.bar(
        importance.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Blues",
    )
    fig.update_layout(height=max(360, 26 * len(importance)), coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)
    if "Coefficient" in importance:
        st.caption(
            "Logistic Regression importance is absolute standardized coefficient "
            "magnitude; the table below also reports coefficient direction."
        )
        st.dataframe(
            importance[["Feature", "Coefficient", "Direction"]],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.caption("Tree-based importance is impurity-based and is not causal evidence.")


def show_engagement(data: pd.DataFrame) -> None:
    heading(
        "Experiment 2: Customer Engagement and Churn Risk",
        "Research question: Is customer engagement significantly associated with attrition?",
    )
    st.markdown(
        "Engagement is operationalized using available activity and relationship "
        "indicators: active-member status and number of products. Associations are "
        "tested with Pearson's chi-square; Cramér's V summarizes effect size. "
        "These observational results do not establish causality."
    )
    factors = []
    if "IsActiveMember" in data:
        factors.append(("IsActiveMember", "Active-member status"))
    if "NumOfProducts" in data:
        factors.append(("NumOfProducts", "Number of products"))
    if not factors:
        st.warning(
            "This dataset has neither IsActiveMember nor NumOfProducts, so the "
            "engagement analysis cannot be calculated."
        )
        return

    summary_rows = []
    cols = st.columns(len(factors))
    for (column, label), container in zip(factors, cols):
        grouped = (
            data.groupby(column, dropna=False)["Exited"]
            .agg(customers="size", churn_rate="mean")
            .reset_index()
        )
        test = association_test(data.dropna(subset=[column]), column)
        container.metric(
            f"χ² test: {label}",
            f"p = {test['p']:.3g}",
            f"Cramér's V = {test['cramers_v']:.3f}",
        )
        summary_rows.append(
            {
                "Engagement measure": label,
                "Chi-square": test["chi2"],
                "p-value": test["p"],
                "Cramér's V": test["cramers_v"],
            }
        )
        grouped[column] = grouped[column].astype(str)
        fig = px.bar(
            grouped,
            x=column,
            y="churn_rate",
            hover_data=["customers"],
            title=f"Churn rate by {label.lower()}",
            labels={column: label, "churn_rate": "Churn percentage"},
            color="churn_rate",
            color_continuous_scale="OrRd",
        )
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Statistical test summary")
    st.dataframe(
        pd.DataFrame(summary_rows).style.format(
            {"Chi-square": "{:.3f}", "p-value": "{:.4g}", "Cramér's V": "{:.3f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "A small p-value is evidence of association under the test assumptions, "
        "not proof that engagement changes churn risk. Multiple testing and "
        "confounding should be considered."
    )


def show_statistics(data: pd.DataFrame, results: dict[str, Any]) -> None:
    heading("Statistical Analysis", "Model metrics and engagement association tests.")
    st.subheader("Test-set model metrics")
    metrics = pd.DataFrame(results["metrics"]).T.reset_index(names="Model")
    fig = px.bar(
        metrics.melt(id_vars="Model", var_name="Metric", value_name="Score"),
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        range_y=[0, 1],
    )
    st.plotly_chart(fig, use_container_width=True)
    tests = []
    for column in ("IsActiveMember", "NumOfProducts"):
        if column in data:
            result = association_test(data.dropna(subset=[column]), column)
            tests.append({"Factor": column, **result})
    if tests:
        st.subheader("Chi-square tests of independence")
        st.dataframe(
            pd.DataFrame(tests).style.format(
                {"chi2": "{:.3f}", "p": "{:.4g}", "cramers_v": "{:.3f}"}
            ),
            hide_index=True,
            use_container_width=True,
        )
    st.markdown(
        f"**Evaluation split:** {results['train_size']:,} training / "
        f"{results['test_size']:,} testing records (stratified, random state "
        f"{RANDOM_STATE})."
    )


def show_findings(data: pd.DataFrame, results: dict[str, Any]) -> None:
    heading("Research Findings and Limitations")
    metric_frame = pd.DataFrame(results["metrics"]).T
    winner = metric_frame["F1 Score"].idxmax()
    engagement_findings = []
    for column, label in (
        ("IsActiveMember", "Active-member status"),
        ("NumOfProducts", "Number of products"),
    ):
        if column in data:
            test = association_test(data.dropna(subset=[column]), column)
            outcome = (
                "statistically significant association"
                if test["p"] < 0.05
                else "no statistically significant association detected"
            )
            engagement_findings.append(
                f"- **{label}:** {outcome} "
                f"(χ²={test['chi2']:.2f}, p={test['p']:.3g}, "
                f"Cramér's V={test['cramers_v']:.3f})."
            )
    engagement_text = (
        "\n".join(engagement_findings)
        if engagement_findings
        else "- Engagement indicators are unavailable in this dataset."
    )
    st.markdown(
        f"- **Classification:** {winner} has the highest test-set F1 score "
        f"({metric_frame.loc[winner, 'F1 Score']:.3f}) among the three evaluated "
        "models. The experiment dashboard reports precision, recall and ROC-AUC "
        "to make the trade-offs visible.\n"
        f"{engagement_text}\n"
        "These are unadjusted observational associations, not causal estimates."
    )
    st.subheader("Limitations")
    st.markdown(
        "- The Kaggle dataset is a single, historical, anonymized dataset; its "
        "sample may not represent other banks, periods, or customer populations.\n"
        "- A random holdout estimates performance on a similar distribution; it "
        "does not test future-period deployment or concept drift.\n"
        "- Class weighting and a default 0.5 probability threshold influence "
        "precision/recall. No business costs or intervention capacity are specified.\n"
        "- Feature importance is predictive, not causal. Chi-square tests assess "
        "unadjusted associations and may be affected by confounding and multiple tests.\n"
        "- Results are meaningful only for a valid CSV with the expected binary "
        "`Exited` target; the app does not claim externally validated performance."
    )
    st.info(
        f"Analysis currently uses {len(data):,} cleaned records. Training and "
        f"testing sample sizes: {results['train_size']:,} / {results['test_size']:,}."
    )


def main() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 2rem; padding-bottom: 3rem;}
        [data-testid="stMetric"] {
            background: #f7f8fc; border: 1px solid #e8eaf2;
            padding: 1rem; border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    with st.sidebar:
        st.title("Churn Research")
        st.caption("Machine learning · customer engagement")
        uploaded = st.file_uploader("Upload a customer CSV", type=["csv"])
        if st.button("Load Kaggle dataset", use_container_width=True):
            try:
                st.session_state["source_data"] = download_dataset()
                st.session_state["source_label"] = "Kaggle"
            except (requests.RequestException, ValueError, zipfile.BadZipFile) as error:
                st.error(
                    "Could not download the Kaggle dataset. Kaggle may require "
                    f"authentication; upload the CSV instead. Details: {error}"
                )
        if uploaded is not None:
            try:
                st.session_state["source_data"] = pd.read_csv(uploaded)
                st.session_state["source_label"] = uploaded.name
            except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
                st.error(f"Could not read the uploaded CSV: {error}")
        data = st.session_state.get("source_data")
        if data is None:
            st.warning("Load the Kaggle dataset or upload its CSV to begin.")
            st.markdown(f"[Open dataset source]({DATASET_PAGE})")
            return
        st.caption(f"Loaded: {st.session_state.get('source_label', 'CSV')}")
        pages = [
            "Research Overview",
            "Dataset Explorer",
            "Experiment 1: Churn Classification",
            "Experiment 2: Engagement & Risk",
            "Model Performance",
            "Statistical Analysis",
            "Findings & Limitations",
        ]
        page = st.radio("Navigate", pages, label_visibility="collapsed")

    try:
        clean, report = prepare_data(data)
        if clean["Exited"].nunique() != 2 or clean["Exited"].value_counts().min() < 2:
            raise ValueError(
                "At least two examples of each Exited class are required for "
                "a stratified train/test split."
            )
        if page == "Research Overview":
            show_overview(clean, report)
        elif page == "Dataset Explorer":
            show_dataset(data, report)
        else:
            results = train_models(data)
            if page == "Experiment 1: Churn Classification":
                show_experiment_one(clean, results)
            elif page == "Experiment 2: Engagement & Risk":
                show_engagement(clean)
            elif page == "Model Performance":
                show_experiment_one(clean, results)
            elif page == "Statistical Analysis":
                show_statistics(clean, results)
            else:
                show_findings(clean, results)
            if page in {"Experiment 1: Churn Classification", "Model Performance"}:
                st.caption(
                    f"Split sizes — train: {results['train_size']:,}; "
                    f"test: {results['test_size']:,}."
                )
    except (ValueError, KeyError) as error:
        st.error(f"Unable to analyze this dataset: {error}")


if __name__ == "__main__":
    main()
