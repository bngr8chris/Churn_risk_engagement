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
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
)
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
from sklearn.neighbors import KNeighborsClassifier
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
MODEL_NAMES = (
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "AdaBoost",
    "K-Nearest Neighbors",
    "Extra Trees",
)


# Dataset loading and outcome-preparation helpers.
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
    """Download and cache the published Kaggle dataset as a dataframe."""
    response = requests.get(DOWNLOAD_URL, timeout=30)
    response.raise_for_status()
    return _read_csv_payload(response.content)


def find_target(data: pd.DataFrame) -> str | None:
    """Find a likely binary outcome column by matching normalized target names."""
    target_names = {
        "exited",
        "churn",
        "churned",
        "churnstatus",
        "ischurned",
        "attrition",
        "attrited",
        "attritedcustomer",
        "target",
        "outcome",
    }
    return next(
        (
            column for column in data.columns
            if "".join(character for character in column.strip().lower() if character.isalnum())
            in target_names
        ),
        None,
    )


def _recognized_target_mapping(
    values: pd.Series,
) -> dict[Any, int] | None:
    """Return a churn-positive 1 / retained 0 mapping for familiar binary labels."""
    unique_values = values.dropna().unique().tolist()
    if len(unique_values) != 2:
        return None

    positive_labels = {"1", "true", "yes", "y", "churn", "churned", "exited", "attrited", "left"}
    negative_labels = {"0", "false", "no", "n", "retained", "stayed", "active", "not churned"}
    labels = [str(value).strip().lower() for value in unique_values]
    if labels[0] in positive_labels and labels[1] in negative_labels:
        return {unique_values[0]: 1, unique_values[1]: 0}
    if labels[1] in positive_labels and labels[0] in negative_labels:
        return {unique_values[0]: 0, unique_values[1]: 1}
    return None


def prepare_data(
    data: pd.DataFrame,
    target_column: str | None = None,
    positive_value: Any = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean rows, normalize the target to ``Exited``, and separate predictors.

    The returned report contains the cleaned frame, feature matrix and labels,
    plus row/missing/duplicate counts used by the Dataset Explorer.
    """
    target = target_column or find_target(data)
    if target is None:
        raise ValueError(
            "Choose the column that identifies churn or retention as the outcome."
        )
    if target not in data.columns:
        raise ValueError(f"The selected target column '{target}' is not in the dataset.")

    original_rows, original_columns = data.shape
    missing_by_column = data.isna().sum()
    missing_total = int(missing_by_column.sum())
    duplicate_count = int(data.duplicated().sum())
    clean = data.drop_duplicates().copy()
    target_missing = int(clean[target].isna().sum())
    clean = clean.dropna(subset=[target]).copy()

    mapping = _recognized_target_mapping(clean[target])
    if mapping is None and positive_value is None:
        raise ValueError(
            f"Target '{target}' must have two values. Choose which value means "
            "churn in the sidebar."
        )
    if mapping is None:
        unique_values = clean[target].dropna().unique().tolist()
        if positive_value not in unique_values:
            raise ValueError("The selected positive target value is not present in the data.")
        clean[target] = clean[target].eq(positive_value).astype(int)
    else:
        clean[target] = clean[target].map(mapping).astype(int)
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


# Model preprocessing and shared train/test evaluation.
def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Create imputation/scaling for numeric features and encoding for categories."""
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


@st.cache_resource(show_spinner="Training and evaluating the six models…")
def train_models(data: pd.DataFrame) -> dict[str, Any]:
    """Train six classifiers on one stratified split and return predictions/scores.

    Each preprocessing step is fitted inside its model pipeline on training data.
    The result mapping keeps the same test labels for every model so their metrics
    and probability-based comparisons are directly comparable.
    """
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
        "AdaBoost": AdaBoostClassifier(
            n_estimators=100,
            learning_rate=0.5,
            random_state=RANDOM_STATE,
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=min(5, len(X_train)),
            weights="uniform",
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesClassifier(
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


def feature_importance(pipeline: Pipeline) -> pd.DataFrame | None:
    """Return the top 15 logistic coefficients/tree importances, or ``None`` if unsupported."""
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
    elif hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
        output = pd.DataFrame({"Feature": names, "Importance": values})
    else:
        return None
    return output.sort_values("Importance", ascending=False).head(15)


def association_test(data: pd.DataFrame, factor: str) -> dict[str, float]:
    """Measure target association with a categorical factor using chi-square and Cramér's V."""
    table = pd.crosstab(data[factor], data["Exited"])
    chi2, p_value, _, _ = chi2_contingency(table)
    n = table.to_numpy().sum()
    denominator = n * min(table.shape[0] - 1, table.shape[1] - 1)
    cramer_v = (chi2 / denominator) ** 0.5 if denominator else 0.0
    return {"chi2": float(chi2), "p": float(p_value), "cramers_v": cramer_v}


def percent(value: float) -> str:
    """Format a fractional value as a percentage for KPI cards."""
    return f"{value:.1%}"


def heading(title: str, subtitle: str | None = None) -> None:
    """Render a consistent title and optional subtitle for a page section."""
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def show_dataset(data: pd.DataFrame, report: dict[str, Any]) -> None:
    """Show source-data quality, preprocessing details, schema, preview, and a numeric histogram."""
    heading("Dataset Explorer", "Inspect the loaded source data and preprocessing audit.")
    st.markdown(
        f"**Source:** [Kaggle — Bank Customer Churn Prediction]({DATASET_PAGE})  \n"
        "The app attempts a direct download; use the CSV upload in the sidebar if "
        "Kaggle restricts access."
    )
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Original rows", f"{report['original_rows']:,}")
    with col1:
        with st.popover("About row count"):
            st.write(
                f"The upload contains {report['original_rows']:,} records before "
                "duplicates and missing targets are removed."
            )
    col2.metric("Original columns", report["original_columns"])
    with col2:
        with st.popover("About columns"):
            st.write(
                f"The source has {report['original_columns']} fields. "
                f"{len(report['excluded'])} are excluded from model predictors "
                "because they are identifiers or the target."
            )
    col3.metric("Missing cells", f"{report['missing_total']:,}")
    with col3:
        with st.popover("About missing values"):
            st.write(
                "This is the count of blank cells in the original uploaded data. "
                "Training pipelines median-impute numeric fields and mode-impute "
                "categorical fields."
            )
    col4.metric("Exact duplicate rows", f"{report['duplicates']:,}")
    with col4:
        with st.popover("About duplicates"):
            st.write(
                f"{report['duplicates']:,} completely repeated rows were removed "
                "before the cleaned dataset was analyzed."
            )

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
    """Summarize research objectives, customer KPIs, and the churn/retention split."""
    heading(
        "Predicting Bank Customer Churn Using Machine Learning and Customer Engagement Analysis",
        "A reproducible, data-driven investigation of customer attrition and engagement.",
    )
    st.markdown("### Research objectives")
    objectives = [
        "Determine whether customer demographics and banking characteristics can predict attrition.",
        "Compare six supervised machine-learning classification models.",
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
    """Compare classifier scores and show selected-model diagnostics and feature context."""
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
    st.subheader("Additional model comparison tabs")
    extra_model_tabs = st.tabs(["AdaBoost", "K-Nearest Neighbors", "Extra Trees"])
    with extra_model_tabs[0]:
        st.markdown(
            "AdaBoost combines sequential weak learners, giving more weight to "
            "examples that earlier learners misclassified."
        )
        st.latex(
            r"F_M(x)=\sum_{m=1}^{M}\alpha_m h_m(x),\qquad "
            r"\alpha_m=\eta\left[\ln\left(\frac{1-\epsilon_m}{\epsilon_m}\right)"
            r"+\ln(K-1)\right]"
        )
        st.caption(
            "Here, εₘ is learner m's weighted classification error, η is the "
            "learning rate, and K is the number of classes."
        )
        st.metric(
            "Test F1 score", f"{metric_frame.loc['AdaBoost', 'F1 Score']:.3f}"
        )
    with extra_model_tabs[1]:
        st.markdown(
            "K-Nearest Neighbors assigns a class from the majority vote among "
            "the five closest training examples (or all examples for very small "
            "datasets)."
        )
        st.latex(
            r"\hat{y}(x)=\underset{c\in\{0,1\}}{\arg\max}"
            r"\sum_{i\in N_k(x)}\mathbf{1}(y_i=c)"
        )
        st.caption("Numeric features are scaled before distance calculations.")
        st.metric(
            "Test F1 score",
            f"{metric_frame.loc['K-Nearest Neighbors', 'F1 Score']:.3f}",
        )
    with extra_model_tabs[2]:
        st.markdown(
            "Extra Trees averages predictions from randomized decision trees "
            "to reduce reliance on any single tree."
        )
        st.latex(
            r"\hat{P}(y=c\mid x)=\frac{1}{T}\sum_{t=1}^{T}"
            r"\hat{P}_t(y=c\mid x)"
        )
        st.caption("Each tree uses randomized split thresholds and feature subsets.")
        st.metric(
            "Test F1 score",
            f"{metric_frame.loc['Extra Trees', 'F1 Score']:.3f}",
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
    if importance is None:
        st.info(
            "Feature importance is not available for K-Nearest Neighbors; "
            "the model compares distances to the training examples instead."
        )
    else:
        fig = px.bar(
            importance.sort_values("Importance"),
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale="Blues",
        )
        fig.update_layout(
            height=max(360, 26 * len(importance)), coloraxis_showscale=False
        )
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
            st.caption(
                "Tree-based importance is impurity-based and is not causal evidence."
            )


def show_model_results(results: dict[str, Any]) -> None:
    """Render an interactive comparison of already-trained churn classifiers.

    ``results`` is the mapping returned by :func:`train_models`. This view reads
    ``y_test`` as the common ground truth, ``probabilities`` as each model's
    estimated churn probabilities, and ``metrics`` for each model's ROC-AUC.
    It does not fit models again: Streamlit reruns this function when a user
    changes a control, reusing the cached test predictions and probabilities.

    The user can:
    - choose which classifiers appear in the comparison;
    - choose the metric used to rank those classifiers;
    - set the probability cutoff that converts churn probability into a class;
    - inspect one selected model's confusion matrix and the selected models'
      ROC curves.

    Accuracy, precision, recall, F1, and the confusion matrix use labels
    recalculated at the selected cutoff. ROC-AUC uses the full probability
    rankings, so it remains constant as the cutoff changes.
    """
    heading(
        "Results: Interactive Model Comparison",
        "Select models, compare test-set metrics, and adjust the churn decision threshold.",
    )
    st.markdown(
        "All scores use the same held-out test set. Changing the threshold updates "
        "the predicted churn labels, so accuracy, precision, recall, and F1 may change."
    )
    selected_models = st.multiselect(
        "Models to compare",
        MODEL_NAMES,
        default=list(MODEL_NAMES),
        key="results_models",
    )
    # Do not build a comparison table or rank a winner when the model list is empty.
    if not selected_models:
        st.warning("Select at least one model to display results.")
        return

    metric_names = ("Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC")
    selected_metric = st.selectbox(
        "Rank models by",
        metric_names,
        index=metric_names.index("F1 Score"),
        key="results_metric",
    )
    threshold = st.slider(
        "Churn probability threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
        key="results_threshold",
        help="Customers at or above this probability are classified as likely to churn.",
    )
    st.latex(
        r"\hat{y}_i=\begin{cases}1 & \text{if } \hat{P}(Exited_i=1)\geq\tau\\"
        r"0 & \text{otherwise}\end{cases}"
    )
    y_true = results["y_test"]
    comparison: dict[str, dict[str, float]] = {}
    predictions: dict[str, Any] = {}
    for model_name in selected_models:
        # Apply the user's cutoff to probabilities so all models use the same
        # decision rule, even if an estimator's built-in predict threshold differs.
        prediction = (results["probabilities"][model_name] >= threshold).astype(int)
        predictions[model_name] = prediction
        comparison[model_name] = {
            "Accuracy": accuracy_score(y_true, prediction),
            "Precision": precision_score(y_true, prediction, zero_division=0),
            "Recall": recall_score(y_true, prediction, zero_division=0),
            "F1 Score": f1_score(y_true, prediction, zero_division=0),
            # AUC evaluates probability ranking over all possible cutoffs.
            "ROC-AUC": results["metrics"][model_name]["ROC-AUC"],
        }

    metric_frame = pd.DataFrame(comparison).T
    # Every listed metric is higher-is-better, so the selected column can be ranked directly.
    best_model = metric_frame[selected_metric].idxmax()
    st.success(
        f"Best selected model by {selected_metric}: **{best_model}** "
        f"({metric_frame.loc[best_model, selected_metric]:.3f})."
    )
    left, right = st.columns(2)
    with left:
        st.subheader("Test-set score comparison")
        fig = px.bar(
            metric_frame.reset_index(names="Model"),
            x="Model",
            y=selected_metric,
            color="Model",
            range_y=[0, 1],
            labels={selected_metric: selected_metric},
        )
        fig.update_layout(showlegend=False, height=350, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Detailed test-set results")
        st.dataframe(
            metric_frame.style.format("{:.3f}").highlight_max(
                subset=list(metric_frame.columns), color="#d9f2e6"
            ),
            use_container_width=True,
        )

    st.subheader("Inspect test predictions")
    inspected_model = st.selectbox(
        "Model diagnostics",
        selected_models,
        key="results_inspect_model",
    )
    diagnostic_left, diagnostic_right = st.columns(2)
    with diagnostic_left:
        st.markdown("**Confusion matrix at the selected threshold**")
        # The matrix uses the same thresholded labels used in the score table.
        matrix = confusion_matrix(
            y_true, predictions[inspected_model], labels=[0, 1]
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
    with diagnostic_right:
        st.markdown("**ROC curves (threshold independent)**")
        fig = go.Figure()
        for model_name in selected_models:
            # roc_curve sweeps across probability cutoffs; the slider only changes
            # the single operating point used for the confusion matrix and other scores.
            false_positive_rate, true_positive_rate, _ = roc_curve(
                y_true, results["probabilities"][model_name]
            )
            fig.add_trace(
                go.Scatter(
                    x=false_positive_rate,
                    y=true_positive_rate,
                    mode="lines",
                    name=model_name,
                )
            )
        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Chance",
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

    with st.expander("Metric formulas"):
        st.latex(r"\text{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN}")
        st.latex(r"\text{Precision}=\frac{TP}{TP+FP}")
        st.latex(r"\text{Recall}=\frac{TP}{TP+FN}")
        st.latex(r"\text{F1}=2\cdot\frac{\text{Precision}\cdot\text{Recall}}"
                 r"{\text{Precision}+\text{Recall}}")
        st.caption(
            "ROC-AUC is the area under the ROC curve and does not change with the "
            "selected classification threshold."
        )


def show_engagement(data: pd.DataFrame) -> None:
    """Compare churn across available activity/product indicators and test associations."""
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


def show_model_churn_comparison(results: dict[str, Any]) -> None:
    """Compare each model's predicted churn share with the held-out actual rate."""
    heading(
        "Experiment 3: Model Churn Percentage Comparison",
        "Compare the share of test customers each classifier predicts will churn.",
    )
    st.markdown(
        "All models are evaluated on the same held-out customers. The predicted "
        "churn percentage is the share of those customers whose estimated churn "
        "probability meets the selected threshold; the actual test-set percentage "
        "is shown as a reference."
    )
    threshold = st.slider(
        "Churn probability threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
        key="experiment_three_threshold",
        help="A customer is predicted to churn when a model's probability meets or exceeds this value.",
    )
    actual_rate = float(results["y_test"].mean())
    summary_rows = []
    for model_name in MODEL_NAMES:
        predicted_churn = results["probabilities"][model_name] >= threshold
        summary_rows.append(
            {
                "Model": model_name,
                "Predicted churn count": int(predicted_churn.sum()),
                "Predicted churn percentage": float(predicted_churn.mean()),
                "Actual test-set churn percentage": actual_rate,
            }
        )
    summary = pd.DataFrame(summary_rows)

    fig = px.bar(
        summary,
        x="Model",
        y="Predicted churn percentage",
        color="Model",
        range_y=[0, 1],
        labels={"Predicted churn percentage": "Customers predicted to churn"},
        hover_data={
            "Predicted churn count": True,
            "Predicted churn percentage": ":.1%",
            "Actual test-set churn percentage": ":.1%",
        },
    )
    fig.add_hline(
        y=actual_rate,
        line_dash="dash",
        line_color="#333",
        annotation_text=f"Actual test-set churn: {actual_rate:.1%}",
        annotation_position="top left",
    )
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(showlegend=False, height=420, margin=dict(t=40, b=20))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        summary.style.format(
            {
                "Predicted churn percentage": "{:.1%}",
                "Actual test-set churn percentage": "{:.1%}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "A model's predicted churn percentage is not its accuracy or a causal "
        "estimate. It depends on the selected threshold and the class balance "
        "of this test set."
    )


def show_statistics(data: pd.DataFrame, results: dict[str, Any]) -> None:
    """Show model-score overview and chi-square tests for supported engagement factors."""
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


def show_data_comparison(data: pd.DataFrame) -> None:
    """Let users compare churn counts/rates across one or two chosen data dimensions.

    Numeric dimensions with enough distinct values are quantile-binned for
    readability. The page shows a chart, group summary table, formulas, and
    interpretation guidance for the selected comparison.
    """
    heading(
        "Data Breakdown & Formula Analysis",
        "Build multiple comparisons, review formulas, and connect patterns across variables.",
    )

    excluded = {"Exited"}
    breakdown_columns = [
        column for column in data.columns
        if column not in excluded
        and not column.strip().lower() in ID_COLUMNS
    ]
    if not breakdown_columns:
        st.warning("No usable breakdown columns remain after excluding identifiers.")
        return

    st.subheader("Comparison setup")
    primary = st.selectbox(
        "Primary breakdown",
        breakdown_columns,
        key="comparison_primary",
    )
    numeric_columns = data.select_dtypes(include="number").columns.tolist()
    numeric_columns = [column for column in numeric_columns if column in breakdown_columns]
    available_secondary = ["None"] + [
        column for column in breakdown_columns if column != primary
    ]
    secondary = st.selectbox(
        "Compare across a second variable",
        available_secondary,
        key="comparison_secondary",
    )
    metric = st.selectbox(
        "Display metric",
        ("Churn rate", "Churned customers", "Retained customers", "Customer count"),
        key="comparison_metric",
    )

    # Quantile bins keep high-cardinality numeric breakdowns readable.
    def prepare_group(column: str) -> pd.Series:
        values = data[column]
        if column in numeric_columns:
            non_missing = values.dropna()
            if len(non_missing) >= 5 and non_missing.nunique() >= 5:
                try:
                    return pd.qcut(values, q=5, duplicates="drop").astype(str)
                except ValueError:
                    return values.astype(str)
        return values.astype(str)

    frame = pd.DataFrame({
        "Exited": data["Exited"],
        "Primary": prepare_group(primary),
    })
    if secondary != "None":
        frame["Secondary"] = prepare_group(secondary)

    frame = frame.dropna()
    grouped_columns = ["Primary"] + (["Secondary"] if secondary != "None" else [])
    # Aggregate class counts first, then derive each group's churn and retention rates.
    summary = (
        frame.groupby(grouped_columns, observed=True, dropna=False)["Exited"]
        .agg(
            customers="size",
            churned="sum",
            retained=lambda values: int((values == 0).sum()),
        )
        .reset_index()
    )
    summary["churn_rate"] = summary["churned"] / summary["customers"]
    summary["retained_rate"] = summary["retained"] / summary["customers"]

    metric_column = {
        "Churn rate": "churn_rate",
        "Churned customers": "churned",
        "Retained customers": "retained",
        "Customer count": "customers",
    }[metric]

    st.subheader("Comparison chart")
    if secondary != "None":
        fig = px.bar(
            summary,
            x="Primary",
            y=metric_column,
            color="Secondary",
            barmode="group",
            hover_data=["customers", "churned", "retained", "churn_rate"],
            labels={
                "Primary": primary,
                "Secondary": secondary,
                "churn_rate": "Churn rate",
                "churned": "Churned customers",
                "retained": "Retained customers",
                "customers": "Customer count",
            },
        )
    else:
        fig = px.bar(
            summary,
            x="Primary",
            y=metric_column,
            hover_data=["customers", "churned", "retained", "churn_rate"],
            labels={
                "Primary": primary,
                "churn_rate": "Churn rate",
                "churned": "Churned customers",
                "retained": "Retained customers",
                "customers": "Customer count",
            },
            color=metric_column,
            color_continuous_scale="OrRd",
        )
    if metric == "Churn rate":
        fig.update_yaxes(tickformat=".0%")
    fig.update_layout(height=430, margin=dict(t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Breakdown table")
    display = summary.rename(columns={
        "Primary": primary,
        "Secondary": secondary,
        "customers": "Customer count",
        "churned": "Churned",
        "retained": "Retained",
        "churn_rate": "Churn rate",
        "retained_rate": "Retained rate",
    })
    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Formula and interpretation")
    with st.popover("What does each formula mean?", use_container_width=True):
        st.markdown(
            "- **Churn rate** = churned customers / total customers in each group.\n"
            "- **Retained rate** = retained customers / total customers in each group.\n"
            "- Numeric variables are split into up to five quantile bands for readable comparison.\n"
            "- Compare rates and counts together; a high rate in a very small group "
            "may not represent a strong or reliable pattern."
        )
    with st.expander("Formula review for the current breakdown"):
        st.latex(r"\text{Churn Rate}_{g} = "
                 r"\frac{\sum_{i \in g} \mathbf{1}(Exited_i=1)}{|g|}")
        st.latex(r"\text{Retained Rate}_{g} = "
                 r"\frac{|g|-\sum_{i \in g} \mathbf{1}(Exited_i=1)}{|g|}")
        st.caption(
            f"Current dimensions: {primary}"
            + (f" crossed with {secondary}" if secondary != "None" else "")
            + f". Displayed metric: {metric}."
        )


def show_findings(data: pd.DataFrame, results: dict[str, Any]) -> None:
    """Summarize the best-F1 model, available engagement tests, and study limitations."""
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
        f"({metric_frame.loc[winner, 'F1 Score']:.3f}) among the six evaluated "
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
    """Build the Streamlit sidebar, validate the selected data, and route page views."""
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
    # Sidebar: accept a CSV or download, then let users confirm the binary target.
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
        candidate_targets = [
            column for column in data.columns
            if column.strip().lower() not in ID_COLUMNS
            and data[column].dropna().nunique() == 2
        ]
        detected_target = find_target(data)
        target_options = ["— Select outcome column —", *candidate_targets]
        selected_target = st.selectbox(
            "Outcome column",
            target_options,
            index=(
                target_options.index(detected_target)
                if detected_target in target_options
                else 0
            ),
            help="Choose the field that indicates whether a customer churned or stayed.",
        )
        target_column = (
            selected_target
            if selected_target != "— Select outcome column —"
            else None
        )
        positive_value = None
        if target_column is not None and _recognized_target_mapping(data[target_column]) is None:
            target_values = data[target_column].dropna().unique().tolist()
            positive_value = st.selectbox(
                "Which value means churn?",
                target_values,
                format_func=str,
                help="The selected value is treated as churned; the other value is treated as retained.",
            )
        with st.popover("Upload facts", use_container_width=True):
            st.write(f"**Rows:** {len(data):,}")
            st.write(f"**Columns:** {len(data.columns):,}")
            st.write(f"**Missing cells:** {int(data.isna().sum().sum()):,}")
            st.write(f"**Duplicate rows:** {int(data.duplicated().sum()):,}")
            if target_column is None:
                st.warning("Select a two-value outcome column in the sidebar.")
            else:
                target_mapping = _recognized_target_mapping(data[target_column])
                if target_mapping is not None:
                    churned = int(data[target_column].map(target_mapping).fillna(0).sum())
                else:
                    churned = int(data[target_column].eq(positive_value).sum())
                st.write(f"**Outcome field:** {target_column}")
                st.write(f"**Churned records:** {churned:,}")
        # Each radio option routes to one page renderer below.
        pages = [
            "Research Overview",
            "Dataset Explorer",
            "Data Breakdown & Formula Analysis",
            "Experiment 1: Churn Classification",
            "Experiment 2: Engagement & Risk",
            "Experiment 3: Model Churn Percentage Comparison",
            "Results",
            "Statistical Analysis",
            "Findings & Limitations",
        ]
        page = st.radio("Navigate", pages, label_visibility="collapsed")

    # Do not run analysis until a usable binary outcome has been selected.
    if target_column is None:
        st.warning(
            "Unable to analyze this dataset until you select a two-value outcome "
            "column. Choose the field representing churn or retention in the sidebar."
        )
        if not candidate_targets:
            st.info(
                "No columns with exactly two non-missing values were found. "
                "Check that the uploaded CSV contains an outcome field."
            )
        return

    # Normalize the target once, then render the requested feature page.
    try:
        clean, report = prepare_data(
            data,
            target_column=target_column,
            positive_value=positive_value,
        )
        if clean["Exited"].nunique() != 2 or clean["Exited"].value_counts().min() < 2:
            raise ValueError(
                "At least two examples of each Exited class are required for "
                "a stratified train/test split."
            )
        if page == "Research Overview":
            show_overview(clean, report)
        elif page == "Dataset Explorer":
            show_dataset(data, report)
        elif page == "Data Breakdown & Formula Analysis":
            show_data_comparison(clean)
        else:
            results = train_models(clean)
            if page == "Experiment 1: Churn Classification":
                show_experiment_one(clean, results)
            elif page == "Experiment 2: Engagement & Risk":
                show_engagement(clean)
            elif page == "Experiment 3: Model Churn Percentage Comparison":
                show_model_churn_comparison(results)
            elif page == "Results":
                show_model_results(results)
            elif page == "Statistical Analysis":
                show_statistics(clean, results)
            else:
                show_findings(clean, results)
            if page in {"Experiment 1: Churn Classification", "Results"}:
                st.caption(
                    f"Split sizes — train: {results['train_size']:,}; "
                    f"test: {results['test_size']:,}."
                )
    except (ValueError, KeyError) as error:
        st.error(f"Unable to analyze this dataset: {error}")


if __name__ == "__main__":
    main()
