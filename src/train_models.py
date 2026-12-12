"""Model training, cross-validation, evaluation, and artifact persistence."""

import json
from typing import Dict, Any, Tuple
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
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
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    BEST_MODEL_PATH,
    CV_FOLDS,
    FEATURE_ENGINEERED_DATA_PATH,
    FIGURES_DIR,
    MODEL_COMPARISON_CSV,
    MODEL_COMPARISON_MD,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    RISK_HIGH_THRESHOLD,
    RISK_LOW_THRESHOLD,
    TEST_SIZE,
)
from src.data_loader import load_raw_data
from src.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_preprocessor,
    get_feature_target_split,
    run_preprocessing_pipeline,
)


def get_candidate_models(scale_pos_weight: float) -> Dict[str, Any]:
    """Return dictionary of classification models configured to prioritize churn recall."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
    }


def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Compute test-set classification metrics, probabilities, and confusion matrix."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": float(accuracy_score(y_test, y_pred)),
        "Precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "F1-Score": float(f1_score(y_test, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_test, y_prob)),
    }
    cm = confusion_matrix(y_test, y_pred)
    return metrics, y_prob, cm


def _plot_roc_curves(roc_data: Dict[str, Tuple[np.ndarray, np.ndarray, float]]) -> None:
    """Save combined ROC curve comparison plot."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 6))
    for name, (fpr, tpr, auc_val) in roc_data.items():
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random Baseline (AUC = 0.5000)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("ROC Curve Comparison Across Models")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "roc_curves_comparison.png", dpi=150)
    plt.close()


def _plot_confusion_matrices(cms: Dict[str, np.ndarray]) -> None:
    """Save 2x2 grid of confusion matrices for all models."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    axes = axes.flatten()
    for idx, (name, cm) in enumerate(cms.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=axes[idx],
            xticklabels=["No Churn", "Churn"],
            yticklabels=["No Churn", "Churn"],
        )
        axes[idx].set_title(f"{name} Confusion Matrix")
        axes[idx].set_xlabel("Predicted")
        axes[idx].set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=150)
    plt.close()


def _plot_feature_importance(best_pipeline: Pipeline, top_n: int = 15) -> None:
    """Extract and plot top feature importances from the best trained pipeline."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    preprocessor = best_pipeline.named_steps["preprocessor"]
    classifier = best_pipeline.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()
    feature_names = [name.replace("num__", "").replace("cat__", "") for name in feature_names]

    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        importances = np.abs(classifier.coef_[0])
    else:
        return

    imp_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(top_n)
    )

    plt.figure(figsize=(9, 6))
    sns.barplot(data=imp_df, x="Importance", y="Feature", hue="Feature", legend=False, palette="viridis")
    plt.title(f"Top {top_n} Churn Drivers (Best Model Feature Importance)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=150)
    plt.close()


def _write_markdown_report(results_df: pd.DataFrame, best_model_name: str) -> None:
    """Write a human-readable Markdown model comparison report."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table_lines = [
        "| Model | CV ROC-AUC | CV Recall | Accuracy | Precision | Recall | F1-Score | ROC-AUC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, row in results_df.iterrows():
        table_lines.append(
            f"| {row['Model']} | {row['CV_ROC_AUC']:.4f} | {row['CV_Recall']:.4f} | "
            f"{row['Accuracy']:.4f} | {row['Precision']:.4f} | {row['Recall']:.4f} | "
            f"{row['F1-Score']:.4f} | {row['ROC-AUC']:.4f} |"
        )

    best_row = results_df.loc[results_df["Model"] == best_model_name].iloc[0]
    md_content = (
        "# Model Comparison and Evaluation Report\n\n"
        "## Evaluation Strategy\n"
        "- **Train/Test Split**: 80% / 20% stratified split (`random_state=42`).\n"
        "- **Cross-Validation**: 5-fold Stratified K-Fold on the training set only (no data leakage).\n"
        "- **Class Imbalance Handling**: Balanced class weights (`class_weight='balanced'` / `scale_pos_weight`) "
        "to prioritize identifying customers likely to churn (Recall & ROC-AUC) rather than optimizing raw accuracy alone.\n\n"
        "## Model Performance Comparison\n\n"
        + "\n".join(table_lines)
        + "\n\n"
        f"## Selected Best Model: **{best_model_name}**\n"
        f"- **Test ROC-AUC**: `{best_row['ROC-AUC']:.4f}`\n"
        f"- **Test Recall**: `{best_row['Recall']:.4f}`\n"
        f"- **Test F1-Score**: `{best_row['F1-Score']:.4f}`\n"
        f"- **Test Precision**: `{best_row['Precision']:.4f}`\n"
        f"- **Test Accuracy**: `{best_row['Accuracy']:.4f}`\n\n"
        "## Visualizations\n"
        "- `reports/figures/roc_curves_comparison.png`\n"
        "- `reports/figures/confusion_matrices.png`\n"
        "- `reports/figures/feature_importance.png`\n"
    )
    MODEL_COMPARISON_MD.write_text(md_content, encoding="utf-8")


def train_and_evaluate() -> pd.DataFrame:
    """Train all candidate models, evaluate them, save reports and the best model."""
    if FEATURE_ENGINEERED_DATA_PATH.exists():
        df = pd.read_csv(FEATURE_ENGINEERED_DATA_PATH)
    else:
        _, df = run_preprocessing_pipeline(load_raw_data(), save=True)

    X, y = get_feature_target_split(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    candidates = get_candidate_models(scale_pos_weight=scale_pos_weight)

    results = []
    roc_data = {}
    cms = {}
    trained_pipelines = {}

    for name, clf in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", clf),
            ]
        )

        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "recall": "recall"},
            n_jobs=1,
        )

        pipeline.fit(X_train, y_train)
        metrics, y_prob, cm = evaluate_model(pipeline, X_test, y_test)
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        roc_data[name] = (fpr, tpr, metrics["ROC-AUC"])
        cms[name] = cm
        trained_pipelines[name] = pipeline

        results.append(
            {
                "Model": name,
                "CV_ROC_AUC": float(np.mean(cv_scores["test_roc_auc"])),
                "CV_Recall": float(np.mean(cv_scores["test_recall"])),
                **metrics,
            }
        )

    results_df = pd.DataFrame(results).sort_values(
        by=["ROC-AUC", "Recall"], ascending=False
    ).reset_index(drop=True)

    best_model_name = str(results_df.iloc[0]["Model"])
    best_pipeline = trained_pipelines[best_model_name]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_pipeline, BEST_MODEL_PATH)
    results_df.to_csv(MODEL_COMPARISON_CSV, index=False)

    _plot_roc_curves(roc_data)
    _plot_confusion_matrices(cms)
    _plot_feature_importance(best_pipeline)
    _write_markdown_report(results_df, best_model_name)

    metadata = {
        "best_model_name": best_model_name,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "risk_thresholds": {
            "low_max": RISK_LOW_THRESHOLD,
            "high_min": RISK_HIGH_THRESHOLD,
        },
        "test_metrics": results_df.iloc[0].to_dict(),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return results_df


if __name__ == "__main__":
    summary_df = train_and_evaluate()
    print(summary_df.to_string(index=False))
