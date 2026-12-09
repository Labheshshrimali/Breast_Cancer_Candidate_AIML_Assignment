"""Explore data, compare classifiers, and evaluate one final model."""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
RANDOM_STATE = 42
CLASS_NAMES = {0: "malignant", 1: "benign"}


def save_json(path, content):
    with path.open("w", encoding="utf-8") as file:
        json.dump(content, file, indent=2, allow_nan=False)


def markdown_table(frame):
    headers = [str(column) for column in frame.columns]
    rows = [[str(value) for value in row] for row in frame.itertuples(index=False, name=None)]
    return "\n".join(
        ["| " + " | ".join(headers) + " |",
         "| " + " | ".join("---" for _ in headers) + " |"]
        + ["| " + " | ".join(row) + " |" for row in rows]
    )


def write_report(data):
    cv_table = markdown_table(pd.DataFrame(data["cv_results"]))
    threshold_table = markdown_table(pd.DataFrame(data["threshold_analysis"]))
    test = data["test_metrics"]
    obs = data["observations"]
    mistakes = data["misclassified_samples"]
    mistake_text = "\n".join(
        "- Dataset index {index}: true {true_name} (label {true_label}), predicted "
        "{predicted_name} (label {predicted_label}); P(malignant)={p_malignant:.4f}, "
        "P(benign)={p_benign:.4f}. {hypothesis}".format(**row)
        for row in mistakes
    ) or "- No test samples were misclassified."
    report = f"""# Breast Cancer Classification Report

## Data exploration

The scikit-learn dataset contains {data['dataset']['samples']} rows and
{data['dataset']['features']} numeric features. Labels are 0 = malignant and
1 = benign. There are {data['dataset']['missing_values']} missing feature values
and {data['dataset']['duplicate_rows']} duplicate full rows. No rows were removed:
there are no duplicates to handle.

Five features were selected by descending absolute Pearson correlation with the
binary target using training data only (a data-driven univariate ranking):
{', '.join(data['informative_features'])}.

Observations computed from the training split only:

1. {obs[0]}
2. {obs[1]}

## Cross-validation model comparison

All means and standard deviations below are from 5-fold stratified CV on the
training split only. The custom malignant recall treats label 0 as the positive
class. For the standard precision/recall/F1 scorers, scikit-learn's binary
positive class is label 1 (benign).

{cv_table}

This is a screening-style exercise: select by CV malignant recall first, then
F1, then ROC-AUC; on ties, prefer the simpler/more interpretable model. Accuracy
alone is not the selection objective. The selected model is **{data['selected_model']}**.

## Held-out test results (single final evaluation)

The held-out test set was not used for model selection, tuning, or threshold
selection. Final classifier: **{data['selected_model']}**.

- Accuracy: {test['accuracy']:.4f}
- Precision (benign, label 1): {test['precision_benign']:.4f}
- Recall (benign, label 1): {test['recall_benign']:.4f}
- F1 (benign, label 1): {test['f1_benign']:.4f}
- Malignant recall: {test['malignant_recall']:.4f} =
  {test['malignant_true_positives']} / ({test['malignant_true_positives']} + {test['malignant_false_negatives']})
- Malignant cases predicted benign (false negatives for malignant): {test['malignant_false_negatives']}
- Benign cases predicted malignant: {test['benign_false_alarms']}
- ROC-AUC using P(benign), label 1: {test['roc_auc_benign']:.4f}

Classification report (target order: malignant, benign):

```text
{data['classification_report']}
```

Confusion matrix uses actual rows and predicted columns in order
`[malignant, benign]`. Its malignant row shows true malignant predictions first,
then missed malignant cases.

High overall accuracy can still be unsafe for clinical screening: the larger
benign class can contribute many correct predictions and mask a small number of
missed cancers. The costs are asymmetric—predicting a malignant case as benign
can delay follow-up—so malignant recall and the confusion matrix must be
reviewed alongside accuracy. This educational dataset and model are not
clinically validated.

## Out-of-fold threshold trade-off (training data only)

P(malignant) is probability column 0 because fitted classifiers have classes
`[0, 1]`. An observation is called malignant when its out-of-fold P(malignant)
is at least the displayed threshold. This table uses only training-set OOF
predictions; no test labels or probabilities informed threshold selection.

{threshold_table}

### Special reasoning question

Yes. Lowering the malignant-probability threshold (or increasing the malignant
class weight) can increase malignant recall, but it also classifies more benign
cases as malignant, creating more benign false alarms and potentially lowering
precision. For example, at
threshold {data['threshold_comparison']['high_threshold']:.2f}, training OOF
malignant recall was {data['threshold_comparison']['high_recall']:.4f} with
{data['threshold_comparison']['high_false_alarms']} benign false alarms; at
threshold {data['threshold_comparison']['low_threshold']:.2f}, recall was
{data['threshold_comparison']['low_recall']:.4f} with
{data['threshold_comparison']['low_false_alarms']} benign false alarms.
Operational monitoring should track malignant recall and benign false-positive
rate/precision over time, review a confusion matrix per period, check probability
calibration and input-feature drift, route borderline probabilities to human
review, and use alert thresholds agreed with clinicians. This is a monitoring
proposal, not a clinical recommendation.

## Test-set error examples

{mistake_text}

The model's errors may reflect overlap in measured feature distributions rather
than a single decisive feature. The displayed probabilities indicate confidence
under this fitted model, not clinical certainty.
"""
    (ROOT / "report.md").write_text(report, encoding="utf-8")


def main():
    dataset = load_breast_cancer()
    feature_names = list(dataset.feature_names)
    features = pd.DataFrame(dataset.data, columns=feature_names)
    target = pd.Series(dataset.target, name="target")
    frame = features.copy()
    frame["target"] = target
    missing_values = int(frame.isna().sum().sum())
    duplicate_rows = int(frame.duplicated().sum())

    # Split before EDA statistics that could influence features or decisions.
    # The test partition is kept out of exploratory ranking and fitting.
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.20, stratify=target, random_state=RANDOM_STATE
    )
    # Model input is a fixed-order numeric array; metadata preserves the names.
    X_train_values = X_train.to_numpy(dtype=float)
    X_test_values = X_test.to_numpy(dtype=float)
    train_frame = X_train.copy()
    train_frame["target"] = y_train
    print("First 10 training rows (including target):")
    print(train_frame.head(10).to_string(index=False))
    print(f"\nFull DataFrame shape: {frame.shape}")
    print(f"Training DataFrame shape used for summary statistics: {train_frame.shape}")
    print("\nTraining summary statistics:")
    print(train_frame.describe().to_string())
    print(f"\nTarget names from sklearn: {list(dataset.target_names)}")
    print(f"Label mapping: {CLASS_NAMES}")
    print(f"Missing values in full dataset: {missing_values}")
    print(f"Duplicate full rows in full dataset: {duplicate_rows}")
    print("Duplicate handling: none removed because no duplicate rows exist." if not duplicate_rows
          else "Duplicate handling: duplicates are reported and retained for transparent analysis.")

    counts = y_train.map(CLASS_NAMES).value_counts().reindex(["malignant", "benign"])
    print("\nTraining class counts:")
    print(counts.to_string())
    plt.figure(figsize=(7, 5))
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, legend=False,
                palette=["#c44e52", "#4c72b0"])
    plt.title("Breast Cancer Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of samples")
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "class_distribution.png", dpi=160)
    plt.close()

    plt.figure(figsize=(16, 13))
    sns.heatmap(X_train.corr(), cmap="coolwarm", center=0, square=True,
                linewidths=0.15, cbar_kws={"shrink": 0.7})
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "feature_correlation_heatmap.png", dpi=160)
    plt.close()

    correlations = train_frame.corr()["target"].drop("target")
    informative = correlations.abs().sort_values(ascending=False).head(5).index.tolist()
    print("\nFive data-driven informative features (absolute target correlation):")
    print(informative)
    plot_data = X_train[informative].copy()
    plot_data["class"] = y_train.map(CLASS_NAMES)
    melted = plot_data.melt(id_vars="class", var_name="Feature", value_name="Value")
    plt.figure(figsize=(14, 7))
    sns.boxplot(data=melted, x="Feature", y="Value", hue="class",
                hue_order=["malignant", "benign"])
    plt.title("Top Five Target-Correlated Features by Class")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "informative_features_by_class.png", dpi=160)
    plt.close()

    median_table = train_frame.groupby("target")[informative].median()
    largest_difference = max(
        informative,
        key=lambda name: abs(median_table.loc[0, name] - median_table.loc[1, name]),
    )
    most_correlated = informative[0]
    obs1 = (
        f"The strongest absolute feature/target correlation is {most_correlated} "
        f"(r={correlations[most_correlated]:.3f}); it is among the five plotted features."
    )
    obs2 = (
        f"{largest_difference} has median {median_table.loc[0, largest_difference]:.3f} "
        f"for malignant samples and {median_table.loc[1, largest_difference]:.3f} "
        f"for benign samples (absolute median difference "
        f"{abs(median_table.loc[0, largest_difference] - median_table.loc[1, largest_difference]):.3f})."
    )
    print("\nData observations:")
    print(f"1. {obs1}")
    print(f"2. {obs2}")

    print("\nStratified split class counts:")
    print("Train:\n" + y_train.map(CLASS_NAMES).value_counts().to_string())
    print("Test:\n" + y_test.map(CLASS_NAMES).value_counts().to_string())

    # Scaling matters for Logistic Regression's optimization and regularization;
    # tree splits in Random Forest do not depend on feature scale.
    models = {
        "Dummy (most frequent)": Pipeline([
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=300, random_state=RANDOM_STATE, n_jobs=1
            )),
        ]),
    }
    malignant_recall = make_scorer(recall_score, pos_label=0)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "malignant_recall": malignant_recall,
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_rows = []
    cv_scores = {}
    for model_name, estimator in models.items():
        scores = cross_validate(
            estimator, X_train_values, y_train.to_numpy(), cv=cv, scoring=scoring,
            return_train_score=False, n_jobs=1,
        )
        cv_scores[model_name] = scores
        row = {"model": model_name}
        for metric in scoring:
            row[f"{metric}_mean"] = float(np.mean(scores[f"test_{metric}"]))
            row[f"{metric}_std"] = float(np.std(scores[f"test_{metric}"], ddof=1))
        cv_rows.append(row)
    comparison = pd.DataFrame(cv_rows)
    comparison.to_csv(ARTIFACTS / "model_comparison.csv", index=False, float_format="%.8f")
    print("\nCross-validation mean ± sample standard deviation (training split only):")
    display_columns = ["model"] + [
        f"{metric}_{stat}" for metric in scoring
        for stat in ("mean", "std")
    ]
    print(comparison[display_columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Select only between the two required classifiers; the dummy is a baseline.
    complexity_order = {"Logistic Regression": 0, "Random Forest": 1}
    candidates = comparison[comparison["model"].isin(complexity_order)].to_dict("records")
    selected_row = sorted(
        candidates,
        key=lambda row: (
            -row["malignant_recall_mean"],
            -row["f1_mean"],
            -row["roc_auc_mean"],
            complexity_order[row["model"]],
        ),
    )[0]
    selected_name = selected_row["model"]
    print(
        "\nSelection rule: maximize CV malignant recall first, then F1, then ROC-AUC; "
        "prefer simpler Logistic Regression on exact ties. Accuracy is not the primary criterion."
    )
    print(f"Selected model: {selected_name}")

    # Out-of-fold training probabilities are used only for threshold analysis.
    selected_pipeline = models[selected_name]
    oof_probabilities = cross_val_predict(
        selected_pipeline, X_train_values, y_train.to_numpy(), cv=cv,
        method="predict_proba", n_jobs=1
    )
    malignant_column = list(np.unique(y_train)).index(0)
    malignant_probabilities = oof_probabilities[:, malignant_column]
    thresholds = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    threshold_rows = []
    for threshold in thresholds:
        oof_predictions = np.where(malignant_probabilities >= threshold, 0, 1)
        false_alarms = int(np.sum((y_train.to_numpy() == 1) & (oof_predictions == 0)))
        benign_count = int(np.sum(y_train.to_numpy() == 1))
        threshold_rows.append({
            "threshold": threshold,
            "malignant_recall": float(
                recall_score(y_train.to_numpy(), oof_predictions, pos_label=0)
            ),
            "benign_false_alarms": false_alarms,
            "benign_false_alarm_rate": float(false_alarms / benign_count),
        })
    print("\nTraining-only out-of-fold threshold analysis (P(malignant), class column 0):")
    print(pd.DataFrame(threshold_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Fit the chosen, still-unfitted pipeline on training data, then evaluate test
    # exactly once. No test-set value affects model or threshold selection.
    selected_pipeline.fit(X_train_values, y_train.to_numpy())
    test_predictions = selected_pipeline.predict(X_test_values)
    test_probabilities = selected_pipeline.predict_proba(X_test_values)
    test_classes = list(selected_pipeline.classes_)
    malignant_col = test_classes.index(0)
    benign_col = test_classes.index(1)
    matrix = confusion_matrix(y_test, test_predictions, labels=[0, 1])
    malignant_tp = int(matrix[0, 0])
    malignant_fn = int(matrix[0, 1])
    benign_fp = int(matrix[1, 0])
    malignant_recall_value = malignant_tp / (malignant_tp + malignant_fn)
    print("\nFinal held-out test evaluation:")
    print(classification_report(
        y_test, test_predictions, labels=[0, 1],
        target_names=["malignant", "benign"], digits=4, zero_division=0,
    ))
    print(f"Confusion matrix (actual rows, predicted columns; [malignant, benign]):\n{matrix}")
    print(
        f"Malignant recall = TP_malignant / (TP_malignant + FN_malignant) = "
        f"{malignant_tp} / ({malignant_tp} + {malignant_fn}) = {malignant_recall_value:.4f}"
    )
    print(f"Malignant cases predicted benign: {malignant_fn}")

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["malignant", "benign"],
        yticklabels=["malignant", "benign"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Held-out Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "confusion_matrix.png", dpi=160)
    plt.close()

    test_accuracy = float(accuracy_score(y_test, test_predictions))
    precision_values = precision_score(
        y_test, test_predictions, labels=[0, 1], average=None, zero_division=0
    )
    recall_values = recall_score(
        y_test, test_predictions, labels=[0, 1], average=None, zero_division=0
    )
    f1_values = classification_report(
        y_test, test_predictions, labels=[0, 1],
        target_names=["malignant", "benign"], output_dict=True, zero_division=0,
    )
    report_text = classification_report(
        y_test, test_predictions, labels=[0, 1],
        target_names=["malignant", "benign"], digits=4, zero_division=0,
    )
    test_metrics = {
        "accuracy": test_accuracy,
        "precision_malignant": float(precision_values[0]),
        "recall_malignant": float(recall_values[0]),
        "f1_malignant": float(f1_values["malignant"]["f1-score"]),
        "precision_benign": float(precision_values[1]),
        "recall_benign": float(recall_values[1]),
        "f1_benign": float(f1_values["benign"]["f1-score"]),
        "malignant_recall": float(malignant_recall_value),
        "malignant_true_positives": malignant_tp,
        "malignant_false_negatives": malignant_fn,
        "benign_false_alarms": benign_fp,
        "roc_auc_benign": float(roc_auc_score(y_test, test_probabilities[:, benign_col])),
        "confusion_matrix": matrix.tolist(),
    }

    mistake_indices = np.flatnonzero(test_predictions != y_test.to_numpy())[:3]
    mistakes = []
    for position in mistake_indices:
        row_index = X_test.index[position]
        true_label = int(y_test.iloc[position])
        predicted_label = int(test_predictions[position])
        feature_value = X_test.iloc[position][largest_difference]
        true_median = median_table.loc[true_label, largest_difference]
        other_median = median_table.loc[1 - true_label, largest_difference]
        hypothesis = (
            f"{largest_difference}={feature_value:.3f}; its distance to the true-class "
            f"training median is {abs(feature_value - true_median):.3f}, versus "
            f"{abs(feature_value - other_median):.3f} to the other-class training median. "
            "This single-feature overlap may contribute to the error."
        )
        mistakes.append({
            "index": int(row_index),
            "true_label": true_label,
            "true_name": CLASS_NAMES[true_label],
            "predicted_label": predicted_label,
            "predicted_name": CLASS_NAMES[predicted_label],
            "p_malignant": float(test_probabilities[position, malignant_col]),
            "p_benign": float(test_probabilities[position, benign_col]),
            "hypothesis": hypothesis,
        })
        print(
            f"Misclassified dataset index {row_index}: true={true_label} "
            f"({CLASS_NAMES[true_label]}), predicted={predicted_label} "
            f"({CLASS_NAMES[predicted_label]}), "
            f"P(malignant)={test_probabilities[position, malignant_col]:.4f}, "
            f"P(benign)={test_probabilities[position, benign_col]:.4f}"
        )
        print(f"  Hypothesis: {hypothesis}")

    joblib.dump(selected_pipeline, ROOT / "model.joblib")
    save_json(ROOT / "model_metadata.json", {
        "feature_names": feature_names,
        "class_mapping": {"0": "malignant", "1": "benign"},
        "selected_model": selected_name,
    })
    malignant_example = int(np.flatnonzero(target.to_numpy() == 0)[0])
    benign_example = int(np.flatnonzero(target.to_numpy() == 1)[0])
    for example_index, file_name in [
        (malignant_example, "example_input.json"),
        (benign_example, "example_input_benign.json"),
    ]:
        save_json(ROOT / file_name, {
            "values": features.iloc[example_index].tolist(),
            "true_label": int(target.iloc[example_index]),
            "true_label_name": CLASS_NAMES[int(target.iloc[example_index])],
            "dataset_index": example_index,
        })

    cv_results = []
    for row in cv_rows:
        cv_results.append({
            "model": row["model"],
            **{
                metric: f"{row[f'{metric}_mean']:.4f} ± {row[f'{metric}_std']:.4f}"
                for metric in scoring
            },
        })
    high_threshold, low_threshold = 0.50, 0.20
    threshold_by_value = {row["threshold"]: row for row in threshold_rows}
    threshold_comparison = {
        "high_threshold": high_threshold,
        "high_recall": threshold_by_value[high_threshold]["malignant_recall"],
        "high_false_alarms": threshold_by_value[high_threshold]["benign_false_alarms"],
        "low_threshold": low_threshold,
        "low_recall": threshold_by_value[low_threshold]["malignant_recall"],
        "low_false_alarms": threshold_by_value[low_threshold]["benign_false_alarms"],
    }
    results = {
        "dataset": {
            "samples": int(features.shape[0]),
            "features": int(features.shape[1]),
            "missing_values": missing_values,
            "duplicate_rows": duplicate_rows,
            "class_counts": {CLASS_NAMES[int(k)]: int(v) for k, v in target.value_counts().items()},
            "train_class_counts": {
                CLASS_NAMES[int(k)]: int(v) for k, v in y_train.value_counts().items()
            },
            "test_class_counts": {
                CLASS_NAMES[int(k)]: int(v) for k, v in y_test.value_counts().items()
            },
        },
        "informative_features": informative,
        "observations": [obs1, obs2],
        "cv_results": cv_results,
        "selected_model": selected_name,
        "test_metrics": test_metrics,
        "classification_report": report_text.rstrip(),
        "threshold_analysis": threshold_rows,
        "threshold_comparison": threshold_comparison,
        "misclassified_samples": mistakes,
    }
    save_json(ARTIFACTS / "metrics.json", results)
    write_report(results)
    print(f"\nSaved model and outputs under {ROOT}")


if __name__ == "__main__":
    main()
