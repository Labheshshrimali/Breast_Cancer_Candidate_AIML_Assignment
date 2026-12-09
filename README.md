# Breast Cancer Classification (Set A)

## Overview

A reproducible, leakage-safe educational classifier for the numerical
Wisconsin Diagnostic Breast Cancer dataset bundled with scikit-learn. The
solution explores the data, compares a dummy baseline with the two required
classifiers, evaluates one selected model on a held-out test set, and saves the
full inference pipeline.

The assignment's “two required classifiers” are assumed to be **Logistic
Regression** and **Random Forest**; `DummyClassifier` is included only as a
baseline. The selected model is chosen by CV malignant recall first, then F1,
then ROC-AUC, with Logistic Regression preferred on exact ties for simplicity.
Accuracy alone is not the selection criterion.

## Requirements and installation

- Python 3.10 or later
- Windows, macOS, or Linux; no GPU required
- Open-source Python libraries listed in `requirements.txt`

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` pins the verified Python 3.14 package versions and selects
compatible pinned versions for Python 3.10 (including the optional API).

## Run

Train, regenerate the artifacts and save the selected full pipeline:

```bash
python train.py
```

`train.py` is the canonical workflow. `training.ipynb` contains the same
workflow as an executed notebook with visible outputs.

Predict using either included example file or comma-separated values:

```bash
python predict.py --file example_input.json
python predict.py --file example_input_benign.json
python predict.py --values "17.99,10.38,122.8,1001,0.1184,0.2776,0.3001,0.1471,0.2419,0.07871,1.095,0.9053,8.589,153.4,0.006399,0.04904,0.05373,0.01587,0.03003,0.006193,25.38,17.33,184.6,2019,0.1622,0.6656,0.7119,0.2654,0.4601,0.1189"
```

`example_input_benign.json` contains a real benign sample (true label 1).
Inputs must have exactly 30 finite numeric values in the feature order printed by
`python predict.py --show-features`. The tool is educational and not a
clinical diagnosis.

### Optional FastAPI bonus

Start the API from the project directory after training:

```bash
uvicorn api:app --reload
```

In another terminal, POST the included malignant sample:

```bash
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary "@example_input.json"
```

The endpoint accepts JSON shaped as `{"values": [30 ordered numeric values]}`
and returns the predicted label, both class probabilities, and the educational-use
note. Invalid feature counts/values receive HTTP 422 responses. It calls the
same `predict()` function and validation used by the CLI.

## Dataset

Loaded locally, without a download, using
[`sklearn.datasets.load_breast_cancer`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html).
It has 569 samples, 30 numeric features, and target mapping 0 = malignant,
1 = benign. No external patient data are used.

### Data exploration summary

The training run prints the first 10 training rows, full dataset dimensions,
training-set summary statistics, target names and mapping, missing-value count,
and duplicate-row count. It reports zero missing values and zero duplicate
rows, so no rows are removed.

| Partition | Malignant (0) | Benign (1) | Total |
|---|---:|---:|---:|
| Full dataset | 212 | 357 | 569 |
| Training set | 170 | 285 | 455 |
| Held-out test set | 42 | 72 | 114 |

The class-distribution plot, feature-correlation heatmap, and feature-by-class
plots are saved under `artifacts/`. The five plotted features are selected
from the training set by absolute Pearson correlation with the target:
**worst concave points**, **worst perimeter**, **mean concave points**,
**worst radius**, and **mean perimeter**. Two observations from the training
data are:

1. `worst concave points` has the strongest absolute feature/target correlation
   (r = -0.798).
2. `worst perimeter` has median 135.100 for malignant and 86.670 for benign
   samples, a difference of 48.430.

The detailed exploration and method for ranking features are in `report.md`.

## Validation and decisions

- One stratified 80/20 split with `random_state=42`; the test set is reserved for
  the single final evaluation.
- Five-fold `StratifiedKFold(shuffle=True, random_state=42)` on training data.
- The full data shape and integrity checks are reported; descriptive summaries,
  plots, and target-correlated feature ranking use training rows only to avoid
  using held-out examples for analysis or feature selection.
- Logistic Regression scaling is kept inside its pipeline so each CV fold fits
  its own scaler on that fold's training portion. Scaling matters for LR's
  optimization/regularization; it is not required for Random Forest because
  tree splits depend on feature ordering, not scale.
- No hyperparameter search or test-based threshold tuning is performed.
- The malignant decision priority reflects the cost of missing a malignant
  sample in a screening-style exercise; false alarms are considered in the
  threshold analysis.

### Cross-validation results (mean ± standard deviation)

| Model | Accuracy | Precision (benign) | Recall (benign) | F1 (benign) | ROC-AUC (benign) | Malignant recall |
|---|---:|---:|---:|---:|---:|---:|
| Dummy (most frequent) | 0.6264 ± 0.0000 | 0.6264 ± 0.0000 | 1.0000 ± 0.0000 | 0.7703 ± 0.0000 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 |
| Logistic Regression | 0.9780 ± 0.0110 | 0.9795 ± 0.0181 | 0.9860 ± 0.0147 | 0.9825 ± 0.0087 | 0.9959 ± 0.0055 | 0.9647 ± 0.0322 |
| Random Forest | 0.9648 ± 0.0197 | 0.9758 ± 0.0229 | 0.9684 ± 0.0288 | 0.9718 ± 0.0161 | 0.9904 ± 0.0080 | 0.9588 ± 0.0395 |

These are mean ± sample standard deviation over five folds. Standard
precision/recall/F1 use benign (label 1) as the binary positive class; malignant
recall has a separate scorer with `pos_label=0`.

### Final held-out test metrics

The selected Logistic Regression pipeline was evaluated once on the held-out
test set. Per-class metrics and support are shown below; the confusion matrix
uses actual rows and predicted columns, ordered malignant then benign.

| Class / metric | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Malignant (0) | 0.9762 | 0.9762 | 0.9762 | 42 |
| Benign (1) | 0.9861 | 0.9861 | 0.9861 | 72 |
| Macro average | 0.9812 | 0.9812 | 0.9812 | 114 |
| Weighted average | 0.9825 | 0.9825 | 0.9825 | 114 |

Overall accuracy: **0.9825** (112 / 114).

| Actual \ Predicted | Malignant (0) | Benign (1) |
|---|---:|---:|
| Malignant (0) | 41 | 1 |
| Benign (1) | 1 | 71 |

Malignant recall is `41 / (41 + 1) = 0.9762`; **one malignant case was
predicted benign**. The report and `artifacts/metrics.json` contain the full
classification report, confusion-matrix figure, threshold analysis, and test
misclassifications.

High overall accuracy alone can be unsafe for screening: correct predictions
from the larger benign class can hide missed malignant cases, whose error cost
is asymmetric. The model is selected by training-CV malignant recall rather
than accuracy alone.

## Known limitations

This dataset is small and the final reported test score comes from one split.
There is no external validation, probability calibration study, prospective
clinical evaluation, or clinical approval. It is an educational example only;
it must not be used to diagnose or guide care.

## AI assistance disclosure

AI tools assisted with drafting and reviewing parts of the code and
documentation. The author ran and reviewed the solution and understands its
workflow, assumptions, results, and limitations. AI assistance was used as a
tool, not as a substitute for the author's review and understanding.

## Project structure

```text
breast_cancer_assignment/
├── train.py
├── predict.py
├── api.py
├── training.ipynb
├── requirements.txt
├── README.md
├── report.md
├── EXPLAIN.md
├── example_input.json
├── example_input_benign.json
├── model.joblib
├── model_metadata.json
└── artifacts/
    ├── class_distribution.png
    ├── feature_correlation_heatmap.png
    ├── informative_features_by_class.png
    ├── confusion_matrix.png
    ├── metrics.json
    └── model_comparison.csv
```
