# Interview Cheat Sheet

## What the workflow does

The data comes from scikit-learn's built-in breast cancer dataset, so training
does not download anything. The EDA prints the first rows, shape, statistics,
class mapping, missing/duplicate counts, and makes plots. Five features are
selected by measured absolute correlation with the target rather than chosen
by hand.

We stratify an 80/20 split so both labels appear in similar proportions. The
test split stays untouched until final evaluation. Logistic Regression needs
features on comparable scales, so StandardScaler is inside its sklearn
Pipeline. During cross-validation each scaler is fit only on that fold's
training rows. Scaling the whole dataset before splitting would leak test/fold
distribution information. A Random Forest splits on feature order and is
largely unaffected by scaling, so it has no scaler.

Five-fold stratified CV compares a majority-class dummy, Logistic Regression,
and Random Forest on training data only. It reports mean and standard deviation
for accuracy, benign-class precision/recall/F1, ROC-AUC, and a custom malignant
recall scorer (label 0). The selection rule is malignant recall first, then F1,
then ROC-AUC, then simpler Logistic Regression on ties. In screening, missing a
malignant sample can be more costly than raising a false alarm.

After selection, the pipeline is fitted on all training data and evaluated one
time on the held-out test data. Confusion-matrix rows are actual classes and
columns are predictions, in malignant/benign order. The top-left cell is
malignant correctly found; the top-right cell is a malignant case missed as
benign. High accuracy alone can hide a few missed malignant cases among many
correct benign predictions.

Training-only out-of-fold probabilities show the threshold trade-off. Since
classes are `[0, 1]`, probability column 0 is P(malignant). Lowering the
malignant threshold generally catches more malignant examples but increases
benign false alarms. No threshold is chosen using test labels.

`predict.py` checks the value count, numeric conversion, missing/empty values,
and finite values. It creates a one-row NumPy array in the saved feature order,
matching training input and avoiding sklearn feature-name warnings. Its
probabilities are model outputs, not clinical certainty.

The optional FastAPI endpoint accepts the same ordered list in JSON and calls
the same `predict()` function, so it shares the CLI checks. Invalid values
return HTTP 422 rather than a server traceback.

## What to say about errors

Run `python train.py` and open `report.md` for the actual test mistakes, their
dataset indices, labels, probabilities, and a measured-feature hypothesis. A
reasonable explanation is overlapping feature distributions: one measurement
may resemble the opposite class even when the complete patterns differ. The
predicted probabilities are useful context but do not establish clinical
certainty.

## Interview commands

```bash
python train.py
python predict.py --file example_input.json
python predict.py --file example_input_benign.json
python predict.py --show-features
python predict.py --values "v1,v2,...,v30"
uvicorn api:app --reload
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary "@example_input.json"
```

## Likely questions

1. **Why stratify?** To preserve the class proportions across train/test and CV folds.
2. **Why pipeline the scaler?** Each fold learns scaling statistics only from its training partition.
3. **What is leakage?** Information from validation/test data influencing training or model selection.
4. **Why 5-fold CV?** It provides several training-only validation estimates rather than relying on one split.
5. **Why malignant recall?** A malignant sample predicted benign is the most concerning screening-style error.
6. **What does the confusion matrix show?** Actual-vs-predicted counts; the malignant-to-benign cell counts missed cases.
7. **Why not maximize accuracy?** Imbalance and asymmetric error costs can conceal dangerous false negatives.
8. **Why does RF not need scaling?** Tree splits depend on feature ordering, not a common numeric scale.
9. **What happens when the threshold falls?** Malignant recall tends to rise, while benign false alarms also tend to rise.
10. **Can this be used clinically?** No; it is educational, based on a small dataset, and lacks external/clinical validation.

## Limitations

The dataset is small, results use one test split, and there is no external
validation or clinical validation. Deployment would require careful validation,
calibration, monitoring, privacy controls, and clinical governance.
