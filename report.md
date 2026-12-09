# Breast Cancer Classification Report

## Data exploration

The scikit-learn dataset contains 569 rows and
30 numeric features. Labels are 0 = malignant and
1 = benign. There are 0 missing feature values
and 0 duplicate full rows. No rows were removed:
there are no duplicates to handle.

Five features were selected by descending absolute Pearson correlation with the
binary target using training data only (a data-driven univariate ranking):
worst concave points, worst perimeter, mean concave points, worst radius, mean perimeter.

Observations computed from the training split only:

1. The strongest absolute feature/target correlation is worst concave points (r=-0.798); it is among the five plotted features.
2. worst perimeter has median 135.100 for malignant samples and 86.670 for benign samples (absolute median difference 48.430).

## Cross-validation model comparison

All means and standard deviations below are from 5-fold stratified CV on the
training split only. The custom malignant recall treats label 0 as the positive
class. For the standard precision/recall/F1 scorers, scikit-learn's binary
positive class is label 1 (benign).

| model | accuracy | precision | recall | f1 | roc_auc | malignant_recall |
| --- | --- | --- | --- | --- | --- | --- |
| Dummy (most frequent) | 0.6264 ± 0.0000 | 0.6264 ± 0.0000 | 1.0000 ± 0.0000 | 0.7703 ± 0.0000 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 |
| Logistic Regression | 0.9780 ± 0.0110 | 0.9795 ± 0.0181 | 0.9860 ± 0.0147 | 0.9825 ± 0.0087 | 0.9959 ± 0.0055 | 0.9647 ± 0.0322 |
| Random Forest | 0.9648 ± 0.0197 | 0.9758 ± 0.0229 | 0.9684 ± 0.0288 | 0.9718 ± 0.0161 | 0.9904 ± 0.0080 | 0.9588 ± 0.0395 |

This is a screening-style exercise: select by CV malignant recall first, then
F1, then ROC-AUC; on ties, prefer the simpler/more interpretable model. Accuracy
alone is not the selection objective. The selected model is **Logistic Regression**.

## Held-out test results (single final evaluation)

The held-out test set was not used for model selection, tuning, or threshold
selection. Final classifier: **Logistic Regression**.

- Accuracy: 0.9825
- Precision (benign, label 1): 0.9861
- Recall (benign, label 1): 0.9861
- F1 (benign, label 1): 0.9861
- Malignant recall: 0.9762 =
  41 / (41 + 1)
- Malignant cases predicted benign (false negatives for malignant): 1
- Benign cases predicted malignant: 1
- ROC-AUC using P(benign), label 1: 0.9954

Classification report (target order: malignant, benign):

```text
              precision    recall  f1-score   support

   malignant     0.9762    0.9762    0.9762        42
      benign     0.9861    0.9861    0.9861        72

    accuracy                         0.9825       114
   macro avg     0.9812    0.9812    0.9812       114
weighted avg     0.9825    0.9825    0.9825       114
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

| threshold | malignant_recall | benign_false_alarms | benign_false_alarm_rate |
| --- | --- | --- | --- |
| 0.1 | 0.9882352941176471 | 26 | 0.0912280701754386 |
| 0.2 | 0.9823529411764705 | 14 | 0.04912280701754386 |
| 0.3 | 0.9823529411764705 | 10 | 0.03508771929824561 |
| 0.4 | 0.9764705882352941 | 7 | 0.02456140350877193 |
| 0.5 | 0.9647058823529412 | 4 | 0.014035087719298246 |
| 0.6 | 0.9411764705882353 | 2 | 0.007017543859649123 |
| 0.7 | 0.9235294117647059 | 1 | 0.0035087719298245615 |
| 0.8 | 0.888235294117647 | 0 | 0.0 |
| 0.9 | 0.8764705882352941 | 0 | 0.0 |

### Special reasoning question

Yes. Lowering the malignant-probability threshold (or increasing the malignant
class weight) can increase malignant recall, but it also classifies more benign
cases as malignant, creating more benign false alarms and potentially lowering
precision. For example, at
threshold 0.50, training OOF
malignant recall was 0.9647 with
4 benign false alarms; at
threshold 0.20, recall was
0.9824 with
14 benign false alarms.
Operational monitoring should track malignant recall and benign false-positive
rate/precision over time, review a confusion matrix per period, check probability
calibration and input-feature drift, route borderline probabilities to human
review, and use alert thresholds agreed with clinicians. This is a monitoring
proposal, not a clinical recommendation.

## Test-set error examples

- Dataset index 541: true benign (label 1), predicted malignant (label 0); P(malignant)=0.6341, P(benign)=0.3659. worst perimeter=113.500; its distance to the true-class training median is 26.830, versus 21.600 to the other-class training median. This single-feature overlap may contribute to the error.
- Dataset index 73: true malignant (label 0), predicted benign (label 1); P(malignant)=0.0913, P(benign)=0.9087. worst perimeter=110.300; its distance to the true-class training median is 24.800, versus 23.630 to the other-class training median. This single-feature overlap may contribute to the error.

The model's errors may reflect overlap in measured feature distributions rather
than a single decisive feature. The displayed probabilities indicate confidence
under this fitted model, not clinical certainty.
