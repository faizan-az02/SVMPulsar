# SVMPulsar

SVM-based binary classifier for identifying **pulsar candidates** from tabular radio-astronomy features.  
This repo is centered around the Jupyter notebook `SVM-Pulsar-Classifier.ipynb`, which loads `pulsar_data_train.csv`, handles class imbalance, trains multiple SVM kernels, and evaluates performance (confusion matrix, classification report, ROC-AUC).

## What’s in this repo

- **`SVM-Pulsar-Classifier.ipynb`**: end-to-end analysis + model training/evaluation.
- **`pulsar_data_train.csv`**: training dataset used by the notebook.

## Dataset

The notebook expects a CSV named `pulsar_data_train.csv` with these columns:

- **Features (float)**:
  - Mean of the integrated profile
  - Standard deviation of the integrated profile
  - Excess kurtosis of the integrated profile
  - Skewness of the integrated profile
  - Mean of the DM-SNR curve
  - Standard deviation of the DM-SNR curve
  - Excess kurtosis of the DM-SNR curve
  - Skewness of the DM-SNR curve
- **Label**:
  - `target_class` (binary; `1` indicates pulsar, `0` indicates non-pulsar)

## Method (as implemented in the notebook)

- **Missing values**: mean-imputation for `float64` columns
- **Split**: stratified train/test split (`test_size=0.2`, `random_state=42`)
- **Imbalance handling**: SMOTE oversampling on the training set
- **Scaling**: `StandardScaler`
- **Models**: `sklearn.svm.SVC` with kernels:
  - default (RBF)
  - linear
  - polynomial
  - sigmoid
- **Tuning**: `GridSearchCV` over a small grid (C, kernel, degree, gamma)
- **Evaluation**:
  - confusion matrix plot
  - `classification_report`
  - ROC-AUC via `predict_proba`
  - 5-fold stratified CV average accuracy

## Results

These are the metrics printed by the notebook on the held-out test set:

- **Default SVM (RBF)**: accuracy ~0.97, **ROC-AUC ~0.9755**
- **Linear SVM**: accuracy ~0.96, **ROC-AUC ~0.9700**
- **Polynomial SVM**: accuracy ~0.96, **ROC-AUC ~0.9767**
- **Sigmoid SVM**: accuracy ~0.86, **ROC-AUC ~0.9096**
- **Tuned best model (GridSearchCV)**:
  - Best params: `{'C': 10, 'degree': 3, 'gamma': 'scale', 'kernel': 'poly'}`
  - Best CV accuracy (grid search): ~0.9426
  - Test metrics: accuracy ~0.97, **ROC-AUC ~0.9794**

### Prerequisites

- **Python 3.9+**
- Jupyter (Notebook/Lab)

### Run the notebook

```bash
jupyter notebook SVM-Pulsar-Classifier.ipynb
```

Then run all cells (or step through) to reproduce preprocessing, training, and evaluation.
