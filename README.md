# Breast Cancer Classification Using ANN

An end-to-end Artificial Neural Network (ANN) binary classification project built in Python (`Assignment ANN.ipynb`) to classify breast tumors as malignant or benign using numerical measurements from the Scikit-learn Breast Cancer dataset.

## Overview

The workflow covers dataset loading, data quality checks, exploratory data analysis (EDA), leakage-free preprocessing, a regularized baseline ANN, systematic hyperparameter experiments, and learning-curve comparisons.

## Dataset & Preprocessing

* **Source:** `sklearn.datasets.load_breast_cancer` (569 samples, 30 numeric features, 2 target classes: 357 and 212)
* **Data Cleaning:** Verified 0 missing values, 0 duplicates, and all-numeric feature columns
* **Target Preparation:** Reshaped to `(-1, 1)` with dtype `float32`; outliers were retained as natural biological variations
* **Train/Test Split:** Stratified 80/20 split (`test_size=0.2`, `random_state=42`) producing 455 training samples and 114 test samples
* **Scaling:** `StandardScaler` fit on `X_train` only and applied to `X_test` to avoid data leakage

## Exploratory Data Analysis (EDA)

* Class distribution check (count plot / histogram with KDE)
* Correlation heatmap across features
* Boxplots inspecting feature spread and outliers
* Key notes recorded in the notebook: radius, perimeter, area, and concave points show strong correlations/variance across classes

## Baseline ANN Model

* **Architecture:** `Input(shape=(30,))` -> `Dense(16, relu)` -> `Dropout(0.2)` -> `Dense(8, relu)` -> `Dropout(0.2)` -> `Dense(1, sigmoid)`
* **Compilation:** `adam` optimizer, `binary_crossentropy` loss, `accuracy` metric
* **Training:** `batch_size=16`, `validation_split=0.2`, up to 50 epochs with `EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)`
* **Baseline Evaluation Results:**
  * Training Accuracy: **98.68%**
  * Test Accuracy: **95.61%**
  * Precision: **0.9718** | Recall: **0.9583** | F1-score: **0.9650**
  * Confusion Matrix: `[[40, 2], [3, 69]]`

## Model Improvement Experiments

A `run_experiment` helper evaluated 6 configurations (with `Dropout(0.2)` and optional `BatchNormalization`) and compared them in `results_df`:

* `Baseline (ReLU, Adam, 0.001)` — `relu`, `adam`, `lr=0.001`, `batch_norm=False`, hidden `[16, 8]`
* `Exp 1 (Tanh Activation)` — `tanh`, `adam`, `lr=0.001`, `batch_norm=False`, hidden `[16, 8]`
* `Exp 2 (SGD Optimizer)` — `relu`, `sgd`, `lr=0.001`, `batch_norm=False`, hidden `[16, 8]`
* `Exp 3 (Higher LR 0.01)` — `relu`, `adam`, `lr=0.01`, `batch_norm=False`, hidden `[16, 8]`
* `Exp 4 (Deeper Architecture)` — `relu`, `adam`, `lr=0.001`, `batch_norm=False`, hidden `[32, 16, 8]`
* `Exp 5 (Batch Normalization)` — `relu`, `adam`, `lr=0.001`, `batch_norm=True`, hidden `[16, 8]`

## Visualization & Key Findings

* Plotted training vs. validation loss and accuracy curves comparing the baseline against the top experiment by F1-score.
* Selected best model in the run: **Exp 1 (Tanh Activation)**, noted for stabilizing learning curves and improving evaluation metrics without overfitting.
* Note: The exact per-experiment table values from `results_df` were not visible in the screenshots, so add those numbers once exported if needed.

## Project Structure

* `Assignment ANN.ipynb` — Full notebook containing data loading, cleaning, EDA, preprocessing, baseline ANN, experiment runner, and visualizations

## Tech Stack

* Python, NumPy, Pandas, Matplotlib, Seaborn
* Scikit-learn (`load_breast_cancer`, `train_test_split`, `StandardScaler`, classification metrics)
* TensorFlow / Keras (`Sequential`, `Dense`, `Dropout`, `BatchNormalization`, `EarlyStopping`)
