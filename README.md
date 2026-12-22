# Breast Cancer Classification Using ANN

An end-to-end Artificial Neural Network (ANN) binary classification project built in Python (`Assignment ANN.ipynb`) to classify breast tumors as malignant or benign using numerical measurements from the Scikit-learn Breast Cancer dataset[span_0](start_span)[span_0](end_span)[span_1](start_span)[span_1](end_span).

## Overview

The workflow covers dataset loading, data quality checks, exploratory data analysis (EDA), leakage-free preprocessing, a regularized baseline ANN, systematic hyperparameter experiments, and learning-curve comparisons[span_2](start_span)[span_2](end_span)[span_3](start_span)[span_3](end_span)[span_4](start_span)[span_4](end_span)[span_5](start_span)[span_5](end_span)[span_6](start_span)[span_6](end_span)[span_7](start_span)[span_7](end_span)[span_8](start_span)[span_8](end_span).

## Dataset & Preprocessing

* **Source:** `sklearn.datasets.load_breast_cancer` (569 samples, 30 numeric features, 2 target classes: 357 and 212)[span_9](start_span)[span_9](end_span)[span_10](start_span)[span_10](end_span)[span_11](start_span)[span_11](end_span)[span_12](start_span)[span_12](end_span)
* **Data Cleaning:** Verified 0 missing values, 0 duplicates, and all-numeric feature columns[span_13](start_span)[span_13](end_span)[span_14](start_span)[span_14](end_span)[span_15](start_span)[span_15](end_span)
* **Target Preparation:** Reshaped to `(-1, 1)` with dtype `float32`; outliers were retained as natural biological variations[span_16](start_span)[span_16](end_span)
* **Train/Test Split:** Stratified 80/20 split (`test_size=0.2`, `random_state=42`) producing 455 training samples and 114 test samples[span_17](start_span)[span_17](end_span)[span_18](start_span)[span_18](end_span)
* **Scaling:** `StandardScaler` fit on `X_train` only and applied to `X_test` to avoid data leakage[span_19](start_span)[span_19](end_span)

## Exploratory Data Analysis (EDA)

* Class distribution check (count plot / histogram with KDE)[span_20](start_span)[span_20](end_span)[span_21](start_span)[span_21](end_span)[span_22](start_span)[span_22](end_span)
* Correlation heatmap across features[span_23](start_span)[span_23](end_span)[span_24](start_span)[span_24](end_span)
* Boxplots inspecting feature spread and outliers[span_25](start_span)[span_25](end_span)[span_26](start_span)[span_26](end_span)[span_27](start_span)[span_27](end_span)
* Key notes recorded in the notebook: radius, perimeter, area, and concave points show strong correlations/variance across classes[span_28](start_span)[span_28](end_span)[span_29](start_span)[span_29](end_span)

## Baseline ANN Model

* **Architecture:** `Input(shape=(30,))` → `Dense(16, relu)` → `Dropout(0.2)` → `Dense(8, relu)` → `Dropout(0.2)` → `Dense(1, sigmoid)`[span_30](start_span)[span_30](end_span)
* **Compilation:** `adam` optimizer, `binary_crossentropy` loss, `accuracy` metric[span_31](start_span)[span_31](end_span)
* **Training:** `batch_size=16`, `validation_split=0.2`, up to 50 epochs with `EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)`[span_32](start_span)[span_32](end_span)
* **Baseline Evaluation Results:**
  * Training Accuracy: **98.68%**[span_33](start_span)[span_33](end_span)
  * Test Accuracy: **95.61%**[span_34](start_span)[span_34](end_span)
  * Precision: **0.9718** | Recall: **0.9583** | F1-score: **0.9650**[span_35](start_span)[span_35](end_span)
  * Confusion Matrix: `[[40, 2], [3, 69]]`[span_36](start_span)[span_36](end_span)

## Model Improvement Experiments

A `run_experiment` helper evaluated 6 configurations (with `Dropout(0.2)` and optional `BatchNormalization`) and compared them in `results_df`[span_37](start_span)[span_37](end_span)[span_38](start_span)[span_38](end_span):

* `Baseline (ReLU, Adam, 0.001)` — `relu`, `adam`, `lr=0.001`, `batch_norm=False`, hidden `[16, 8]`[span_39](start_span)[span_39](end_span)
* `Exp 1 (Tanh Activation)` — `tanh`, `adam`, `lr=0.001`, `batch_norm=False`, hidden `[16, 8]`[span_40](start_span)[span_40](end_span)
* `Exp 2 (SGD Optimizer)` — `relu`, `sgd`, `lr=0.001`, `batch_norm=False`, hidden `[16, 8]`[span_41](start_span)[span_41](end_span)
* `Exp 3 (Higher LR 0.01)` — `relu`, `adam`, `lr=0.01`, `batch_norm=False`, hidden `[16, 8]`[span_42](start_span)[span_42](end_span)
* `Exp 4 (Deeper Architecture)` — `relu`, `adam`, `lr=0.001`, `batch_norm=False`, hidden `[32, 16, 8]`[span_43](start_span)[span_43](end_span)
* `Exp 5 (Batch Normalization)` — `relu`, `adam`, `lr=0.001`, `batch_norm=True`, hidden `[16, 8]`[span_44](start_span)[span_44](end_span)

## Visualization & Key Findings

* Plotted training vs. validation loss and accuracy curves comparing the baseline against the top experiment by F1-score[span_45](start_span)[span_45](end_span)[span_46](start_span)[span_46](end_span)[span_47](start_span)[span_47](end_span).
* Selected best model in the run: **Exp 1 (Tanh Activation)**, noted for stabilizing learning curves and improving evaluation metrics without overfitting[span_48](start_span)[span_48](end_span)[span_49](start_span)[span_49](end_span).
* Note: The exact per-experiment table values from `results_df` were not visible in the screenshots, so add those numbers once exported if needed[span_50](start_span)[span_50](end_span)[span_51](start_span)[span_51](end_span)[span_52](start_span)[span_52](end_span)[span_53](start_span)[span_53](end_span).

## Project Structure

* `Assignment ANN.ipynb` — Full notebook containing data loading, cleaning, EDA, preprocessing, baseline ANN, experiment runner, and visualizations[span_54](start_span)[span_54](end_span)[span_55](start_span)[span_55](end_span)[span_56](start_span)[span_56](end_span)[span_57](start_span)[span_57](end_span)[span_58](start_span)[span_58](end_span)

## Tech Stack

* Python, NumPy, Pandas, Matplotlib, Seaborn[span_59](start_span)[span_59](end_span)[span_60](start_span)[span_60](end_span)[span_61](start_span)[span_61](end_span)[span_62](start_span)[span_62](end_span)
* Scikit-learn (`load_breast_cancer`, `train_test_split`, `StandardScaler`, classification metrics)[span_63](start_span)[span_63](end_span)[span_64](start_span)[span_64](end_span)[span_65](start_span)[span_65](end_span)[span_66](start_span)[span_66](end_span)
* TensorFlow / Keras (`Sequential`, `Dense`, `Dropout`, `BatchNormalization`, `EarlyStopping`)[span_67](start_span)[span_67](end_span)[span_68](start_span)[span_68](end_span)[span_69](start_span)[span_69](end_span)
