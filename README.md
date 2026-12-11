# Titanic Survival Prediction — Machine Learning Classification Models

A comparative study of fundamental supervised machine learning classification algorithms applied to the classic **Titanic dataset** (`seaborn.load_dataset('titanic')`) to predict passenger survival.

---

## Overview

This repository contains a Jupyter Notebook (`ML_Algos_Classification.ipynb`) that walks through an end-to-end classification workflow: data cleaning, preprocessing, feature encoding, scaling, model training, and performance evaluation across multiple classifiers.

---

## Dataset & Preprocessing

* **Dataset:** Seaborn Titanic Dataset (`891` rows, `15` initial features)
* **Target Variable:** `survived` (`0` = Did not survive, `1` = Survived)
* **Feature Selection:** Dropped redundant or high-missing-value columns (`deck`, `adult_male`, `embark_town`, `class`, `who`, `alive`), retaining `8` predictive features: `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`, and `alone`.
* **Missing Value Imputation:**
  * Imputed missing `age` values using the column mean.
  * Dropped rows with missing `embarked` values (`2` rows removed, leaving `889` samples).
* **Encoding & Type Conversion:** Applied `LabelEncoder` to categorical/boolean features (`sex`, `embarked`, `alone`) and cast all columns to integer types.
* **Train-Test Split & Scaling:** Split data into **80% training** and **20% testing** sets (`random_state=42`). Applied `StandardScaler` for distance- and boundary-sensitive models.

---

## Classification Models Implemented

1. **Logistic Regression** (`LogisticRegression`)
2. **K-Nearest Neighbors** (`KNeighborsClassifier(n_neighbors=5)` with standardized features)
3. **Decision Tree Classifier** (`DecisionTreeClassifier(max_depth=4, random_state=42)`)
4. **Gaussian Naive Bayes** (`GaussianNB`)
5. **Random Forest Classifier** (`RandomForestClassifier(n_estimators=100, max_features='sqrt', random_state=42)`)
6. **Support Vector Machine** (`SVC` imported for classification benchmarking)

---

## Model Performance Comparison (Test Set)

| Model | Accuracy | Precision (Class 0 / 1) | Recall (Class 0 / 1) | F1-Score (Class 0 / 1) |
| :--- | :---: | :---: | :---: | :---: |
| **Decision Tree (`max_depth=4`)** | **81%** | 0.81 / 0.82 | 0.91 / 0.67 | 0.86 / 0.74 |
| **Logistic Regression** | **80.3%** | 0.85 / 0.74 | 0.83 / 0.77 | 0.84 / 0.75 |
| **Random Forest (`100` trees)** | **80%** | 0.86 / 0.73 | 0.82 / 0.78 | 0.84 / 0.76 |
| **K-Nearest Neighbors (`k=5`)** | **79%** | 0.84 / 0.72 | 0.82 / 0.75 | 0.83 / 0.74 |
| **Gaussian Naive Bayes** | **78%** | 0.85 / 0.68 | 0.77 / 0.78 | 0.81 / 0.73 |

Each model is evaluated using:
* **Classification Report** (Precision, Recall, F1-Score, Support)
* **Confusion Matrix Heatmaps** visualized via Seaborn

---

## Tech Stack

* **Python 3**
* **Data Manipulation:** `pandas`, `numpy`
* **Visualization:** `seaborn`, `matplotlib`
* **Machine Learning:** `scikit-learn
