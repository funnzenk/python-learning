# Python Learning — Titanic Neural Network

Exploratory data analysis, feature engineering, group-based missing age imputation, and a scikit-learn `MLPClassifier` survival model on the Titanic dataset.

## Notebook & Script

- **Colab Notebook:** `Titanic_Neural_Network.ipynb`
- **Python Script:** `titanic_neural_network.py`

## Exploratory Data Analysis & Preprocessing

- **Dataset Overview:** Loaded the Titanic dataset (`891` rows, `15` columns) and inspected initial records.
- **Survival by Passenger Class & Sex:** Created a pivot table (`df.pivot_table`) summarizing survival rates across passenger class and sex (`female` survival overall at `74.2%`, `96.8%` in First class; `male` overall at `18.9%`, `36.9%` in First class).
- **Age Grouping:** Binned passenger ages into `Child`, `Teen`, `Young Adult`, `Adult`, and `Senior` groups using `pd.cut()` and checked survival counts via `pd.crosstab()`.
- **Embarkation Chart:** Plotted passenger counts by embarkation port (`Southampton`, `Cherbourg`, `Queenstown`) using `matplotlib.pyplot`.
- **Group-Median Age Imputation:** Filled missing `age` values using `groupby(["pclass", "sex"])["age"].transform(...)` with each group's median, reducing missing ages to `0`.
- **Train/Test Split & Scaling:** Encoded `sex` as `is_female` (`1.0` / `0.0`), selected features `["pclass", "is_female", "age", "sibsp", "parch", "fare"]`, split `80%` train (`712` rows) / `20%` test (`179` rows) with `stratify=y` and `random_state=42`, and fitted `StandardScaler` on `X_train` before transforming `X_train` and `X_test`.

## Neural Network (`MLPClassifier`) Results

- **Model:** `MLPClassifier` (`activation="relu"`, `solver="adam"`, `max_iter=500`, `random_state=42`)
- **Training Accuracy:** `83.0%`
- **Test Accuracy:** `82.1%`
- **Hypothetical Passenger Test:** 1st Class female, age `25.0`, `0` siblings/spouses, `0` parents/children, fare `80.0` -> Predicted **Survived** (`0.964` probability for `Survived`, `0.036` for `Did not survive`).
- **Test Set Confusion Matrix (`rows = actual, cols = predicted`):**
  - True Negatives (`Did not survive` predicted & actual): `100`
  - False Positives (`Survived` predicted, `Did not survive` actual): `10`
  - False Negatives (`Did not survive` predicted, `Survived` actual): `22`
  - True Positives (`Survived` predicted & actual): `47`
- **Classification Report Summary (`179` test rows):**
  - `Did not survive`: precision `0.82`, recall `0.91`, f1-score `0.86` (`110` support)
  - `Survived`: precision `0.82`, recall `0.68`, f1-score `0.75` (`69` support)
  - Overall accuracy: `0.82` (`82.1%`)
