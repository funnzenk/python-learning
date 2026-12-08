import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

# 1. Load dataset and preview rows
df = sns.load_dataset("titanic")
print("Dataset shape:", df.shape)
print(df.head(10))

# 2. Survival summary by passenger class and sex
survival_table = df.pivot_table(
    values="survived",
    index="pclass",
    columns="sex",
    aggfunc=["count", "mean"],
)
print("\nSurvival Table (by pclass and sex):")
print(survival_table)

# 3. Age binning and survival crosstab
df["age_group"] = pd.cut(
    df["age"],
    bins=[0, 12, 18, 35, 60, 100],
    labels=["Child", "Teen", "Young Adult", "Adult", "Senior"],
)
age_crosstab = pd.crosstab(df["age_group"], df["survived"], margins=True)
print("\nAge Group vs. Survived Crosstab:")
print(age_crosstab)

# 4. Embarkation port bar chart
embarked_counts = df["embark_town"].dropna().value_counts()
plt.figure(figsize=(7, 4))
plt.bar(embarked_counts.index, embarked_counts.values)
plt.title("Passengers by Embarkation Port")
plt.xlabel("Embarkation Town")
plt.ylabel("Passenger Count")
plt.tight_layout()
plt.savefig("embarkation_port_chart.png", dpi=150, bbox_inches="tight")
plt.show()

# 5. Prepare clean copy for MLPClassifier
df_nn = df.copy()

# Impute missing age using median age within each pclass and sex group
df_nn["age"] = df_nn.groupby(["pclass", "sex"])["age"].transform(
    lambda col: col.fillna(col.median())
)

# Convert sex into numeric indicator column
df_nn["is_female"] = (df_nn["sex"] == "female").astype(float)

feature_cols = ["pclass", "is_female", "age", "sibsp", "parch", "fare"]
outcome_names = ["Did not survive", "Survived"]

data = df_nn.dropna(subset=feature_cols + ["survived"]).copy()
X = data[feature_cols]
y = data["survived"]

# Split 80% train / 20% test with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Fit StandardScaler on training features only, then transform train and test
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTraining rows: {len(X_train)}, Test rows: {len(X_test)}")

# 6. Train MLPClassifier
mlp = MLPClassifier(
    hidden_layer_sizes=(16, 8),
    activation="relu",
    max_iter=1000,
    random_state=42,
)
mlp.fit(X_train_scaled, y_train)

y_train_pred = mlp.predict(X_train_scaled)
y_test_pred = mlp.predict(X_test_scaled)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print(f"Training Accuracy: {train_acc:.1%}")
print(f"Test Accuracy: {test_acc:.1%}")

# 7. Predict survival probability for a hypothetical passenger
new_passenger = pd.DataFrame(
    [
        {
            "pclass": 1,
            "is_female": 1.0,
            "age": 25.0,
            "sibsp": 0,
            "parch": 0,
            "fare": 80.0,
        }
    ]
)

new_passenger_scaled = scaler.transform(new_passenger)
pred_class = mlp.predict(new_passenger_scaled)[0]
pred_probs = mlp.predict_proba(new_passenger_scaled)[0]

print("\nHypothetical Passenger Prediction:")
print(f"Predicted Outcome: {outcome_names[pred_class]}")
print(
    f"Probabilities -> {outcome_names[0]}: {pred_probs[0]:.1%}, "
    f"{outcome_names[1]}: {pred_probs[1]:.1%}"
)

# 8. Confusion matrix and classification report on the test set
cm = confusion_matrix(y_test, y_test_pred)
print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_test_pred, target_names=outcome_names))
