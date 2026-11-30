
# 1. Import libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import roc_auc_score, f1_score, roc_curve, precision_recall_curve
from sklearn.inspection import permutation_importance


# 2. Load dataset

df = pd.read_csv("Telco-Customer-Churn.csv")

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

df = df.dropna(subset=["Churn"])
df = df.drop_duplicates()

print(df.head())
print("Dataset shape:", df.shape)


# 3. Feature engineering

df["tenure_group"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["New", "Medium", "Long", "Very Long"]
)

services = [
    "PhoneService", "MultipleLines", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies"
]

df["service_count"] = (df[services] == "Yes").sum(axis=1)

df["avg_charge_per_month"] = (
    df["TotalCharges"] / df["tenure"].replace(0, np.nan)
)

df["has_family"] = (
    (df["Partner"] == "Yes") |
    (df["Dependents"] == "Yes")
).astype(int)


# 4. Prepare data

X = df.drop(columns=["Churn", "customerID"])
y = df["Churn"]

# Convert categorical columns into numeric columns
X = pd.get_dummies(X, drop_first=True)

# Fill missing values
X = X.fillna(X.median())

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training:", X_train.shape)
print("Testing:", X_test.shape)


# 5. Handle class imbalance

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()


# 6. Create three models

lr = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

rf = RandomForestClassifier(
    random_state=42,
    class_weight="balanced"
)

xgb = XGBClassifier(
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    random_state=42
)


# 7. Evaluate baseline models

models = {
    "Logistic Regression": lr,
    "Random Forest": rf,
    "XGBoost": xgb
}

baseline_scores = {}

for name, model in models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="roc_auc"
    )

    baseline_scores[name] = scores.mean()

    print(name, "ROC-AUC:", round(scores.mean(), 4))


# 8. Tune the best two models

best_two = sorted(
    baseline_scores,
    key=baseline_scores.get,
    reverse=True
)[:2]

print("\nModels selected for tuning:", best_two)

parameters = {
    "Random Forest": {
        "n_estimators": [100, 200],
        "max_depth": [5, 10, None],
        "min_samples_split": [2, 5]
    },

    "XGBoost": {
        "n_estimators": [100, 200],
        "max_depth": [3, 5],
        "learning_rate": [0.01, 0.1],
        "subsample": [0.8, 1.0]
    },

    "Logistic Regression": {
        "C": [0.1, 1, 10],
        "class_weight": ["balanced", None]
    }
}

tuned_models = {}
tuned_scores = {}

for name in best_two:

    search = RandomizedSearchCV(
        models[name],
        parameters[name],
        n_iter=5,
        scoring="roc_auc",
        cv=5,
        random_state=42,
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    tuned_models[name] = search.best_estimator_
    tuned_scores[name] = search.best_score_

    print("\n", name)
    print("Best parameters:", search.best_params_)
    print("Best ROC-AUC:", round(search.best_score_, 4))


# 9. Compare all three models

final_models = models.copy()
final_models.update(tuned_models)

results = []
probabilities = {}

for name, model in final_models.items():

    model.fit(X_train, y_train)

    pred_prob = model.predict_proba(X_test)[:, 1]
    pred = (pred_prob >= 0.5).astype(int)

    probabilities[name] = pred_prob

    results.append({
        "Model": name,
        "ROC-AUC": roc_auc_score(y_test, pred_prob),
        "F1 Score": f1_score(y_test, pred)
    })

results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.round(4))

results_df.to_csv("model_comparison.csv", index=False)


# 10. ROC chart

plt.figure(figsize=(8, 6))

for name, pred_prob in probabilities.items():

    fpr, tpr, _ = roc_curve(y_test, pred_prob)

    auc = roc_auc_score(y_test, pred_prob)

    plt.plot(fpr, tpr, label=f"{name} AUC={auc:.3f}")

plt.plot([0, 1], [0, 1], "--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.grid()
plt.savefig("roc_comparison.png")
plt.show()


# 11. Select best model using cross-validation ROC-AUC

all_scores = baseline_scores.copy()
all_scores.update(tuned_scores)

best_name = max(all_scores, key=all_scores.get)
best_model = final_models[best_name]

print("\nBest Model:", best_name)


# 12. Choose business threshold (75% recall)

oof_prob = cross_val_predict(
    best_model,
    X_train,
    y_train,
    cv=5,
    method="predict_proba"
)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_train, oof_prob
)

valid = np.where(recall[:-1] >= 0.75)[0]

if len(valid) > 0:
    index = valid[np.argmax(precision[valid])]
    threshold = thresholds[index]
else:
    threshold = 0.5

print("Chosen threshold:", round(threshold, 4))


# 13. Final evaluation

test_prob = best_model.predict_proba(X_test)[:, 1]

final_pred = (test_prob >= threshold).astype(int)

print("\nFinal ROC-AUC:", roc_auc_score(y_test, test_prob))
print("Final F1 Score:", f1_score(y_test, final_pred))
print("Final Recall:", f1_score(y_test, final_pred))
print("Final Recall:", np.mean(final_pred[y_test == 1] == 1))


# 14. Feature importance

importance = permutation_importance(
    best_model,
    X_train,
    y_train,
    scoring="roc_auc",
    n_repeats=3,
    random_state=42
)

feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": importance.importances_mean
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 5 FEATURES")
print(feature_importance.head(5))

# Plot top 10 features
top_features = feature_importance.head(10)

plt.figure(figsize=(9, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance")
plt.title("Top 10 Feature Importance")
plt.gca().invert_yaxis()

plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()

feature_importance.to_csv("feature_importance.csv", index=False)


# 15. Business explanation

print("\nBUSINESS EXPLANATION")

for feature in feature_importance.head(5)["Feature"]:
    print(
        feature,
        "- This customer feature helps identify customers "
        "who may leave the company."
    )


print("\nPROJECT COMPLETED SUCCESSFULLY!")
