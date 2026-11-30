import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from xgboost import XGBClassifier

df = pd.read_csv("Telco-Customer-Churn.csv")

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)


df["tenure_group"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["New", "Medium", "Long", "Very Long"]
)

df["spend_per_month"] = (
    df["TotalCharges"] /
    df["tenure"].replace(0, np.nan)
)

services = [
    "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies",
    "MultipleLines"
]

df["service_count"] = (df[services] == "Yes").sum(axis=1)
df["is_senior"] = df["SeniorCitizen"]


train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["Churn"]
)

X_train = train_df.drop(columns=["Churn", "customerID"])
y_train = train_df["Churn"].map({"No": 0, "Yes": 1})

X_test = test_df.drop(columns=["Churn", "customerID"])
y_test = test_df["Churn"].map({"No": 0, "Yes": 1})

numeric = X_train.select_dtypes(include="number").columns
categorical = X_train.select_dtypes(
    include=["object", "category"]
).columns

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

class_ratio = (
    (y_train == 0).sum() /
    (y_train == 1).sum()
)

final_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=class_ratio,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    ))
])

final_model.fit(X_train, y_train)

print("\nModel trained successfully!")

test_probabilities = final_model.predict_proba(X_test)[:, 1]
test_predictions = (test_probabilities >= 0.5).astype(int)

roc_auc = roc_auc_score(y_test, test_probabilities)
f1 = f1_score(y_test, test_predictions)

cm = confusion_matrix(y_test, test_predictions)

print("\n===== FINAL TEST RESULTS =====")
print("ROC-AUC:", round(roc_auc, 4))
print("F1 Score:", round(f1, 4))

print("\nConfusion Matrix:")
print(cm)
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Churned", "Churned"]
)

display.plot(cmap="Blues")
plt.title("Customer Churn - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()
plt.close()
joblib.dump(
    {
        "model": final_model,
        "threshold": 0.5
    },
    "churn_model.joblib"
)
