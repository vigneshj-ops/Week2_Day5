import pandas as pd
import numpy as np
import joblib

bundle = joblib.load("churn_model.joblib")

model = bundle["model"]
threshold = bundle["threshold"]

new_data = pd.read_csv("new_customers.csv")

new_data["TotalCharges"] = pd.to_numeric(
    new_data["TotalCharges"],
    errors="coerce"
)

new_data["tenure_group"] = pd.cut(
    new_data["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["New", "Medium", "Long", "Very Long"]
)

new_data["spend_per_month"] = (
    new_data["TotalCharges"] /
    new_data["tenure"].replace(0, np.nan)
)

services = [
    "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies",
    "MultipleLines"
]

new_data["service_count"] = (
    new_data[services] == "Yes"
).sum(axis=1)

new_data["is_senior"] = new_data["SeniorCitizen"]

customer_ids = new_data["customerID"]

X_new = new_data.drop(
    columns=["customerID"],
    errors="ignore"
)

probabilities = model.predict_proba(X_new)[:, 1]

predictions = (probabilities >= threshold).astype(int)
results = pd.DataFrame({
    "customerID": customer_ids,
    "Churn_Probability": probabilities.round(4),
    "Predicted_Churn": [
        "Yes" if value == 1 else "No"
        for value in predictions
    ]
})

results.to_csv("predictions.csv", index=False)

print(results.to_string(index=False))
