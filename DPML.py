#!/usr/bin/env python
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import os
import pickle

# Load dataset
data_path = "data/dynamic_pricing.csv"
data = pd.read_csv(data_path)

print("\n[1] Loaded Data:")
print(data.head())

# -------------------------------
# CLEAN COLUMN NAMES
# -------------------------------
data.columns = (
    data.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
    .str.replace(r"[^\w\s]", "", regex=True)
)

print("\n[2] Cleaned Columns:")
print(list(data.columns))

# -------------------------------
# FEATURE ENGINEERING
# -------------------------------
# One-hot encode categoricals
categorical_cols = [
    "location_category",
    "customer_loyalty_status",
    "time_of_booking",
    "vehicle_type"
]

data = pd.get_dummies(data, columns=categorical_cols, drop_first=True)

# Standard scaler for numerical fields
from sklearn.preprocessing import StandardScaler

numerical_features = [
    "number_of_riders",
    "number_of_drivers",
    "number_of_past_rides",
    "average_ratings",
    "expected_ride_duration",
]

scaler = StandardScaler()
data[numerical_features] = scaler.fit_transform(data[numerical_features])

# Engineered features
data["demand_supply_ratio"] = data["number_of_riders"] / data["number_of_drivers"]
data["duration_ratings_interaction"] = (
    data["expected_ride_duration"] * data["average_ratings"]
)

# -------------------------------
# FINAL FEATURE SPLIT
# -------------------------------
X = data.drop("historical_cost_of_ride", axis=1)
y = data["historical_cost_of_ride"]

print("\n[3] FINAL TRAINING FEATURES (Corrected):")
print(list(X.columns))
print(f"Total Features: {len(X.columns)} (Should be 15)")

# -------------------------------
# TRAIN/TEST SPLITS
# -------------------------------
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Export split files
X_train.to_csv("data/X_train.csv", index=False)
X_test.to_csv("data/X_test.csv", index=False)
y_train.to_csv("data/y_train.csv", index=False)
y_test.to_csv("data/y_test.csv", index=False)

print("\n[4] Data Splits Saved Successfully!")

# -------------------------------
# MODEL TRAINING
# -------------------------------
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

rf = RandomForestRegressor(
    random_state=42,
    n_estimators=200,
    max_depth=None,
    min_samples_split=5,
)

rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

print("\n[5] MODEL PERFORMANCE:")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R²:", r2_score(y_test, y_pred))

# -------------------------------
# SAVE NEW CLEAN MODEL + SCALER
# -------------------------------
os.makedirs("models", exist_ok=True)

pickle.dump(rf, open("models/final_random_forest.pkl", "wb"))
pickle.dump(scaler, open("models/scaler.pkl", "wb"))

print("\n[6] New model + scaler saved successfully!")
print("MODEL FILE: models/final_random_forest.pkl")
print("SCALER FILE: models/scaler.pkl")

print("\n✔ DPML COMPLETED CLEANLY — Model Ready for Flask")