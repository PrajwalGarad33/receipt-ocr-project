"""
evaluate_models.py — Simple Evaluation & Comparison of KNN vs Random Forest
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, f1_score
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CLEANED_DATA_PATH = OUTPUT_DIR / "cleaned_receipt_items_merged.csv"
AGGREGATED_DATA_PATH = OUTPUT_DIR / "cleaned_receipt_aggregated.csv"


def run_full_evaluation():
    if not CLEANED_DATA_PATH.exists() or not AGGREGATED_DATA_PATH.exists():
        from train_knn import train_and_evaluate_all
        train_and_evaluate_all()

    item_df = pd.read_csv(CLEANED_DATA_PATH)
    rec_df = pd.read_csv(AGGREGATED_DATA_PATH)

    rec_features = ["item_count", "total_quantity", "sum_amount", "mean_price", "max_price", "min_price"]
    X_rec = rec_df[rec_features]
    y_rec_reg = rec_df["total"]
    y_rec_cls = rec_df["spending_tier"]

    # 1. Regression
    kf = KFold(n_splits=10, shuffle=True, random_state=42)

    rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_reg_preds = cross_val_predict(rf_reg, X_rec, y_rec_reg, cv=kf)
    rf_mae = mean_absolute_error(y_rec_reg, rf_reg_preds)
    rf_rmse = np.sqrt(mean_squared_error(y_rec_reg, rf_reg_preds))
    rf_r2 = r2_score(y_rec_reg, rf_reg_preds)

    knn_reg = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsRegressor(n_neighbors=3, weights="uniform", p=2))
    ])
    knn_reg_preds = cross_val_predict(knn_reg, X_rec, y_rec_reg, cv=kf)
    knn_mae = mean_absolute_error(y_rec_reg, knn_reg_preds)
    knn_rmse = np.sqrt(mean_squared_error(y_rec_reg, knn_reg_preds))
    knn_r2 = r2_score(y_rec_reg, knn_reg_preds)

    # 2. Classification
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    rf_cls = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_cls_preds = cross_val_predict(rf_cls, X_rec, y_rec_cls, cv=skf)
    rf_acc = accuracy_score(y_rec_cls, rf_cls_preds) * 100
    rf_f1 = f1_score(y_rec_cls, rf_cls_preds, average="weighted", zero_division=0)

    knn_cls = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=20, weights="distance", p=1))
    ])
    knn_cls_preds = cross_val_predict(knn_cls, X_rec, y_rec_cls, cv=skf)
    knn_acc = accuracy_score(y_rec_cls, knn_cls_preds) * 100
    knn_f1 = f1_score(y_rec_cls, knn_cls_preds, average="weighted", zero_division=0)

    print("Model Evaluation (10-Fold Cross-Validation):")
    print("-" * 55)
    print(f"KNN Regression      - MAE: {knn_mae:.3f}, RMSE: {knn_rmse:.3f}, R2: {knn_r2:.4f}")
    print(f"Random Forest Reg   - MAE: {rf_mae:.3f}, RMSE: {rf_rmse:.3f}, R2: {rf_r2:.4f}")
    print("-" * 55)
    print(f"KNN Classification  - Accuracy: {knn_acc:.2f}%, F1: {knn_f1:.4f}")
    print(f"Random Forest Cls   - Accuracy: {rf_acc:.2f}%, F1: {rf_f1:.4f}")
    print("-" * 55)


if __name__ == "__main__":
    run_full_evaluation()
