"""
train_knn.py — KNN Regression & Classification Training
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import joblib
except ImportError:
    joblib = None
import pickle

from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, f1_score
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ITEMS_CSV = OUTPUT_DIR / "items.csv"
RECEIPT_CSV = OUTPUT_DIR / "receipt_dataset.csv"

MODEL_ITEM_REG_PATH = OUTPUT_DIR / "knn_model_item.joblib"
MODEL_RECEIPT_REG_PATH = OUTPUT_DIR / "knn_model_receipt.joblib"
MODEL_CLASSIFIER_PATH = OUTPUT_DIR / "knn_model_classifier.joblib"

CLEANED_DATA_PATH = OUTPUT_DIR / "cleaned_receipt_items_merged.csv"
AGGREGATED_DATA_PATH = OUTPUT_DIR / "cleaned_receipt_aggregated.csv"


def save_model(obj, path: Path):
    if joblib is not None:
        joblib.dump(obj, path)
    else:
        with open(path, "wb") as f:
            pickle.dump(obj, f)


def clean_numeric_value(val) -> float:
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    s = s.replace("$", "").replace("RM", "").replace("MYR", "").replace("€", "").replace("£", "")
    s = s.replace(",", "").strip()
    try:
        f = float(s)
        return f if f >= 0 else np.nan
    except ValueError:
        return np.nan


def assign_spending_tier(total: float) -> str:
    if total <= 25.0:
        return "Low (<=RM25)"
    elif total <= 100.0:
        return "Medium (RM25-100)"
    else:
        return "High (>RM100)"


def load_and_prepare_data():
    if not ITEMS_CSV.exists() or not RECEIPT_CSV.exists():
        raise FileNotFoundError("Missing dataset CSV files in outputs directory.")

    df_items = pd.read_csv(ITEMS_CSV)
    df_receipt = pd.read_csv(RECEIPT_CSV)

    df_receipt["image_base"] = df_receipt["image"].apply(
        lambda x: Path(str(x)).name if pd.notna(x) else ""
    )
    df_items["image_base"] = df_items["image"].apply(
        lambda x: Path(str(x)).name if pd.notna(x) else ""
    )

    for col in ["quantity", "price", "amount"]:
        if col in df_items.columns:
            df_items[col] = df_items[col].apply(clean_numeric_value)

    df_receipt["total_num"] = df_receipt["total"].apply(clean_numeric_value)

    merged = pd.merge(
        df_items,
        df_receipt[["image_base", "company", "date", "address", "total_num"]],
        on="image_base",
        how="inner"
    ).rename(columns={"total_num": "total"})

    merged = merged.dropna(subset=["quantity", "price", "amount", "total"]).copy()

    cleaned_item_df = merged[
        (merged["price"] > 0) & (merged["price"] < 5000) &
        (merged["quantity"] > 0) & (merged["quantity"] < 100) &
        (merged["amount"] >= 0) & (merged["amount"] < 5000) &
        (merged["total"] > 0) & (merged["total"] < 5000)
    ].copy()

    agg_df = cleaned_item_df.groupby("image_base").agg(
        item_count=("item_name", "count"),
        total_quantity=("quantity", "sum"),
        sum_amount=("amount", "sum"),
        mean_price=("price", "mean"),
        max_price=("price", "max"),
        min_price=("price", "min"),
        total=("total", "first"),
        company=("company", "first"),
        date=("date", "first")
    ).reset_index()

    cleaned_item_df["spending_tier"] = cleaned_item_df["total"].apply(assign_spending_tier)
    agg_df["spending_tier"] = agg_df["total"].apply(assign_spending_tier)

    cleaned_item_df.to_csv(CLEANED_DATA_PATH, index=False)
    agg_df.to_csv(AGGREGATED_DATA_PATH, index=False)

    return cleaned_item_df, agg_df


def train_and_evaluate_all():
    print("Loading data...")
    item_df, rec_df = load_and_prepare_data()

    print("Training KNN models...")

    # 1. Item-Level Regressor
    X_item = item_df[["quantity", "price", "amount"]]
    y_item_reg = item_df["total"]
    item_reg_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsRegressor(n_neighbors=15, weights="uniform", p=2))
    ])
    item_reg_pipeline.fit(X_item, y_item_reg)
    save_model(item_reg_pipeline, MODEL_ITEM_REG_PATH)

    # 2. Receipt-Level Regressor (Best K=3)
    rec_features = ["item_count", "total_quantity", "sum_amount", "mean_price", "max_price", "min_price"]
    X_rec = rec_df[rec_features]
    y_rec_reg = rec_df["total"]

    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    rec_reg_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsRegressor(n_neighbors=3, weights="uniform", p=2))
    ])
    y_reg_preds = cross_val_predict(rec_reg_pipeline, X_rec, y_rec_reg, cv=kf)
    mae = mean_absolute_error(y_rec_reg, y_reg_preds)
    rmse = np.sqrt(mean_squared_error(y_rec_reg, y_reg_preds))
    r2 = r2_score(y_rec_reg, y_reg_preds)

    rec_reg_pipeline.fit(X_rec, y_rec_reg)
    save_model(rec_reg_pipeline, MODEL_RECEIPT_REG_PATH)
    print("KNN Regression trained successfully.")

    # 3. Receipt-Level Classifier (Best K=20, Manhattan)
    y_rec_cls = rec_df["spending_tier"]
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    rec_cls_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=20, weights="distance", p=1))
    ])
    y_cls_preds = cross_val_predict(rec_cls_pipeline, X_rec, y_rec_cls, cv=skf)
    acc = accuracy_score(y_rec_cls, y_cls_preds) * 100
    f1 = f1_score(y_rec_cls, y_cls_preds, average="weighted", zero_division=0)

    rec_cls_pipeline.fit(X_rec, y_rec_cls)
    save_model(rec_cls_pipeline, MODEL_CLASSIFIER_PATH)
    print("KNN Classification trained successfully.")

    print("\nModel Performance:")
    print(f"KNN Regression - MAE: {mae:.3f}, RMSE: {rmse:.3f}, R2: {r2:.4f}")
    print(f"KNN Classification - Accuracy: {acc:.2f}%, F1: {f1:.4f}")
    print("\nDone.")

    return rec_reg_pipeline, rec_cls_pipeline


if __name__ == "__main__":
    train_and_evaluate_all()
