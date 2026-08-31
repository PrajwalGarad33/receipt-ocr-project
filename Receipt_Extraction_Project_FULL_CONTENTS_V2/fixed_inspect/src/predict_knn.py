"""
predict_knn.py — Simple Dual KNN Prediction (Regression & Classification)
"""

import sys
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd

try:
    import joblib
except ImportError:
    joblib = None
import pickle

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"

MODEL_ITEM_REG_PATH = OUTPUT_DIR / "knn_model_item.joblib"
MODEL_RECEIPT_REG_PATH = OUTPUT_DIR / "knn_model_receipt.joblib"
MODEL_CLASSIFIER_PATH = OUTPUT_DIR / "knn_model_classifier.joblib"


def _clean_num(val: Any) -> float:
    if val is None or val == "":
        return 0.0
    s = str(val).strip().replace("$", "").replace("RM", "").replace("MYR", "").replace(",", "")
    try:
        f = float(s)
        return f if f >= 0 else 0.0
    except ValueError:
        return 0.0


def _load_model(path: Path):
    if not path.exists():
        return None
    if joblib is not None:
        try:
            return joblib.load(path)
        except Exception:
            pass
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


class DualKNNReceiptPredictor:
    def __init__(self):
        self.item_reg_model = _load_model(MODEL_ITEM_REG_PATH)
        self.receipt_reg_model = _load_model(MODEL_RECEIPT_REG_PATH)
        self.classifier_model = _load_model(MODEL_CLASSIFIER_PATH)

    def predict_from_items(self, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not items:
            return {
                "success": False,
                "predicted_total": None,
                "formatted_total": "No items found",
                "predicted_spending_tier": "Unknown",
            }

        parsed_items = []
        for it in items:
            q = _clean_num(it.get("quantity", 1))
            p = _clean_num(it.get("price", 0.0))
            a = _clean_num(it.get("amount", 0.0))
            if a == 0.0 and q > 0 and p > 0:
                a = q * p
            parsed_items.append({"q": max(q, 1.0), "p": p, "a": a})

        item_count = len(parsed_items)
        total_qty = sum(x["q"] for x in parsed_items)
        sum_amount = sum(x["a"] for x in parsed_items)
        prices = [x["p"] for x in parsed_items if x["p"] > 0]
        mean_price = float(np.mean(prices)) if prices else 0.0
        max_price = float(np.max(prices)) if prices else 0.0
        min_price = float(np.min(prices)) if prices else 0.0

        features_df = pd.DataFrame([{
            "item_count": item_count,
            "total_quantity": total_qty,
            "sum_amount": sum_amount,
            "mean_price": mean_price,
            "max_price": max_price,
            "min_price": min_price
        }])

        # Regression: Total Amount
        pred_total = sum_amount
        if self.receipt_reg_model is not None:
            try:
                reg_val = float(self.receipt_reg_model.predict(features_df)[0])
                pred_total = max(reg_val, sum_amount if sum_amount > 0 else 0.0)
            except Exception:
                pass
        elif self.item_reg_model is not None:
            try:
                df_in = pd.DataFrame([{"quantity": x["q"], "price": x["p"], "amount": x["a"]} for x in parsed_items])
                item_preds = self.item_reg_model.predict(df_in)
                pred_total = float(np.mean(item_preds))
            except Exception:
                pass

        # Classification: Spending Tier
        predicted_tier = "Medium (RM25-100)"
        if self.classifier_model is not None:
            try:
                predicted_tier = str(self.classifier_model.predict(features_df)[0])
            except Exception:
                if pred_total <= 25.0:
                    predicted_tier = "Low (<=RM25)"
                elif pred_total <= 100.0:
                    predicted_tier = "Medium (RM25-100)"
                else:
                    predicted_tier = "High (>RM100)"
        else:
            if pred_total <= 25.0:
                predicted_tier = "Low (<=RM25)"
            elif pred_total <= 100.0:
                predicted_tier = "Medium (RM25-100)"
            else:
                predicted_tier = "High (>RM100)"

        return {
            "success": True,
            "predicted_total": round(pred_total, 2),
            "formatted_total": f"{pred_total:.2f}",
            "predicted_spending_tier": predicted_tier,
        }


_predictor = None


def get_predictor() -> DualKNNReceiptPredictor:
    global _predictor
    if _predictor is None:
        _predictor = DualKNNReceiptPredictor()
    return _predictor


def predict_receipt_total(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    return get_predictor().predict_from_items(items)


if __name__ == "__main__":
    test_items = [
        {"item": "KINGS SAFETY SHOES", "quantity": 1, "price": 170.00, "amount": 170.00},
        {"item": "WORK SOCKS", "quantity": 2, "price": 12.00, "amount": 24.00},
    ]

    res = predict_receipt_total(test_items)
    print("Prediction:")
    print(f"Predicted Total: RM {res['formatted_total']}")
    print(f"Spending Tier: {res['predicted_spending_tier']}")
