import numpy as np
import joblib

ASPECTS = ["Material", "Design", "Price", "Service", "General"]
SENTIMENTS = ["None", "Positive", "Neutral", "Negative"]


class ABSAPredictor:
    """Load model 1 lần, predict nhiều lần. Thread-safe (read-only)."""

    def __init__(self, model_path: str, weight_path: str):
        bundle = joblib.load(model_path)
        self.vectorizer = bundle["vectorizer"]
        self.models = bundle["models"]                       # dict aspect -> clf
        self.weight_mat = np.load(weight_path)               # (5, 4) từ threshold tuning

    def predict(self, comments: list[str]) -> list[dict]:
        """
        Trả về list dict, mỗi dict là 1 comment:
          {aspect: {label, confidence, probabilities: {None, Pos, Neu, Neg}}}
        """
        # 1. Preprocess
        cleaned = [preprocess(c) for c in comments]

        # 2. Vectorize (dùng vectorizer đã fit trên train, KHÔNG fit lại)
        X = self.vectorizer.transform(cleaned)

        # 3. Predict proba cho 5 aspect
        proba = np.zeros((len(comments), 5, 4), dtype=float)
        for a, aspect in enumerate(ASPECTS):
            proba[:, a, :] = self.models[aspect].predict_proba(X)

        # 4. Argmax có threshold tuning (giống lúc eval)
        weighted = proba * self.weight_mat[None, :, :]
        pred_cls = weighted.argmax(axis=2)                   # (N, 5)

        # 5. Build response
        results = []
        for i in range(len(comments)):
            item = {}
            for a, aspect in enumerate(ASPECTS):
                cls_idx = int(pred_cls[i, a])
                item[aspect] = {
                    "label": SENTIMENTS[cls_idx],
                    "confidence": float(proba[i, a, cls_idx]),
                    "probabilities": {
                        SENTIMENTS[c]: round(float(proba[i, a, c]), 4)
                        for c in range(4)
                    },
                }
            results.append(item)
        return results


# import cuối file để tránh circular
from .preprocess import preprocess