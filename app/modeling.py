"""Model construction shared by training, evaluation and saving."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from app.features import CATEGORICAL

# Chosen on the 2010-2011 validation slice by scripts/train_model.py (lowest validation MAE).
# Re-check it whenever the cleaning rules change: it was absolute_error before the
# "outliers vs own history" rule was added.
BEST_CONFIG = {"loss": "squared_error", "log": True, "lr": 0.1, "iters": 300, "leaves": 31}


def fit(X, y, cfg):
    model = HistGradientBoostingRegressor(
        loss=cfg["loss"], learning_rate=cfg["lr"], max_iter=cfg["iters"],
        max_leaf_nodes=cfg["leaves"], min_samples_leaf=50, l2_regularization=1.0,
        categorical_features=CATEGORICAL,
        early_stopping=False,  # its random validation split would leak across years
        random_state=0,
    )
    model.fit(X, np.log1p(y) if cfg["log"] else y)
    return model


def predict(model, X, cfg):
    p = model.predict(X)
    p = np.expm1(p) if cfg["log"] else p
    return np.clip(p, 0, None)  # a yield cannot be negative
