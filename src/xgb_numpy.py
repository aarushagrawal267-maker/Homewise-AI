"""Pure-NumPy evaluation of a fitted XGBoost regressor, used only by the in-browser demo.

The browser runtime (Pyodide) ships XGBoost 2.1.4, which cannot read models saved by XGBoost 3.x (their
``base_score`` is stored as a vector), so ``browser_demo/build.py`` converts every fitted ``XGBRegressor`` into this
class. It evaluates the same trees with XGBoost's rules: float32 inputs and thresholds, go left when
``x < threshold``, missing values (NaN, or entries absent from a sparse matrix) follow ``default_left``, and the
leaf values are added to ``base_score`` in float32, tree by tree. Its predictions are checked against XGBoost's own
before a build is published (``browser_demo/verified_models.json``).
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

_KEYS = ("left_children", "right_children", "split_indices", "split_conditions", "default_left")


class NumpyXGBRegressor(RegressorMixin, BaseEstimator):
    """Tree-by-tree NumPy port of a fitted ``reg:squarederror`` gbtree model (no categorical splits)."""

    def __init__(self, trees: list | None = None, base_score: float = 0.0):
        self.trees = trees
        self.base_score = base_score

    @classmethod
    def from_xgboost(cls, model) -> "NumpyXGBRegressor":
        learner = json.loads(model.get_booster().save_raw("json"))["learner"]
        if learner["objective"]["name"] != "reg:squarederror" or learner["gradient_booster"]["name"] != "gbtree":
            raise ValueError("only reg:squarederror gbtree models are supported")
        n_trees = len(learner["gradient_booster"]["model"]["trees"])
        best = getattr(model, "best_iteration", None)
        if best is not None and best + 1 != n_trees:
            raise ValueError("models with early-stopping truncation are not supported")
        trees = []
        for t in learner["gradient_booster"]["model"]["trees"]:
            if t.get("categories") or any(t["split_type"]):
                raise ValueError("categorical splits are not supported")
            trees.append({
                "left_children": np.asarray(t["left_children"], dtype=np.int32),
                "right_children": np.asarray(t["right_children"], dtype=np.int32),
                "split_indices": np.asarray(t["split_indices"], dtype=np.int32),
                "split_conditions": np.asarray(t["split_conditions"], dtype=np.float32),
                "default_left": np.asarray(t["default_left"], dtype=bool),
            })
        base = float(str(learner["learner_model_param"]["base_score"]).strip("[]"))
        est = cls(trees=trees, base_score=base)
        est.n_features_in_ = int(learner["learner_model_param"]["num_feature"])
        return est

    def fit(self, X, y=None):  # pragma: no cover - conversion only, never trained
        raise NotImplementedError("NumpyXGBRegressor is converted from a fitted XGBRegressor; it cannot be trained.")

    @staticmethod
    def _dense(X) -> np.ndarray:
        if hasattr(X, "tocsr"):  # sparse: XGBoost treats entries that are not stored as missing
            X = X.tocsr()
            out = np.full(X.shape, np.nan, dtype=np.float32)
            rows = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
            out[rows, X.indices] = X.data.astype(np.float32)
            return out
        return np.asarray(X, dtype=np.float32)

    def predict(self, X) -> np.ndarray:
        X = self._dense(X)
        n = X.shape[0]
        rows = np.arange(n)
        out = np.full(n, np.float32(self.base_score), dtype=np.float32)
        for t in self.trees:
            left, right = t["left_children"], t["right_children"]
            node = np.zeros(n, dtype=np.int32)
            while True:
                internal = left[node] != -1
                if not internal.any():
                    break
                nd = node[internal]
                x = X[rows[internal], t["split_indices"][nd]]
                go_left = np.where(np.isnan(x), t["default_left"][nd], x < t["split_conditions"][nd])
                node[internal] = np.where(go_left, left[nd], right[nd])
            out += t["split_conditions"][node]  # a leaf's value is stored in split_conditions
        return out.astype(np.float64)


def restore(state: dict) -> NumpyXGBRegressor:
    """Unpickling helper used by browser_demo/build.py, which pickles a converted model in place of an XGBRegressor."""
    est = NumpyXGBRegressor.__new__(NumpyXGBRegressor)
    est.__dict__.update(state)
    return est
