"""LightGBM fraud detector with optional class balancing and isotonic calibration.

The model is a thin wrapper over :class:`lightgbm.LGBMClassifier` with
three practical additions:

1. ``imbalance="smote"`` applies SMOTE on the training set; other valid
   options are ``"class_weight"`` (sets ``scale_pos_weight`` from the
   label distribution) and ``None``.
2. ``calibrate`` fits an isotonic regression on a held-out set so that
   output probabilities are usable as cost inputs to the threshold
   optimizer. LightGBM's raw ``predict_proba`` is well-separated but
   often miscalibrated under heavy class imbalance -- Dal Pozzolo et
   al. (2015) discuss exactly this failure mode.
3. Saved artifacts contain the booster and the calibrator together, so
   loading a model restores both paths.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Mapping

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

import lightgbm as lgb


ImbalanceStrategy = Literal["smote", "class_weight", None]


def _default_params() -> dict:
    return {
        "objective": "binary",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": -1,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 5,
        "verbose": -1,
        "n_estimators": 300,
    }


@dataclass
class FraudDetector:
    """Calibrated LightGBM classifier for checkout fraud.

    Parameters
    ----------
    params :
        Override or extend the default LightGBM parameters.
    imbalance :
        One of ``"smote"``, ``"class_weight"``, or ``None``.
    random_state :
        Passed to LightGBM and SMOTE.
    """

    params: Mapping | None = None
    imbalance: ImbalanceStrategy = "class_weight"
    random_state: int = 7

    def __post_init__(self) -> None:
        merged = _default_params()
        if self.params:
            merged.update(self.params)
        merged["random_state"] = self.random_state
        self._params = merged
        self.model_: lgb.LGBMClassifier | None = None
        self.calibrator_: IsotonicRegression | None = None
        self.feature_names_: list[str] | None = None

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------
    def fit(
        self,
        X: pd.DataFrame,
        y: Iterable[int],
    ) -> "FraudDetector":
        X = X.copy()
        y = np.asarray(list(y))
        if X.isna().any().any():
            X = X.fillna(0.0)

        if self.imbalance == "smote":
            # Guard against SMOTE failures on tiny minority classes.
            from imblearn.over_sampling import SMOTE

            minority = int(min(np.bincount(y)))
            if minority < 2:
                # SMOTE requires at least k_neighbors+1 minority samples.
                self.imbalance = "class_weight"
            else:
                k = min(5, minority - 1)
                sampler = SMOTE(random_state=self.random_state, k_neighbors=k)
                X_res, y_res = sampler.fit_resample(X, y)
                X, y = X_res, y_res

        params = dict(self._params)
        if self.imbalance == "class_weight":
            pos = max(1, int((y == 1).sum()))
            neg = max(1, int((y == 0).sum()))
            params["scale_pos_weight"] = neg / pos

        self.model_ = lgb.LGBMClassifier(**params)
        self.model_.fit(X, y)
        self.feature_names_ = list(X.columns)
        return self

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------
    def _raw_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("FraudDetector.fit must be called first")
        X = X.copy()
        if self.feature_names_:
            missing = [c for c in self.feature_names_ if c not in X.columns]
            for c in missing:
                X[c] = 0.0
            X = X[self.feature_names_]
        if X.isna().any().any():
            X = X.fillna(0.0)
        return self.model_.predict_proba(X)[:, 1]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return calibrated probabilities of fraud (shape: ``(n,)``)."""
        raw = self._raw_proba(X)
        if self.calibrator_ is not None:
            return self.calibrator_.transform(raw)
        return raw

    def predict(
        self, X: pd.DataFrame, threshold: float = 0.5
    ) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    # ------------------------------------------------------------------
    # Calibrate (isotonic on held-out set)
    # ------------------------------------------------------------------
    def calibrate(
        self, X_val: pd.DataFrame, y_val: Iterable[int]
    ) -> "FraudDetector":
        raw = self._raw_proba(X_val)
        y_val = np.asarray(list(y_val))
        cal = IsotonicRegression(
            out_of_bounds="clip", y_min=0.0, y_max=1.0
        )
        cal.fit(raw, y_val)
        self.calibrator_ = cal
        return self

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        with path.open("wb") as fh:
            pickle.dump(
                {
                    "model": self.model_,
                    "calibrator": self.calibrator_,
                    "feature_names": self.feature_names_,
                    "params": dict(self._params),
                    "imbalance": self.imbalance,
                    "random_state": self.random_state,
                },
                fh,
            )

    @classmethod
    def load(cls, path: str | Path) -> "FraudDetector":
        path = Path(path)
        with path.open("rb") as fh:
            blob = pickle.load(fh)
        inst = cls(
            params=blob.get("params"),
            imbalance=blob.get("imbalance"),
            random_state=blob.get("random_state", 7),
        )
        inst.model_ = blob["model"]
        inst.calibrator_ = blob.get("calibrator")
        inst.feature_names_ = blob.get("feature_names")
        return inst
