"""Live hyperparameter-optimisation benchmarks on OpenML datasets.

Each benchmark fits a real estimator (sklearn / LightGBM / XGBoost) under
3-fold cross-validation and returns the negated mean accuracy (so the BO
loop's minimisation convention picks the highest-accuracy configuration).

These are *live* HPO problems — every evaluation actually trains a model.
Datasets are downloaded once via OpenML's local cache (`~/.openml/`).
Repeat evaluations of the same configuration are memoised on the
benchmark instance to keep sweeps responsive.

`optimal_value()` returns None for all four benchmarks: the true best
CV accuracy is not analytical, and "best-of-N random samples" is itself
a BO question. Compare runs by raw best-y instead of simple regret.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import torch

from mvbo.benchmarks.benchmark_definitions import BaseBenchmark
from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef


# ---------------------------------------------------------------------------
# Dataset loading helpers (cached at module level)
# ---------------------------------------------------------------------------

_DATASET_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _load_openml_dataset(
    dataset_id: int,
    *,
    max_rows: int | None = None,
    random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fetch (X, y) for an OpenML dataset id, with simple categorical encoding.

    First call hits the network and caches under ``~/.openml/``; subsequent
    calls hit the local cache. We additionally memoise the encoded arrays
    in-process so repeated benchmark instantiations within one run don't
    re-decode the dataset.
    """
    if dataset_id in _DATASET_CACHE:
        return _DATASET_CACHE[dataset_id]

    import openml  # type: ignore[import-not-found]
    from sklearn.preprocessing import LabelEncoder

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = openml.datasets.get_dataset(dataset_id, download_data=True)
        X_df, y_series, _, _ = ds.get_data(target=ds.default_target_attribute)

    # Encode categorical features as integer codes; impute missing with mode/0.
    X_df = X_df.copy()
    for col in X_df.columns:
        if X_df[col].dtype.name in ("category", "object"):
            X_df[col] = X_df[col].astype("category").cat.codes.astype(float)
        if X_df[col].isna().any():
            X_df[col] = X_df[col].fillna(0.0)
    X = X_df.to_numpy(dtype=np.float64)

    if y_series.dtype.name in ("category", "object"):
        y = LabelEncoder().fit_transform(y_series.astype(str))
    else:
        y = y_series.to_numpy()

    if max_rows is not None and X.shape[0] > max_rows:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(X.shape[0], size=max_rows, replace=False)
        X, y = X[idx], y[idx]

    _DATASET_CACHE[dataset_id] = (X, y)
    return X, y


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


class _LiveHPOBase(BaseBenchmark):
    """Common scaffolding for cross-validated live HPO benchmarks."""

    _DATASET_ID: int = 0
    _MAX_ROWS: int | None = None
    _N_SPLITS: int = 3
    _SCORING: str = "accuracy"

    def __init__(self, seed: int = 0) -> None:
        self._seed = seed
        self._cache: dict[tuple, float] = {}
        self.search_space: MixedVariableSearchSpace = self._build_search_space()

    # ---- subclass API --------------------------------------------------

    def _build_search_space(self) -> MixedVariableSearchSpace:
        raise NotImplementedError

    def _params_from_x(self, x: torch.Tensor) -> dict[str, Any]:
        raise NotImplementedError

    def _build_estimator(self, params: dict[str, Any]):
        raise NotImplementedError

    # ---- evaluation ----------------------------------------------------

    def _key(self, x: torch.Tensor) -> tuple:
        return tuple(round(float(v), 6) for v in x.tolist())

    def __call__(self, x: torch.Tensor) -> float:
        key = self._key(x)
        if key in self._cache:
            return self._cache[key]

        from sklearn.model_selection import StratifiedKFold, cross_val_score

        params = self._params_from_x(x)
        estimator = self._build_estimator(params)
        X_data, y_data = _load_openml_dataset(
            self._DATASET_ID, max_rows=self._MAX_ROWS, random_state=self._seed
        )

        cv = StratifiedKFold(n_splits=self._N_SPLITS, shuffle=True, random_state=self._seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_val_score(estimator, X_data, y_data, cv=cv, scoring=self._SCORING, n_jobs=1)
        result = -float(np.mean(scores))
        self._cache[key] = result
        return result


# ---------------------------------------------------------------------------
# SVM on OpenML credit-g (1000 rows)
# ---------------------------------------------------------------------------


class SVMOpenMLBenchmark(_LiveHPOBase):
    """RBF/poly/sigmoid SVC on OpenML 'credit-g' (dataset_id=31).

    4 dims: log10_C, log10_gamma (both continuous), kernel (categorical),
    degree (integer; only meaningful when kernel == 'poly' but always passed).
    """

    _DATASET_ID = 31  # credit-g
    _KERNELS = ["rbf", "poly", "sigmoid"]

    def _build_search_space(self) -> MixedVariableSearchSpace:
        return MixedVariableSearchSpace(
            variables=[
                VariableDef("log10_C", "continuous", bounds=(-6.0, 6.0)),
                VariableDef("log10_gamma", "continuous", bounds=(-6.0, 6.0)),
                VariableDef("kernel", "categorical", categories=self._KERNELS),
                VariableDef("degree", "integer", bounds=(2, 5)),
            ]
        )

    def _params_from_x(self, x: torch.Tensor) -> dict[str, Any]:
        return {
            "C": 10.0 ** float(x[0]),
            "gamma": 10.0 ** float(x[1]),
            "kernel": self._KERNELS[max(0, min(len(self._KERNELS) - 1, int(round(float(x[2])))))],
            "degree": int(round(float(x[3]))),
        }

    def _build_estimator(self, params: dict[str, Any]):
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC

        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("svc", SVC(**params, max_iter=2000)),
            ]
        )


# ---------------------------------------------------------------------------
# RandomForest on OpenML adult (subsampled to 5k)
# ---------------------------------------------------------------------------


class RandomForestOpenMLBenchmark(_LiveHPOBase):
    """sklearn RandomForestClassifier on OpenML 'adult' (dataset_id=1590)."""

    _DATASET_ID = 1590  # adult
    _MAX_ROWS = 5000
    _CRITERIA = ["gini", "entropy", "log_loss"]
    _BOOTSTRAP = ["true", "false"]

    def _build_search_space(self) -> MixedVariableSearchSpace:
        return MixedVariableSearchSpace(
            variables=[
                VariableDef("n_estimators", "integer", bounds=(10, 500)),
                VariableDef("max_depth", "integer", bounds=(1, 30)),
                VariableDef("min_samples_split", "continuous", bounds=(0.001, 0.5)),
                VariableDef("max_features", "continuous", bounds=(0.1, 1.0)),
                VariableDef("criterion", "categorical", categories=self._CRITERIA),
                VariableDef("bootstrap", "categorical", categories=self._BOOTSTRAP),
            ]
        )

    def _params_from_x(self, x: torch.Tensor) -> dict[str, Any]:
        return {
            "n_estimators": int(round(float(x[0]))),
            "max_depth": int(round(float(x[1]))),
            "min_samples_split": float(x[2]),
            "max_features": float(x[3]),
            "criterion": self._CRITERIA[max(0, min(len(self._CRITERIA) - 1, int(round(float(x[4])))))],
            "bootstrap": self._BOOTSTRAP[max(0, min(1, int(round(float(x[5])))))] == "true",
        }

    def _build_estimator(self, params: dict[str, Any]):
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(**params, random_state=self._seed, n_jobs=1)


# ---------------------------------------------------------------------------
# LightGBM on OpenML electricity (45k rows)
# ---------------------------------------------------------------------------


class LightGBMOpenMLBenchmark(_LiveHPOBase):
    """LightGBM classifier on OpenML 'electricity' (dataset_id=151)."""

    _DATASET_ID = 151  # electricity
    _MAX_ROWS = 10000  # 45k full -> subsample for speed
    _BOOSTING_TYPES = ["gbdt", "dart", "goss"]

    def _build_search_space(self) -> MixedVariableSearchSpace:
        return MixedVariableSearchSpace(
            variables=[
                VariableDef("log10_lr", "continuous", bounds=(-3.0, 0.0)),
                VariableDef("feature_fraction", "continuous", bounds=(0.1, 1.0)),
                VariableDef("bagging_fraction", "continuous", bounds=(0.1, 1.0)),
                VariableDef("log10_lambda_l2", "continuous", bounds=(-8.0, 1.0)),
                VariableDef("num_leaves", "integer", bounds=(4, 256)),
                VariableDef("min_data_in_leaf", "integer", bounds=(1, 200)),
                VariableDef("boosting_type", "categorical", categories=self._BOOSTING_TYPES),
            ]
        )

    def _params_from_x(self, x: torch.Tensor) -> dict[str, Any]:
        boosting = self._BOOSTING_TYPES[max(0, min(len(self._BOOSTING_TYPES) - 1, int(round(float(x[6])))))]
        params: dict[str, Any] = {
            "learning_rate": 10.0 ** float(x[0]),
            "feature_fraction": float(x[1]),
            "lambda_l2": 10.0 ** float(x[3]),
            "num_leaves": int(round(float(x[4]))),
            "min_data_in_leaf": int(round(float(x[5]))),
            "boosting_type": boosting,
        }
        # `goss` rejects bagging_fraction != 1.0; skip the kwarg in that case.
        if boosting != "goss":
            params["bagging_fraction"] = float(x[2])
            params["bagging_freq"] = 1
        return params

    def _build_estimator(self, params: dict[str, Any]):
        from lightgbm import LGBMClassifier  # type: ignore[import-untyped]

        return LGBMClassifier(
            **params,
            n_estimators=100,
            random_state=self._seed,
            verbosity=-1,
            n_jobs=1,
        )


# ---------------------------------------------------------------------------
# XGBoost on OpenML jasmine (~3000 rows)
# ---------------------------------------------------------------------------


class XGBoostOpenMLBenchmark(_LiveHPOBase):
    """XGBoost classifier on OpenML 'jasmine' (dataset_id=41143)."""

    _DATASET_ID = 41143  # jasmine

    def _build_search_space(self) -> MixedVariableSearchSpace:
        return MixedVariableSearchSpace(
            variables=[
                VariableDef("log10_eta", "continuous", bounds=(-3.0, 0.0)),
                VariableDef("subsample", "continuous", bounds=(0.1, 1.0)),
                VariableDef("colsample_bytree", "continuous", bounds=(0.1, 1.0)),
                VariableDef("log10_reg_lambda", "continuous", bounds=(-8.0, 1.0)),
                VariableDef("max_depth", "integer", bounds=(1, 15)),
                VariableDef("n_estimators", "integer", bounds=(10, 500)),
            ]
        )

    def _params_from_x(self, x: torch.Tensor) -> dict[str, Any]:
        return {
            "eta": 10.0 ** float(x[0]),
            "subsample": float(x[1]),
            "colsample_bytree": float(x[2]),
            "reg_lambda": 10.0 ** float(x[3]),
            "max_depth": int(round(float(x[4]))),
            "n_estimators": int(round(float(x[5]))),
        }

    def _build_estimator(self, params: dict[str, Any]):
        import xgboost as xgb  # type: ignore[import-untyped]

        return xgb.XGBClassifier(
            **params,
            tree_method="hist",
            eval_metric="logloss",
            verbosity=0,
            n_jobs=1,
            random_state=self._seed,
        )


__all__ = [
    "SVMOpenMLBenchmark",
    "RandomForestOpenMLBenchmark",
    "LightGBMOpenMLBenchmark",
    "XGBoostOpenMLBenchmark",
]
