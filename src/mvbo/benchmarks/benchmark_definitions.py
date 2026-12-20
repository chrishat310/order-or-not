"""Core benchmark class definitions used by the unified registry."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import torch
from botorch.test_functions.synthetic import Shekel

from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef


class BaseBenchmark(ABC):
    """Abstract base for benchmark functions."""

    search_space: MixedVariableSearchSpace

    @abstractmethod
    def __call__(self, x: torch.Tensor) -> float:
        """Evaluate at a single point x of shape (d,). Returns scalar (minimisation)."""
        ...

    def optimal_value(self) -> float | None:
        return None


class Ackley5Mixed(BaseBenchmark):
    """5D Ackley with 3 continuous dims and 2 binary categorical dims."""

    def __init__(self) -> None:
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("x0", "continuous", bounds=(-1.0, 1.0)),
                VariableDef("x1", "continuous", bounds=(-1.0, 1.0)),
                VariableDef("x2", "continuous", bounds=(-1.0, 1.0)),
                VariableDef("cat0", "categorical", categories=["0", "1"]),
                VariableDef("cat1", "categorical", categories=["0", "1"]),
            ]
        )

    def __call__(self, x: torch.Tensor) -> float:
        x0 = float(x[0])
        x1 = float(x[1])
        x2 = float(x[2])
        c0 = int(round(float(x[3])))
        c1 = int(round(float(x[4])))

        s0 = 1.0 if c0 == 0 else -1.0
        s1 = 1.0 if c1 == 0 else -1.0

        z = [s0 * x0, s1 * x1, x2]
        n = 3
        a, b, c = 20.0, 0.2, 2 * math.pi

        sum_sq = sum(zi ** 2 for zi in z)
        sum_cos = sum(math.cos(c * zi) for zi in z)
        val = (
            -a * math.exp(-b * math.sqrt(sum_sq / n))
            - math.exp(sum_cos / n)
            + a
            + math.e
        )
        return val

    def optimal_value(self) -> float:
        return 0.0


class Rosenbrock5Mixed(BaseBenchmark):
    """5D Rosenbrock with 3 continuous dims and 2 categorical dims."""

    _OFFSETS = [0.0, 0.5, 1.0, 1.5]

    def __init__(self) -> None:
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("x0", "continuous", bounds=(-2.0, 2.0)),
                VariableDef("x1", "continuous", bounds=(-2.0, 2.0)),
                VariableDef("x2", "continuous", bounds=(-2.0, 2.0)),
                VariableDef("cat0", "categorical", categories=["0", "1", "2", "3"]),
                VariableDef("cat1", "categorical", categories=["0", "1", "2", "3"]),
            ]
        )

    def __call__(self, x: torch.Tensor) -> float:
        x0 = float(x[0]) + self._OFFSETS[int(round(float(x[3])))]
        x1 = float(x[1]) + self._OFFSETS[int(round(float(x[4])))]
        x2 = float(x[2])

        z = [x0, x1, x2]
        val = sum(
            100.0 * (z[i + 1] - z[i] ** 2) ** 2 + (1 - z[i]) ** 2
            for i in range(len(z) - 1)
        )
        return val

    def optimal_value(self) -> float:
        return 0.0


class SVMBenchmark(BaseBenchmark):
    """SVM hyperparameter optimisation on the breast cancer dataset.

    `optimal_value()` deliberately returns None: the true best CV accuracy is
    not analytical, and computing "best-of-N random samples" would itself be
    a BO question. Reviewers should plot raw best-y instead of simple regret.
    """

    _KERNELS = ["rbf", "poly", "sigmoid"]

    def __init__(self) -> None:
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("log10_C", "continuous", bounds=(-6.0, 6.0)),
                VariableDef("log10_gamma", "continuous", bounds=(-6.0, 6.0)),
                VariableDef("kernel", "categorical", categories=self._KERNELS),
            ]
        )
        self._cache: dict[tuple, float] = {}
        self._data: tuple | None = None

    def _load_data(self):
        if self._data is None:
            from sklearn.datasets import load_breast_cancer
            data = load_breast_cancer()
            self._data = (data.data, data.target)
        return self._data

    def __call__(self, x: torch.Tensor) -> float:
        log10_C = float(x[0])
        log10_gamma = float(x[1])
        kernel_idx = int(round(float(x[2])))
        kernel_idx = max(0, min(kernel_idx, len(self._KERNELS) - 1))

        key = (round(log10_C, 6), round(log10_gamma, 6), kernel_idx)
        if key in self._cache:
            return self._cache[key]

        from sklearn.model_selection import cross_val_score
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC

        X_data, y_data = self._load_data()
        C = 10 ** log10_C
        gamma = 10 ** log10_gamma
        kernel = self._KERNELS[kernel_idx]

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("svc", SVC(C=C, gamma=gamma, kernel=kernel)),
        ])
        scores = cross_val_score(model, X_data, y_data, cv=5, scoring="accuracy")
        result = -float(scores.mean())
        self._cache[key] = result
        return result


class XGBoostBenchmark(BaseBenchmark):
    """XGBoost hyperparameter optimisation on the breast cancer dataset.

    `optimal_value()` returns None — see SVMBenchmark for the rationale.
    """

    _BOOSTERS = ["gbtree", "dart"]
    _SUBSAMPLE = ["uniform", "subsample"]

    def __init__(self) -> None:
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("log10_lr", "continuous", bounds=(-4.0, 0.0)),
                VariableDef("max_depth", "integer", bounds=(2, 10)),
                VariableDef("log10_n_est", "integer", bounds=(1, 3)),
                VariableDef("booster", "categorical", categories=self._BOOSTERS),
                VariableDef("subsample_method", "categorical", categories=self._SUBSAMPLE),
            ]
        )
        self._cache: dict[tuple, float] = {}
        self._data: tuple | None = None

    def _load_data(self):
        if self._data is None:
            from sklearn.datasets import load_breast_cancer
            data = load_breast_cancer()
            self._data = (data.data, data.target)
        return self._data

    def __call__(self, x: torch.Tensor) -> float:
        log10_lr = float(x[0])
        max_depth = int(round(float(x[1])))
        log10_n_est = int(round(float(x[2])))
        booster_idx = int(round(float(x[3])))
        subsample_idx = int(round(float(x[4])))

        booster_idx = max(0, min(booster_idx, len(self._BOOSTERS) - 1))
        subsample_idx = max(0, min(subsample_idx, len(self._SUBSAMPLE) - 1))

        key = (round(log10_lr, 6), max_depth, log10_n_est, booster_idx, subsample_idx)
        if key in self._cache:
            return self._cache[key]

        try:
            import xgboost as xgb
        except ImportError as exc:
            raise ImportError("xgboost is required for XGBoostBenchmark.") from exc

        from sklearn.model_selection import cross_val_score

        X_data, y_data = self._load_data()
        lr = 10 ** log10_lr
        n_estimators = int(round(10 ** log10_n_est))
        booster = self._BOOSTERS[booster_idx]

        model = xgb.XGBClassifier(
            learning_rate=lr,
            max_depth=max_depth,
            n_estimators=n_estimators,
            booster=booster,
            use_label_encoder=False,
            eval_metric="logloss",
            verbosity=0,
        )
        scores = cross_val_score(model, X_data, y_data, cv=5, scoring="accuracy")
        result = -float(scores.mean())
        self._cache[key] = result
        return result


class CrossedBarrelBenchmark(BaseBenchmark):
    """Tabular crossed-barrel benchmark from PV-Lab's Benchmarking repository."""

    DATASET_URL = (
        "https://raw.githubusercontent.com/PV-Lab/Benchmarking/main/"
        "datasets/Crossed%20barrel_dataset.csv"
    )
    # Shipped copy so cluster COMPUTE nodes (no internet — only login nodes have it)
    # can load the table. Resolution order: explicit dataset_url > local file > URL.
    LOCAL_PATH = Path(__file__).resolve().parent / "data" / "crossed_barrel.csv"

    def __init__(self, dataset_url: str | None = None, ordinal: bool = False) -> None:
        """``ordinal=True`` declares n/theta/r/t as ORDERED integer-index dims
        ([0, K-1]) instead of unordered categoricals. The four design variables
        (bar count, twist angle, radius, thickness) are physically ordered scalars,
        so the ordinal form is the faithful representation: it keeps the ordering,
        snaps proposals to the grid via integer rounding, and avoids the TabPFN
        ``categorical_features_indices`` pathway. ``__call__`` is unchanged — it
        already treats inputs as indices into the sorted value lists.
        """
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("pandas is required for CrossedBarrelBenchmark.") from exc

        if dataset_url is not None:
            src = dataset_url
        elif self.LOCAL_PATH.exists():
            src = str(self.LOCAL_PATH)
        else:
            src = self.DATASET_URL
        df = pd.read_csv(src)
        required = {"n", "theta", "r", "t", "toughness"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(
                f"Crossed barrel dataset is missing columns: {sorted(missing)}"
            )

        grouped = (
            df[["n", "theta", "r", "t", "toughness"]]
            .groupby(["n", "theta", "r", "t"], as_index=False)["toughness"]
            .mean()
        )

        self._n_vals = sorted(grouped["n"].astype(float).unique().tolist())
        self._theta_vals = sorted(grouped["theta"].astype(float).unique().tolist())
        self._r_vals = sorted(grouped["r"].astype(float).unique().tolist())
        self._t_vals = sorted(grouped["t"].astype(float).unique().tolist())

        if ordinal:
            self.search_space = MixedVariableSearchSpace(
                variables=[
                    VariableDef("n", "integer", bounds=(0.0, len(self._n_vals) - 1)),
                    VariableDef("theta", "integer", bounds=(0.0, len(self._theta_vals) - 1)),
                    VariableDef("r", "integer", bounds=(0.0, len(self._r_vals) - 1)),
                    VariableDef("t", "integer", bounds=(0.0, len(self._t_vals) - 1)),
                ]
            )
        else:
            self.search_space = MixedVariableSearchSpace(
                variables=[
                    VariableDef("n", "categorical", categories=[str(v) for v in self._n_vals]),
                    VariableDef("theta", "categorical", categories=[str(v) for v in self._theta_vals]),
                    VariableDef("r", "categorical", categories=[str(v) for v in self._r_vals]),
                    VariableDef("t", "categorical", categories=[str(v) for v in self._t_vals]),
                ]
            )

        self._lookup: dict[tuple[float, float, float, float], float] = {
            (float(row.n), float(row.theta), float(row.r), float(row.t)): float(row.toughness)
            for row in grouped.itertuples(index=False)
        }
        self._configs = torch.tensor(list(self._lookup.keys()), dtype=torch.float64)
        self._best_toughness = max(self._lookup.values())

    def __call__(self, x: torch.Tensor) -> float:
        n_idx = max(0, min(int(round(float(x[0]))), len(self._n_vals) - 1))
        theta_idx = max(0, min(int(round(float(x[1]))), len(self._theta_vals) - 1))
        r_idx = max(0, min(int(round(float(x[2]))), len(self._r_vals) - 1))
        t_idx = max(0, min(int(round(float(x[3]))), len(self._t_vals) - 1))

        key = (
            self._n_vals[n_idx],
            self._theta_vals[theta_idx],
            self._r_vals[r_idx],
            self._t_vals[t_idx],
        )
        if key not in self._lookup:
            # The table is not fully factorial; snap to nearest feasible row.
            q = torch.tensor(key, dtype=torch.float64)
            nearest_idx = torch.argmin(torch.sum(torch.abs(self._configs - q), dim=1)).item()
            key = tuple(float(v) for v in self._configs[nearest_idx].tolist())

        return -self._lookup[key]

    def optimal_value(self) -> float:
        return -self._best_toughness


class CoCaBOFun3CBenchmark(BaseBenchmark):
    """Built-in CoCaBO Fun3C-style 5D benchmark (2 continuous + 3 categorical)."""

    def __init__(self) -> None:
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("x0", "continuous", bounds=(-1.0, 1.0)),
                VariableDef("x1", "continuous", bounds=(-1.0, 1.0)),
                VariableDef("c0", "categorical", categories=["0", "1", "2"]),
                VariableDef("c1", "categorical", categories=["0", "1", "2"]),
                VariableDef("c2", "categorical", categories=["0", "1", "2"]),
            ]
        )

    def __call__(self, x: torch.Tensor) -> float:
        x0 = float(x[0])
        x1 = float(x[1])
        c0 = max(0, min(2, int(round(float(x[2])))))
        c1 = max(0, min(2, int(round(float(x[3])))))
        c2 = max(0, min(2, int(round(float(x[4])))))

        shifts0 = (-0.35, 0.0, 0.35)
        shifts1 = (0.30, 0.0, -0.30)
        weights = (0.15, 0.0, 0.15)

        z0 = x0 + shifts0[c0]
        z1 = x1 + shifts1[c1]
        interaction = weights[c2] * (z0 - z1) ** 2

        return (
            z0**2
            + z1**2
            + 0.4 * math.sin(3.0 * z0)
            + 0.4 * math.cos(4.0 * z1)
            + interaction
        )


PESTCONTROL_N_CHOICE = 5
PESTCONTROL_N_STAGES = 25


def _pest_spread(curr_pest_frac, spread_rate, control_rate, apply_control):
    if apply_control:
        next_pest_frac = (1.0 - control_rate) * curr_pest_frac
    else:
        next_pest_frac = spread_rate * (1 - curr_pest_frac) + curr_pest_frac
    return next_pest_frac


def _pest_control_score(x, seed=0):
    """Ported from Oh et al. (2019) COMBO's pest-control simulator.

    Byte-for-byte identical to the reference except that every
    ``np.random.beta`` draw is replaced with ``rng.beta`` on a LOCAL
    ``np.random.RandomState(seed)`` — the reference draws from the global,
    unseeded numpy RNG, which is both non-reproducible and mutates shared
    state.
    """
    rng = np.random.RandomState(seed)
    U = 0.1
    n_stages = x.size
    n_simulations = 100
    init_pest_frac_alpha = 1.0
    init_pest_frac_beta = 30.0
    spread_alpha = 1.0
    spread_beta = 17.0 / 3.0
    control_alpha = 1.0
    control_price_max_discount = {1: 0.2, 2: 0.3, 3: 0.3, 4: 0.0}
    tolerance_develop_rate = {1: 1.0 / 7.0, 2: 2.5 / 7.0, 3: 2.0 / 7.0, 4: 0.5 / 7.0}
    control_price = {1: 1.0, 2: 0.8, 3: 0.7, 4: 0.5}
    control_beta = {1: 2.0 / 7.0, 2: 3.0 / 7.0, 3: 3.0 / 7.0, 4: 5.0 / 7.0}
    payed_price_sum = 0
    above_threshold = 0
    init_pest_frac = rng.beta(init_pest_frac_alpha, init_pest_frac_beta, size=(n_simulations,))
    curr_pest_frac = init_pest_frac
    for i in range(n_stages):
        spread_rate = rng.beta(spread_alpha, spread_beta, size=(n_simulations,))
        do_control = x[i] > 0
        if do_control:
            control_rate = rng.beta(control_alpha, control_beta[x[i]], size=(n_simulations,))
            next_pest_frac = _pest_spread(curr_pest_frac, spread_rate, control_rate, True)
            control_beta[x[i]] += tolerance_develop_rate[x[i]] / float(n_stages)
            payed_price = control_price[x[i]] * (1.0 - control_price_max_discount[x[i]] / float(n_stages) * float(np.sum(x == x[i])))
        else:
            next_pest_frac = _pest_spread(curr_pest_frac, spread_rate, 0, False)
            payed_price = 0
        payed_price_sum += payed_price
        above_threshold += np.mean(curr_pest_frac > U)
        curr_pest_frac = next_pest_frac
    return payed_price_sum + above_threshold


class PestControlBenchmark(BaseBenchmark):
    """25-stage pest-control combinatorial benchmark (Oh et al. 2019, COMBO).

    Each of the 25 growing stages is assigned one action from a 5-way
    categorical choice: 0 = no control, 1-4 = a pesticide type (differing in
    cost, effectiveness, and resistance build-up rate). The score sums the
    pesticide cost paid across stages with a penalty for stages where the
    simulated pest-population fraction exceeds a fixed threshold, evaluated
    via an inner Monte Carlo simulation with ``n_simulations=100`` draws.
    MINIMISATION; pure discrete search space (25 categorical dims, no
    continuous dims).

    The reference COMBO implementation draws from the global, unseeded numpy
    RNG inside the simulator, so repeated calls at the same x are NOT
    reproducible. ``_pest_control_score`` reseeds a local
    ``np.random.RandomState(0)`` on every call instead, making ``__call__`` a
    deterministic function of x (required for BO reproducibility) while
    leaving the simulation itself untouched.

    Reference: C. Oh, J. M. Tomczak, E. Gavves, M. Welling, "Combinatorial
    Bayesian Optimization using the Graph Cartesian Product," NeurIPS 2019.
    https://arxiv.org/abs/1902.00448
    """

    def __init__(self) -> None:
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef(f"s{i}", "categorical", categories=["0", "1", "2", "3", "4"])
                for i in range(PESTCONTROL_N_STAGES)
            ]
        )

    def __call__(self, x: torch.Tensor) -> float:
        actions = np.array(
            [
                max(0, min(PESTCONTROL_N_CHOICE - 1, int(round(float(x[i])))))
                for i in range(PESTCONTROL_N_STAGES)
            ],
            dtype=int,
        )
        return float(_pest_control_score(actions))


class SFUCategoricalBenchmark(BaseBenchmark):
    """Pure-categorical SFU Ackley / Rastrigin / Schwefel (MCBO nominal form).

    Faithful, self-contained reimplementation of MCBO's nominal SFU synthetic
    tasks (``MCBO/mcbo/tasks/synthetic/sfu/``): each of the ``n_dims``
    dimensions is an unordered ``n_categories``-way categorical whose selected
    index is mapped onto an equally-spaced grid,
    ``np.linspace(lb, ub, n_categories)``, over the function's standard SFU
    (Surjanovic & Bingham) bounds, and the standard continuous formula is then
    evaluated on the resulting length-``n_dims`` vector of real grid values.
    With the default ``n_dims=20, n_categories=4`` this reproduces MCBO's
    pure-categorical Ackley/Rastrigin/Schwefel home benchmarks used by the
    discrete-native MCBO baselines (CoCaBO, Casmopolitan, BODi, ...) — values
    identical to MCBO's nominal SFU tasks. MINIMISATION; deterministic (no
    RNG).

    Reference: K. Dreczkowski, A. Grosnit, H. Bou Ammar, "Framework and
    Benchmarks for Combinatorial and Mixed-variable Bayesian Optimization,"
    NeurIPS 2023 (MCBO). https://arxiv.org/abs/2306.09803
    """

    _BOUNDS = {
        "ackley": (-32.768, 32.768),
        "rastrigin": (-5.12, 5.12),
        "schwefel": (-500.0, 500.0),
    }

    def __init__(self, function_name: str, n_dims: int = 20, n_categories: int = 4) -> None:
        if function_name not in self._BOUNDS:
            raise ValueError(
                f"Unknown SFU function {function_name!r}. Available: {sorted(self._BOUNDS)}"
            )
        self.function_name = function_name
        self.n_dims = n_dims
        self.n_categories = n_categories
        self.lb, self.ub = self._BOUNDS[function_name]
        self.grid = np.linspace(self.lb, self.ub, n_categories)

        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef(
                    f"c{i}",
                    "categorical",
                    categories=[str(k) for k in range(n_categories)],
                )
                for i in range(n_dims)
            ]
        )

    def __call__(self, x: torch.Tensor) -> float:
        idx = [
            max(0, min(self.n_categories - 1, int(round(float(x[i])))))
            for i in range(self.n_dims)
        ]
        z = [float(self.grid[k]) for k in idx]

        if self.function_name == "ackley":
            return self._ackley(z)
        if self.function_name == "rastrigin":
            return self._rastrigin(z)
        return self._schwefel(z)

    @staticmethod
    def _ackley(z: list[float]) -> float:
        n = len(z)
        a, b, c = 20.0, 0.2, 2 * math.pi
        sum_sq = sum(zi ** 2 for zi in z)
        sum_cos = sum(math.cos(c * zi) for zi in z)
        return float(
            -a * math.exp(-b * math.sqrt(sum_sq / n))
            - math.exp(sum_cos / n)
            + a
            + math.e
        )

    @staticmethod
    def _rastrigin(z: list[float]) -> float:
        d = len(z)
        return float(10.0 * d + sum(zi ** 2 - 10.0 * math.cos(2 * math.pi * zi) for zi in z))

    @staticmethod
    def _schwefel(z: list[float]) -> float:
        d = len(z)
        return float(418.9829 * d - sum(zi * math.sin(math.sqrt(abs(zi))) for zi in z))


class BBOBMixint10DBenchmark(BaseBenchmark):
    """Built-in BBOB-mixint-style 10D benchmark (5 integer + 5 continuous)."""

    def __init__(self) -> None:
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("i0", "integer", bounds=(0, 20)),
                VariableDef("i1", "integer", bounds=(0, 20)),
                VariableDef("i2", "integer", bounds=(0, 20)),
                VariableDef("i3", "integer", bounds=(0, 20)),
                VariableDef("i4", "integer", bounds=(0, 20)),
                VariableDef("x5", "continuous", bounds=(-5.0, 5.0)),
                VariableDef("x6", "continuous", bounds=(-5.0, 5.0)),
                VariableDef("x7", "continuous", bounds=(-5.0, 5.0)),
                VariableDef("x8", "continuous", bounds=(-5.0, 5.0)),
                VariableDef("x9", "continuous", bounds=(-5.0, 5.0)),
            ]
        )

    def __call__(self, x: torch.Tensor) -> float:
        int_part = [(int(round(float(x[i]))) - 10) / 2.0 for i in range(5)]
        cont_part = [float(x[i]) for i in range(5, 10)]
        z = int_part + cont_part
        n = len(z)
        rastrigin = 10.0 * n + sum(zi**2 - 10.0 * math.cos(2.0 * math.pi * zi) for zi in z)

        # Lightweight mixed coupling to keep the discrete block relevant.
        coupling = 0.05 * (sum(int_part) - sum(cont_part) / 2.0) ** 2
        return rastrigin + coupling

    def optimal_value(self) -> float:
        # Rastrigin minimum is 0 at z = 0; with int_i = 10 (centre of [0,20])
        # and cont_i = 0 the coupling term is also 0.
        return 0.0


# ---------------------------------------------------------------------------
# Janet Qian's ordinal cells (Fig 3.2, PFNs4BO-Janet), ported verbatim.
#
# Formulas / bounds / VariableDef types are copy-pasted byte-identical from
# `janet-benchmarks/janet_benchmarks.py` (source: rosenyu304/PFNs4BO-Janet's
# `benchmarks.py`). Only the imports were adapted: `BaseBenchmark` is this
# module's own class (no import needed), and `MixedVariableSearchSpace` /
# `VariableDef` are already imported at the top of this file.
# ---------------------------------------------------------------------------

class JanetGoldstein(BaseBenchmark):
    """Goldstein-Price (Janet's mixed: 1 cont [-2,2] + 1 int {-2..2}).

    Standard form (positive, all summed). Min = 3 at (0, -1).
    """

    def __init__(self) -> None:
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("x1", "continuous", bounds=(-2.0, 2.0)),
                VariableDef("x2", "integer", bounds=(-2, 2)),
            ]
        )
        self.n_evals = 0

    def __call__(self, x: torch.Tensor) -> float:
        x1, x2 = float(x[0]), float(x[1])
        fx = (
            (1 + (x1 + x2 + 1) ** 2
             * (19 - 14 * x1 + 3 * x1 ** 2 - 14 * x2 + 6 * x1 * x2 + 3 * x2 ** 2))
            * (30 + (2 * x1 - 3 * x2) ** 2
               * (18 - 32 * x1 + 12 * x1 ** 2 + 48 * x2 - 36 * x1 * x2 + 27 * x2 ** 2))
        )
        self.n_evals += 1
        return float(fx)


class JanetShekel(BaseBenchmark):
    """Shekel (Janet's: 4D mixed, 2 cont [0,10]^2 + 2 int range(11)).

    BoTorch's Shekel() = the minimisation form. Min ~= -10.5 (Shekel-10).
    """

    _F = Shekel()  # default m=10

    def __init__(self) -> None:
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("c1", "integer", bounds=(0, 10)),
                VariableDef("c2", "integer", bounds=(0, 10)),
                VariableDef("x1", "continuous", bounds=(0.0, 10.0)),
                VariableDef("x2", "continuous", bounds=(0.0, 10.0)),
            ]
        )
        self.n_evals = 0

    def __call__(self, x: torch.Tensor) -> float:
        pt = torch.tensor(
            [[float(round(float(x[0]))), float(round(float(x[1]))), float(x[2]), float(x[3])]],
            dtype=torch.float64,
        )
        self.n_evals += 1
        return float(self._F(pt).item())


__all__ = [
    "BaseBenchmark",
    "Ackley5Mixed",
    "Rosenbrock5Mixed",
    "SVMBenchmark",
    "XGBoostBenchmark",
    "CrossedBarrelBenchmark",
    "CoCaBOFun3CBenchmark",
    "BBOBMixint10DBenchmark",
    "PestControlBenchmark",
    "SFUCategoricalBenchmark",
    "JanetGoldstein",
    "JanetShekel",
]
