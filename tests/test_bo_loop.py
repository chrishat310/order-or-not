"""End-to-end tests for the BO loop.

Verifies that the GP baseline runs end-to-end on the 2D continuous Branin
function, then smoke-tests the mixed-variable BraninWithCategoricals.
"""

import math

import pytest
import torch

from mvbo.surrogates.base import BaseSurrogate


class TestBOLoopGPContinuous:
    """GP + EI on pure-continuous 2D Branin (no categorical variables)."""

    def test_bo_runs_and_improves(self):
        from mvbo.bo_loop import BayesianOptimizationLoop, BOConfig
        from mvbo.surrogates.gp_surrogate import GPSurrogate
        from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef

        search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("x1", "continuous", bounds=(-5.0, 10.0)),
                VariableDef("x2", "continuous", bounds=(0.0, 15.0)),
            ]
        )

        def branin(x: torch.Tensor) -> float:
            x1, x2 = float(x[0]), float(x[1])
            a, b, c, r, s, t = 1, 5.1 / (4 * math.pi**2), 5 / math.pi, 6, 10, 1 / (8 * math.pi)
            return a * (x2 - b * x1**2 + c * x1 - r) ** 2 + s * (1 - t) * math.cos(x1) + s

        config = BOConfig(n_init=5, n_iterations=10, n_candidates=200, seed=42)
        loop = BayesianOptimizationLoop(
            surrogate=GPSurrogate(),
            search_space=search_space,
            objective_fn=branin,
            config=config,
        )
        result = loop.run()

        assert result.X_all.shape == (15, 2)
        assert result.y_all.shape == (15,)
        assert len(result.best_values) == 11  # init + 10 iters
        assert result.best_y < 10.0  # Branin global min ~0.4, should find something reasonable
        # Best value should be monotonically non-increasing
        for i in range(1, len(result.best_values)):
            assert result.best_values[i] <= result.best_values[i - 1] + 1e-9

    def test_result_best_x_shape(self):
        from mvbo.bo_loop import BayesianOptimizationLoop, BOConfig
        from mvbo.surrogates.gp_surrogate import GPSurrogate
        from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef

        search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("x1", "continuous", bounds=(0.0, 1.0)),
                VariableDef("x2", "continuous", bounds=(0.0, 1.0)),
            ]
        )

        config = BOConfig(n_init=4, n_iterations=3, n_candidates=100, seed=0)
        loop = BayesianOptimizationLoop(
            surrogate=GPSurrogate(),
            search_space=search_space,
            objective_fn=lambda x: float((x**2).sum()),
            config=config,
        )
        result = loop.run()
        assert result.best_x is not None
        assert result.best_x.shape == (2,)


class TestBOLoopGPMixedVariable:
    """Smoke test: GP + EI on BraninWithCategoricals."""

    def test_mixed_bo_runs(self):
        from mvbo.benchmarks.synthetic import BraninWithCategoricals
        from mvbo.bo_loop import BayesianOptimizationLoop, BOConfig
        from mvbo.surrogates.gp_surrogate import GPSurrogate

        benchmark = BraninWithCategoricals()
        config = BOConfig(n_init=5, n_iterations=5, n_candidates=100, seed=0)
        loop = BayesianOptimizationLoop(
            surrogate=GPSurrogate(),
            search_space=benchmark.search_space,
            objective_fn=benchmark,
            config=config,
        )
        result = loop.run()
        assert result.X_all.shape[1] == 3  # x1, x2, category
        assert result.y_all.shape[0] == 10  # 5 init + 5 iters

    def test_plain_gp_uses_botorch_optimizer(self, monkeypatch):
        from mvbo.benchmarks.synthetic import BraninWithCategoricals
        from mvbo.bo_loop import BayesianOptimizationLoop, BOConfig
        from mvbo.surrogates.gp_surrogate import GPSurrogate

        benchmark = BraninWithCategoricals()
        optimizer_calls = {"botorch_acqf": []}

        def fake_optimizer(self, acquisition_fn, surrogate, search_space, batch_size=1, **kwargs):
            optimizer_calls["botorch_acqf"].append(kwargs.get("botorch_acqf"))
            return search_space.sample_random(batch_size)

        monkeypatch.setattr("mvbo.bo_loop.AcquisitionOptimizer.optimize", fake_optimizer)

        config = BOConfig(
            n_init=5,
            n_iterations=1,
            n_candidates=64,
            candidate_sampler="botorch_mixed",
            seed=0,
        )
        loop = BayesianOptimizationLoop(
            surrogate=GPSurrogate(),
            search_space=benchmark.search_space,
            objective_fn=benchmark,
            config=config,
        )
        result = loop.run()

        assert optimizer_calls["botorch_acqf"]
        assert optimizer_calls["botorch_acqf"][0] is not None
        assert result.X_all.shape[0] == 6

    def test_gp_plus_falls_back_to_local_optimizer(self, monkeypatch):
        from mvbo.benchmarks.synthetic import BraninWithCategoricals
        from mvbo.bo_loop import BayesianOptimizationLoop, BOConfig
        from mvbo.surrogates.gp_surrogate import GPSurrogate

        benchmark = BraninWithCategoricals()
        optimizer_calls = {"botorch_acqf": []}

        def fake_local_optimize(self, acquisition_fn, surrogate, search_space, batch_size=1, **kwargs):
            optimizer_calls["botorch_acqf"].append(kwargs.get("botorch_acqf"))
            return search_space.sample_random(batch_size)

        monkeypatch.setattr("mvbo.bo_loop.AcquisitionOptimizer.optimize", fake_local_optimize)

        config = BOConfig(
            n_init=5,
            n_iterations=1,
            n_candidates=64,
            candidate_sampler="botorch_mixed",
            seed=0,
        )
        loop = BayesianOptimizationLoop(
            surrogate=GPSurrogate(use_manifold_learning=True, embedding_type="deterministic"),
            search_space=benchmark.search_space,
            objective_fn=benchmark,
            config=config,
        )
        result = loop.run()

        assert optimizer_calls["botorch_acqf"]
        assert optimizer_calls["botorch_acqf"][0] is None
        assert result.X_all.shape[0] == 6

    def test_tabpfn_botorch_pfn_uses_botorch_optimizer(self, monkeypatch):
        pytest.importorskip("pfns", reason="needs the optional tabpfn-botorch extra")
        from mvbo.benchmarks.synthetic import BraninWithCategoricals
        from mvbo.bo_loop import BayesianOptimizationLoop, BOConfig
        from mvbo.surrogates.tabpfn_surrogate import TabPFNSurrogate

        benchmark = BraninWithCategoricals()
        optimizer_calls = {"botorch_acqf": []}

        def fake_optimizer(self, acquisition_fn, surrogate, search_space, batch_size=1, **kwargs):
            optimizer_calls["botorch_acqf"].append(kwargs.get("botorch_acqf"))
            return search_space.sample_random(batch_size)

        monkeypatch.setattr("mvbo.bo_loop.AcquisitionOptimizer.optimize", fake_optimizer)

        config = BOConfig(
            n_init=5,
            n_iterations=1,
            n_candidates=64,
            candidate_sampler="botorch_mixed",
            seed=0,
        )
        loop = BayesianOptimizationLoop(
            surrogate=TabPFNSurrogate(device="cpu", backend="botorch_pfn"),
            search_space=benchmark.search_space,
            objective_fn=benchmark,
            config=config,
        )
        result = loop.run()

        assert optimizer_calls["botorch_acqf"]
        assert optimizer_calls["botorch_acqf"][0] is not None
        assert result.X_all.shape[0] == 6

    def test_tabpfn_botorch_pfn_with_botorch_sampler(self, monkeypatch):
        """Test TabPFN PFN backend with optimize_acqf (botorch sampler, not mixed)."""
        pytest.importorskip("pfns", reason="needs the optional tabpfn-botorch extra")
        from mvbo.benchmarks.synthetic import BraninWithCategoricals
        from mvbo.bo_loop import BayesianOptimizationLoop, BOConfig
        from mvbo.surrogates.tabpfn_surrogate import TabPFNSurrogate

        benchmark = BraninWithCategoricals()
        optimizer_calls = {"sampler_type": []}

        def fake_optimizer(self, acquisition_fn, surrogate, search_space, batch_size=1, **kwargs):
            # Track which optimizer method was called
            sampler = getattr(self, "sampler", None)
            optimizer_calls["sampler_type"].append(sampler)
            return search_space.sample_random(batch_size)

        monkeypatch.setattr("mvbo.acquisitions.optimizer.AcquisitionOptimizer.optimize", fake_optimizer)

        config = BOConfig(
            n_init=5,
            n_iterations=1,
            n_candidates=64,
            candidate_sampler="botorch",
            seed=0,
        )
        loop = BayesianOptimizationLoop(
            surrogate=TabPFNSurrogate(device="cpu", backend="botorch_pfn"),
            search_space=benchmark.search_space,
            objective_fn=benchmark,
            config=config,
        )
        result = loop.run()

        assert optimizer_calls["sampler_type"]
        assert optimizer_calls["sampler_type"][0] == "botorch"
        assert result.X_all.shape[0] == 6


class TestSearchSpace:
    def test_sample_random_shape(self):
        from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef
        space = MixedVariableSearchSpace(
            variables=[
                VariableDef("x1", "continuous", bounds=(0.0, 1.0)),
                VariableDef("n", "integer", bounds=(1, 5)),
                VariableDef("c", "categorical", categories=["A", "B", "C"]),
            ]
        )
        X = space.sample_random(20)
        assert X.shape == (20, 3)
        # Continuous: in bounds
        assert (X[:, 0] >= 0.0).all() and (X[:, 0] <= 1.0).all()
        # Integer: integers in [1, 5]
        assert (X[:, 1] >= 1).all() and (X[:, 1] <= 5).all()
        assert (X[:, 1] == X[:, 1].round()).all()
        # Categorical: indices in [0, 2]
        assert (X[:, 2] >= 0).all() and (X[:, 2] <= 2).all()

    def test_dim_property(self):
        from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef
        space = MixedVariableSearchSpace(
            variables=[
                VariableDef("x", "continuous", bounds=(0.0, 1.0)),
                VariableDef("c", "categorical", categories=["A", "B"]),
            ]
        )
        assert space.dim == 2
        assert space.continuous_dims == [0]
        assert space.categorical_dims == [1]
        assert space.cat_cardinalities == [2]


class _QuadraticSurrogate(BaseSurrogate):
    """Simple deterministic surrogate for optimizer-path testing."""

    def __init__(self) -> None:
        self._is_fitted = False

    def fit(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        cat_dims: list[int] | None = None,
        cat_cardinalities: list[int] | None = None,
        int_dims: list[int] | None = None,
        int_cardinalities: list[int] | None = None,
    ) -> None:
        self._is_fitted = True

    def predict(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x0 = X[:, 0]
        x1 = X[:, 1]
        cat = X[:, 2]
        mean = (x0 - 0.25).pow(2) + (x1 - 0.75).pow(2) + 0.2 * (cat - 1.0).pow(2)
        variance = torch.full_like(mean, 0.05)
        return mean, variance


class TestBOLoopMixedOptimizerNonGP:
    def test_botorch_mixed_runs_for_non_gp_surrogate(self):
        from mvbo.bo_loop import BOConfig, BayesianOptimizationLoop
        from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef

        search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("x1", "continuous", bounds=(0.0, 1.0)),
                VariableDef("x2", "continuous", bounds=(0.0, 1.0)),
                VariableDef("c", "categorical", categories=["A", "B", "C"]),
            ]
        )

        def objective_fn(x: torch.Tensor) -> float:
            return float((x[0] - 0.25) ** 2 + (x[1] - 0.75) ** 2 + 0.2 * (x[2] - 1.0) ** 2)

        config = BOConfig(
            n_init=4,
            n_iterations=3,
            n_candidates=32,
            candidate_sampler="botorch_mixed",
            seed=0,
            acquisition="ei",
        )
        loop = BayesianOptimizationLoop(
            surrogate=_QuadraticSurrogate(),
            search_space=search_space,
            objective_fn=objective_fn,
            config=config,
        )
        result = loop.run()

        assert result.X_all.shape == (7, 3)
        assert result.y_all.shape == (7,)
        assert (result.X_all[:, 2] == result.X_all[:, 2].round()).all()
        assert (result.X_all[:, 2] >= 0).all() and (result.X_all[:, 2] <= 2).all()

