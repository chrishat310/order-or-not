"""Tests for surrogate models.

Verifies the GP baseline end-to-end on a 2D continuous Branin function,
then checks the interface on a mixed-variable problem.
"""

import math

import pytest
import torch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def branin(x: torch.Tensor) -> torch.Tensor:
    """Standard 2D Branin (minimisation). Accepts (n, 2) or (2,) tensor."""
    if x.dim() == 1:
        x = x.unsqueeze(0)
    x1, x2 = x[:, 0], x[:, 1]
    a, b, c, r, s, t = 1.0, 5.1 / (4 * math.pi**2), 5 / math.pi, 6.0, 10.0, 1 / (8 * math.pi)
    val = a * (x2 - b * x1**2 + c * x1 - r) ** 2 + s * (1 - t) * torch.cos(x1) + s
    return val.squeeze()


def make_branin_data(n: int = 20, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    X = torch.rand(n, 2, dtype=torch.float64)
    X[:, 0] = X[:, 0] * 15 - 5   # x1 in [-5, 10]
    X[:, 1] = X[:, 1] * 15        # x2 in [0, 15]
    y = branin(X)
    return X, y


# ---------------------------------------------------------------------------
# GP Surrogate tests
# ---------------------------------------------------------------------------

class TestGPSurrogate:
    def test_fit_and_predict_shape(self):
        from mvbo.surrogates.gp_surrogate import GPSurrogate
        X_train, y_train = make_branin_data(n=20)
        gp = GPSurrogate()
        gp.fit(X_train, y_train)
        assert gp.is_fitted()

        X_test, _ = make_branin_data(n=5, seed=99)
        mean, var = gp.predict(X_test)
        assert mean.shape == (5,)
        assert var.shape == (5,)
        assert (var >= 0).all(), "Variance must be non-negative."

    def test_predict_without_fit_raises(self):
        from mvbo.surrogates.gp_surrogate import GPSurrogate
        gp = GPSurrogate()
        X_test = torch.rand(3, 2, dtype=torch.float64)
        with pytest.raises(RuntimeError):
            gp.predict(X_test)

    def test_predict_mean_reasonable(self):
        """GP mean should be roughly in the range of training targets."""
        from mvbo.surrogates.gp_surrogate import GPSurrogate
        X_train, y_train = make_branin_data(n=30)
        gp = GPSurrogate()
        gp.fit(X_train, y_train)

        X_test, y_test = make_branin_data(n=10, seed=42)
        mean, _ = gp.predict(X_test)
        # Mean prediction should not be wildly off (within 3x range of true values)
        y_range = float(y_train.max() - y_train.min())
        errors = (mean - y_test.to(mean.dtype)).abs()
        assert float(errors.mean()) < 3 * y_range, "GP mean predictions seem unreasonable."

    def test_fit_with_categorical_dims(self):
        """GP with categorical dims should use MixedSingleTaskGP and not crash."""
        from mvbo.surrogates.gp_surrogate import GPSurrogate
        torch.manual_seed(0)
        X = torch.rand(15, 3, dtype=torch.float64)
        X[:, 2] = torch.randint(0, 3, (15,)).double()  # categorical col
        y = branin(X[:, :2])

        gp = GPSurrogate()
        gp.fit(X, y, cat_dims=[2], cat_cardinalities=[3])
        assert gp.is_fitted()

        X_test = torch.rand(5, 3, dtype=torch.float64)
        X_test[:, 2] = torch.randint(0, 3, (5,)).double()
        mean, var = gp.predict(X_test)
        assert mean.shape == (5,)
        assert (var >= 0).all()

    def test_predict_distribution_returns_none(self):
        """GPSurrogate.predict_distribution() should return None (no bar dist)."""
        from mvbo.surrogates.gp_surrogate import GPSurrogate
        X_train, y_train = make_branin_data(n=15)
        gp = GPSurrogate()
        gp.fit(X_train, y_train)
        assert gp.predict_distribution(X_train[:3]) is None


# ---------------------------------------------------------------------------
# TabPFN Surrogate tests (skipped if tabpfn not installed)
# ---------------------------------------------------------------------------

tabpfn_available = pytest.mark.skipif(
    not __import__("importlib").util.find_spec("tabpfn"),
    reason="tabpfn not installed",
)

botorch_pfn_available = pytest.mark.skipif(
    not __import__("importlib").util.find_spec("pfns"),
    reason="pfns not installed",
)


class TestTabPFNSurrogate:
    @tabpfn_available
    def test_fit_and_predict_shape(self):
        from mvbo.surrogates.tabpfn_surrogate import TabPFNSurrogate
        X_train, y_train = make_branin_data(n=20)
        surrogate = TabPFNSurrogate(device="cpu", n_estimators=4)
        surrogate.fit(X_train, y_train)
        assert surrogate.is_fitted()

        X_test, _ = make_branin_data(n=5, seed=99)
        mean, var = surrogate.predict(X_test)
        assert mean.shape == (5,)
        assert var.shape == (5,)

    @tabpfn_available
    def test_predict_distribution_not_none(self):
        from mvbo.surrogates.tabpfn_surrogate import TabPFNSurrogate
        X_train, y_train = make_branin_data(n=20)
        surrogate = TabPFNSurrogate(device="cpu", n_estimators=4)
        surrogate.fit(X_train, y_train)
        X_test, _ = make_branin_data(n=3, seed=1)
        dist = surrogate.predict_distribution(X_test)
        assert dist is not None, "TabPFNSurrogate should return a bar distribution."

    @botorch_pfn_available
    def test_botorch_pfn_backend_fits_and_predicts(self):
        from mvbo.surrogates.tabpfn_surrogate import TabPFNSurrogate

        X_train, y_train = make_branin_data(n=12)
        surrogate = TabPFNSurrogate(device="cpu", backend="botorch_pfn")
        surrogate.fit(X_train, y_train)
        assert surrogate.is_fitted()
        assert surrogate.model is not None

        X_test, _ = make_branin_data(n=4, seed=99)
        mean, var = surrogate.predict(X_test)
        dist = surrogate.predict_distribution(X_test)

        assert mean.shape == (4,)
        assert var.shape == (4,)
        assert dist is not None




# ---------------------------------------------------------------------------
# GP+ Manifold Learning tests
# ---------------------------------------------------------------------------


def make_branin_with_categoricals_data(
    n: int = 20,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample from a branin-like search space with one 3-level categorical."""
    torch.manual_seed(seed)
    X = torch.zeros(n, 3, dtype=torch.float64)
    X[:, 0] = torch.rand(n) * 15 - 5    # x1 in [-5, 10]
    X[:, 1] = torch.rand(n) * 15        # x2 in [0, 15]
    X[:, 2] = torch.randint(0, 3, (n,)).double()  # category in {0, 1, 2}
    y = torch.stack([
        branin(X[i, :2].unsqueeze(0)).squeeze() + float(X[i, 2]) * 1.0
        for i in range(n)
    ])
    return X, y


class TestGPPlusManifoldLearning:
    """Tests for GP surrogate with GP+ manifold learning."""

    def test_embedding_dim_auto_compute(self):
        """Test auto-detection of embedding dimension from cardinalities."""
        from mvbo.surrogates.gp_plus_manifold import compute_embedding_dim

        # max(cardinalities) - 1 = min with max_dim
        assert compute_embedding_dim([3, 4, 5]) == 4  # min(5-1, 10) = 4
        assert compute_embedding_dim([2, 2, 2]) == 1  # min(2-1, 10) = 1
        assert compute_embedding_dim([3, 3, 3, 3, 3]) == 2  # min(3-1, 10) = 2

        # Bounded by max_dim
        assert compute_embedding_dim([20, 30], max_dim=5) == 5  # min(30-1, 5) = 5

        # Edge cases
        assert compute_embedding_dim([]) == 0
        assert compute_embedding_dim([2]) == 1

    def test_embedding_net_deterministic_forward(self):
        """CategoricalEmbeddingNet deterministic embedding works."""
        from mvbo.surrogates.gp_plus_manifold import (
            CategoricalEmbeddingNet,
            one_hot_encode_categoricals,
        )

        cat_cardinalities = [3, 4]
        embedding_dim = 2

        net = CategoricalEmbeddingNet(
            cat_cardinalities=cat_cardinalities,
            embedding_dim=embedding_dim,
            embedding_type="deterministic",
        )

        # Create test data: 5 samples
        X_cat = torch.tensor(
            [[0, 1], [2, 3], [1, 2], [0, 0], [2, 1]], dtype=torch.float64
        )

        # One-hot encode
        X_one_hot = one_hot_encode_categoricals(X_cat, cat_cardinalities)
        assert X_one_hot.shape == (5, 7)  # 3 + 4 = 7

        # Forward pass
        embeddings = net(X_one_hot)
        assert embeddings.shape == (5, 4)  # 2 cats * 2 embedding_dim

    def test_embedding_net_probabilistic_forward(self):
        """CategoricalEmbeddingNet probabilistic embedding works."""
        from mvbo.surrogates.gp_plus_manifold import (
            CategoricalEmbeddingNet,
            one_hot_encode_categoricals,
        )

        cat_cardinalities = [3, 4]
        embedding_dim = 2

        net = CategoricalEmbeddingNet(
            cat_cardinalities=cat_cardinalities,
            embedding_dim=embedding_dim,
            embedding_type="probabilistic",
        )

        # Create test data
        X_cat = torch.tensor(
            [[0, 1], [2, 3], [1, 2], [0, 0], [2, 1]], dtype=torch.float64
        )
        X_one_hot = one_hot_encode_categoricals(X_cat, cat_cardinalities)

        # Forward pass (should sample)
        embeddings = net(X_one_hot)
        assert embeddings.shape == (5, 4)  # 2 cats * 2 embedding_dim

    def test_gp_surrogate_manifold_disabled_by_default(self):
        """Default GPSurrogate uses continuous relaxation, not manifold learning."""
        from mvbo.surrogates.gp_surrogate import GPSurrogate

        gp = GPSurrogate()
        assert gp.use_manifold_learning is False

    def test_gp_surrogate_manifold_fit_and_predict_deterministic(self):
        """GPSurrogate with manifold learning (deterministic) fits and predicts."""
        from mvbo.surrogates.gp_surrogate import GPSurrogate

        # Create mixed data: continuous + categorical
        X_train, _ = make_branin_with_categoricals_data(n=20, seed=0)
        y_train = torch.zeros(20, dtype=torch.float64)
        for i in range(20):
            y_train[i] = branin(X_train[i, :2].unsqueeze(0)).squeeze()

        gp = GPSurrogate(use_manifold_learning=True, embedding_type="deterministic")
        gp.fit(X_train, y_train, cat_dims=[2], cat_cardinalities=[3])

        assert gp.is_fitted()
        assert gp.embedding_net is not None
        assert gp._computed_embedding_dim == 2  # min(3-1, 10) = 2

        # Predict
        X_test, _ = make_branin_with_categoricals_data(n=5, seed=99)
        mean, var = gp.predict(X_test)

        assert mean.shape == (5,)
        assert var.shape == (5,)
        assert (var >= 0).all(), "Variance must be non-negative."
        assert not mean.isnan().any(), "mean contains NaN"
        assert not var.isnan().any(), "var contains NaN"

    def test_gp_surrogate_manifold_fit_and_predict_probabilistic(self):
        """GPSurrogate with manifold learning (probabilistic) fits and predicts."""
        from mvbo.surrogates.gp_surrogate import GPSurrogate

        X_train, _ = make_branin_with_categoricals_data(n=20, seed=0)
        y_train = torch.zeros(20, dtype=torch.float64)
        for i in range(20):
            y_train[i] = branin(X_train[i, :2].unsqueeze(0)).squeeze()

        gp = GPSurrogate(use_manifold_learning=True, embedding_type="probabilistic")
        gp.fit(X_train, y_train, cat_dims=[2], cat_cardinalities=[3])

        assert gp.is_fitted()

        X_test, _ = make_branin_with_categoricals_data(n=5, seed=99)
        mean, var = gp.predict(X_test)

        assert mean.shape == (5,)
        assert var.shape == (5,)
        assert (var >= 0).all()

    def test_gp_surrogate_manifold_consistency(self):
        """Same test point predicted twice gives consistent results (deterministic)."""
        from mvbo.surrogates.gp_surrogate import GPSurrogate

        X_train, _ = make_branin_with_categoricals_data(n=20, seed=0)
        y_train = torch.zeros(20, dtype=torch.float64)
        for i in range(20):
            y_train[i] = branin(X_train[i, :2].unsqueeze(0)).squeeze()

        gp = GPSurrogate(use_manifold_learning=True, embedding_type="deterministic")
        gp.fit(X_train, y_train, cat_dims=[2], cat_cardinalities=[3])

        X_test = torch.tensor([[1.0, 2.0, 1.0]], dtype=torch.float64)
        mean1, var1 = gp.predict(X_test)
        mean2, var2 = gp.predict(X_test)

        # Deterministic embeddings should give exact same results
        assert torch.allclose(mean1, mean2), "Predictions should be deterministic"
        assert torch.allclose(var1, var2), "Variances should be deterministic"

    def test_gp_surrogate_manifold_auto_embedding_dim(self):
        """Auto-computed embedding dim is correct."""
        from mvbo.surrogates.gp_surrogate import GPSurrogate

        X_train, _ = make_branin_with_categoricals_data(n=20, seed=0)
        y_train = torch.zeros(20, dtype=torch.float64)
        for i in range(20):
            y_train[i] = branin(X_train[i, :2].unsqueeze(0)).squeeze()

        # Don't specify embedding_dim, let it auto-compute
        gp = GPSurrogate(use_manifold_learning=True, manifold_embedding_dim=None)
        gp.fit(X_train, y_train, cat_dims=[2], cat_cardinalities=[3])

        # Card=3, so should be min(3-1, 10) = 2
        assert gp._computed_embedding_dim == 2

    def test_gp_surrogate_manifold_error_without_categoricals(self):
        """Manifold learning raises error if no cat_dims provided."""
        from mvbo.surrogates.gp_surrogate import GPSurrogate

        X_train, y_train = make_branin_data(n=20)  # pure continuous

        gp = GPSurrogate(use_manifold_learning=True)
        with pytest.raises(ValueError, match="requires categorical dimensions"):
            gp.fit(X_train, y_train)

    def test_gp_surrogate_manifold_invalid_embedding_type(self):
        """Invalid embedding_type raises error."""
        from mvbo.surrogates.gp_surrogate import GPSurrogate

        with pytest.raises(ValueError, match="embedding_type"):
            GPSurrogate(embedding_type="invalid_type")

    def test_gp_surrogate_manifold_in_bo_loop(self):
        """End-to-end BO loop with manifold learning works."""
        from mvbo.surrogates.gp_surrogate import GPSurrogate
        from mvbo.benchmarks import BraninWithCategoricals
        from mvbo.bo_loop import BayesianOptimizationLoop, BOConfig

        benchmark = BraninWithCategoricals()
        surrogate = GPSurrogate(use_manifold_learning=True, embedding_type="deterministic")
        config = BOConfig(
            n_init=8,
            n_iterations=5,
            batch_size=1,
            n_candidates=200,
            seed=0,
        )
        loop = BayesianOptimizationLoop(
            surrogate=surrogate,
            search_space=benchmark.search_space,
            objective_fn=benchmark,
            config=config,
            optimal_value=benchmark.optimal_value(category=0),
        )
        result = loop.run()

        assert torch.isfinite(torch.tensor(result.best_y)), (
            f"best_y is not finite: {result.best_y}"
        )
        assert result.X_all.shape[0] == 8 + 5
        assert result.y_all.shape[0] == 8 + 5

    def test_gp_surrogate_backward_compatible(self):
        """Existing tests still pass with default settings (use_manifold_learning=False)."""
        from mvbo.surrogates.gp_surrogate import GPSurrogate

        X_train, y_train = make_branin_data(n=20)
        gp = GPSurrogate()  # Default: no manifold learning
        gp.fit(X_train, y_train)
        assert gp.is_fitted()

        X_test, _ = make_branin_data(n=5, seed=99)
        mean, var = gp.predict(X_test)
        assert mean.shape == (5,)
        assert var.shape == (5,)
        assert (var >= 0).all()
