"""Mixed-variable search space definition and random sampling."""

from dataclasses import dataclass, field

import torch


@dataclass
class VariableDef:
    """Definition of a single variable in the search space.

    Attributes:
        name: Human-readable name.
        var_type: One of "continuous", "integer", or "categorical".
        bounds: (low, high) inclusive for continuous/integer variables.
        categories: List of category labels for categorical variables.
    """

    name: str
    var_type: str  # "continuous", "integer", "categorical"
    bounds: tuple[float, float] | None = None
    categories: list | None = field(default=None)

    def __post_init__(self) -> None:
        if self.var_type in ("continuous", "integer") and self.bounds is None:
            raise ValueError(f"Variable '{self.name}' of type '{self.var_type}' requires bounds.")
        if self.var_type == "categorical" and self.categories is None:
            raise ValueError(f"Variable '{self.name}' of type 'categorical' requires categories.")
        if self.var_type not in ("continuous", "integer", "categorical"):
            raise ValueError(f"Unknown var_type: '{self.var_type}'")


class MixedVariableSearchSpace:
    """Manages a search space with continuous, integer, and categorical variables.

    Variables are represented as a flat tensor where:
    - Continuous dims: float values in [low, high]
    - Integer dims: float values (integers encoded as floats) in [low, high]
    - Categorical dims: integer indices in [0, n_categories - 1]
    """

    def __init__(self, variables: list[VariableDef]) -> None:
        self.variables = variables
        self.continuous_dims = [i for i, v in enumerate(variables) if v.var_type == "continuous"]
        self.integer_dims = [i for i, v in enumerate(variables) if v.var_type == "integer"]
        self.categorical_dims = [i for i, v in enumerate(variables) if v.var_type == "categorical"]
        self.cat_cardinalities = [
            len(v.categories) for v in variables if v.var_type == "categorical"
        ]
        # Discrete cardinality per integer dim (== int(high) - int(low) + 1).
        # Lets a surrogate reinterpret integer dims as nominal categoricals
        # at fit time on benchmarks like BBOB-mixint and BoCode engineering,
        # where the discrete vars arrive as integer_dims rather than
        # categorical_dims.
        self.int_cardinalities = [
            int(v.bounds[1]) - int(v.bounds[0]) + 1
            for v in variables
            if v.var_type == "integer"
        ]

    @property
    def dim(self) -> int:
        """Total number of variables (columns in design tensor)."""
        return len(self.variables)

    def sample_random(self, n: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """Sample n random points uniformly from the search space.

        Args:
            n: Number of points to sample.
            dtype: Floating point dtype for continuous dimensions.

        Returns:
            Tensor of shape (n, dim).
        """
        X = torch.zeros(n, self.dim, dtype=dtype)
        for i, var in enumerate(self.variables):
            if var.var_type == "continuous":
                lo, hi = var.bounds
                X[:, i] = torch.rand(n, dtype=dtype) * (hi - lo) + lo
            elif var.var_type == "integer":
                lo, hi = int(var.bounds[0]), int(var.bounds[1])
                X[:, i] = torch.randint(lo, hi + 1, (n,)).to(dtype)
            elif var.var_type == "categorical":
                n_cats = len(var.categories)
                X[:, i] = torch.randint(0, n_cats, (n,)).to(dtype)
        return X

    def sample_sobol(self, n: int, seed: int = 0, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """Sample n points from a scrambled Sobol low-discrepancy sequence.

        Mirrors ``sample_random``'s per-dim type handling but draws from a Sobol
        engine seeded by ``seed`` (reproducible per (benchmark, seed)). Shared init
        design across all methods: the TuRBO / MCBO baselines already init from
        scrambled Sobol; this brings the native bo_loop methods (tabpfn/gp)
        onto the same footing so the comparison is matched.
        """
        from torch.quasirandom import SobolEngine  # noqa: PLC0415
        U = SobolEngine(dimension=self.dim, scramble=True, seed=int(seed)).draw(n).to(dtype)
        X = torch.zeros(n, self.dim, dtype=dtype)
        for i, var in enumerate(self.variables):
            u = U[:, i]
            if var.var_type == "continuous":
                lo, hi = var.bounds
                X[:, i] = u * (hi - lo) + lo
            elif var.var_type == "integer":
                lo, hi = int(var.bounds[0]), int(var.bounds[1])
                X[:, i] = torch.clamp(lo + (u * (hi - lo + 1)).floor(), max=float(hi)).to(dtype)
            elif var.var_type == "categorical":
                n_cats = len(var.categories)
                X[:, i] = torch.clamp((u * n_cats).floor(), max=float(n_cats - 1)).to(dtype)
        return X

    def clamp(self, X: torch.Tensor) -> torch.Tensor:
        """Clamp X to valid bounds, rounding integer dims."""
        X = X.clone()
        for i, var in enumerate(self.variables):
            if var.var_type in ("continuous", "integer"):
                lo, hi = var.bounds
                X[:, i] = X[:, i].clamp(lo, hi)
            if var.var_type == "integer":
                X[:, i] = X[:, i].round()
            if var.var_type == "categorical":
                n_cats = len(var.categories)
                X[:, i] = X[:, i].clamp(0, n_cats - 1).round()
        return X

    def __repr__(self) -> str:
        lines = [f"MixedVariableSearchSpace(dim={self.dim})"]
        for v in self.variables:
            if v.var_type == "categorical":
                lines.append(f"  {v.name}: categorical({v.categories})")
            else:
                lines.append(f"  {v.name}: {v.var_type}{v.bounds}")
        return "\n".join(lines)
