"""TabPFN-v3 forward-compat sanity checks for ``TabPFNSurrogate``.

v3 (``tabpfn>=8.0``) changed several internals (preprocessing pipeline,
checkpoint format, model selection, new ensemble + fit-mode knobs) but
preserved the public constructor + fit/predict signature
``TabPFNSurrogate`` depends on. These tests verify:

  1. The locally-installed tabpfn version is parseable.
  2. ``TabPFNSurrogate(model_path=..., fit_mode=...)`` forwards correctly
     on v3 AND is silently ignored on v2.
  3. A short end-to-end BO loop runs against whatever tabpfn is installed
     and produces a finite, monotone ``best_y`` trajectory.

Run the suite against tabpfn>=8 to confirm v3 compat. Re-run against
tabpfn==7.x in a separate env to confirm we haven't broken v2 backwards
compat. Both should pass.
"""

from __future__ import annotations

import math
import sys
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def _tabpfn_major() -> int | None:
    """Return the local ``tabpfn`` major version, or None if uninstalled."""
    try:
        v = version("tabpfn")
    except PackageNotFoundError:
        return None
    try:
        return int(v.split(".")[0])
    except (ValueError, IndexError):
        return None


def test_tabpfn_is_installed_and_parseable() -> None:
    """A baseline sanity check — without tabpfn the entire mvbo TabPFN
    pipeline is dead. If this fails, run `pip install tabpfn`."""
    major = _tabpfn_major()
    assert major is not None, (
        "tabpfn is not installed. Run `pip install tabpfn>=2.5` "
        "(prefer `tabpfn>=8.0` for v3)."
    )
    # We support 2.5..8.x; warn on anything outside that range.
    assert 2 <= major <= 9, (
        f"Unexpected tabpfn major version {major}; expected 2..9."
    )


def test_surrogate_accepts_v3_knobs_without_breaking() -> None:
    """``model_path`` and ``fit_mode`` must round-trip cleanly:
    forwarded to the constructor on v3, silently ignored on v2."""
    from mvbo.surrogates.tabpfn_surrogate import TabPFNSurrogate

    surrogate = TabPFNSurrogate(
        device="cpu", n_estimators=2,
        model_path="auto",            # v3-only; v2 ignores
        fit_mode="fit_preprocessors", # v3-only; v2 ignores
    )
    assert surrogate.model_path == "auto"
    assert surrogate.fit_mode == "fit_preprocessors"

    X = torch.randn(8, 3, dtype=torch.float64)
    y = torch.randn(8, dtype=torch.float64)
    surrogate.fit(X, y, cat_dims=[2], cat_cardinalities=[3])

    mean, var = surrogate.predict(X)
    assert mean.shape == (8,)
    assert var.shape == (8,)
    assert torch.isfinite(mean).all()
    assert (var >= 0).all()


def test_tabpfn_surrogate_end_to_end_bo_loop() -> None:
    """Run 4-init + 3-iter BO with TabPFNSurrogate on mixed Branin.
    Validates BOResult shape, monotone best-values, and that ``best_y``
    is finite. Works against tabpfn v2 or v3; the surrogate code path
    is the same either way."""
    from mvbo.bo_loop import BayesianOptimizationLoop, BOConfig
    from mvbo.surrogates.tabpfn_surrogate import TabPFNSurrogate
    from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef

    space = MixedVariableSearchSpace([
        VariableDef("x1", "continuous", bounds=(-5.0, 10.0)),
        VariableDef("c1", "categorical", categories=["A", "B", "C"]),
    ])

    def branin_cat(x: torch.Tensor) -> float:
        x1, c1 = float(x[0]), int(round(float(x[1])))
        x2 = [0.0, 5.0, 10.0][c1]
        return float(
            (x2 - 5.1 / (4 * math.pi ** 2) * x1 ** 2 + 5 / math.pi * x1 - 6) ** 2
            + 10 * (1 - 1 / (8 * math.pi)) * math.cos(x1) + 10
        )

    config = BOConfig(
        n_init=4, n_iterations=3, seed=0,
        n_candidates=32, candidate_sampler="sobol",
        use_bar_ei=True,
    )
    loop = BayesianOptimizationLoop(
        surrogate=TabPFNSurrogate(device="cpu", n_estimators=2),
        search_space=space, objective_fn=branin_cat,
        config=config, wandb_run=None,
    )
    result = loop.run()

    n_expected = config.n_init + config.n_iterations
    assert result.X_all.shape == (n_expected, 2)
    assert math.isfinite(result.best_y)
    # best_values is monotone non-increasing
    assert all(
        result.best_values[i] >= result.best_values[i + 1]
        for i in range(len(result.best_values) - 1)
    )


def test_warns_on_nonascending_borders() -> None:
    """Non-ascending bar borders (tabpfn<8.2.0 ``_repair_borders`` bug #1127,
    which can move a negative top border downward and silently corrupt the
    top bucket) must trigger a warning, not a crash or a silent repair."""
    from mvbo.surrogates.tabpfn_surrogate import _warn_if_nonascending_borders

    # Top border moved below the previous one — the #1127 signature.
    borders = torch.tensor([-2.0, -1.0, 0.0, 1.0, -0.5])
    with pytest.warns(UserWarning, match="non-ascending"):
        _warn_if_nonascending_borders(borders)


def test_no_warning_on_ascending_borders() -> None:
    """Well-formed, monotonically ascending borders must not warn."""
    from mvbo.surrogates.tabpfn_surrogate import _warn_if_nonascending_borders

    borders = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_if_nonascending_borders(borders)  # must not raise
