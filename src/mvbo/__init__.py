"""Mixed-variable Bayesian optimization with foundation model surrogates."""

__version__ = "0.1.0"

# Ensure the local `src/tabpfn/` clone shadows any pip-installed `tabpfn`
# package — the surrogate code relies on the clone's `best_f` kwarg and
# `output_type="full"` bar-distribution dict, neither of which exists in
# upstream releases.
#
# This matters most on Hydra/submitit workers, which unpickle the entry
# function instead of re-running scripts/run_experiment.py — so the
# `sys.path.insert(0, "src")` at the top of that script never fires.
import os as _os
import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = str(_Path(__file__).resolve().parent.parent)

# GENUINE-v3 OPT-OUT (2026-07-21): when the run requests the pip package's
# TabPFN-3 weights (MVBO_TABPFN_MODEL_PATH="v3-default" or
# MVBO_TABPFN_USE_PIP=1), the vendored clone must NOT shadow pip. The clone
# is v2-era code and cannot load v3; the pip package covers the clone's two
# extensions (best_f is introspected away; output_type="full" exists
# upstream). Without this opt-out the enforcement below silently converts
# every "v3" run back to v2 — which the fitted-model guard
# (MVBO_TABPFN_EXPECT) will catch, but better to not fail at all.
_PIP_TABPFN = (
    _os.environ.get("MVBO_TABPFN_MODEL_PATH", "") == "v3-default"
    or _os.environ.get("MVBO_TABPFN_USE_PIP", "") == "1"
)

if _PIP_TABPFN:
    # Keep src importable for mvbo's own submodules, but at the END of
    # sys.path so site-packages tabpfn wins. Entry scripts prepend src
    # themselves (e.g. run_experiment.py line ~14, sometimes as a relative
    # path), so strip EVERY entry that resolves to src, then re-append once.
    _sys.path[:] = [
        p for p in _sys.path
        if str(_Path(p or ".").resolve()) != _SRC_ROOT
    ]
    _sys.path.append(_SRC_ROOT)
    # Purge any pre-imported VENDORED tabpfn modules (inverse of the else
    # branch: drop fork entries, keep pip), then eagerly bind pip tabpfn into
    # sys.modules so later prepends of src cannot change the resolution.
    for _mod in [m for m in _sys.modules if m == "tabpfn" or m.startswith("tabpfn.")]:
        _module_file = getattr(_sys.modules[_mod], "__file__", None) or ""
        if _SRC_ROOT in _module_file:
            del _sys.modules[_mod]
    try:
        import tabpfn as _tabpfn_eager  # noqa: F401
    except ImportError:
        pass
else:
    # `pip install -e .` injects this directory via a .pth file but typically
    # places it AFTER site-packages, so pip's `tabpfn` would still win. Force
    # it to the front of sys.path.
    if _SRC_ROOT in _sys.path:
        _sys.path.remove(_SRC_ROOT)
    _sys.path.insert(0, _SRC_ROOT)

    # If pip's `tabpfn` was already imported (because something earlier in the
    # process triggered it before mvbo loaded), drop it so the next import
    # resolves to the local clone.
    for _mod in [m for m in _sys.modules if m == "tabpfn" or m.startswith("tabpfn.")]:
        _module = _sys.modules[_mod]
        _module_file = getattr(_module, "__file__", None) or ""
        if str(_SRC_ROOT) not in _module_file:
            del _sys.modules[_mod]
