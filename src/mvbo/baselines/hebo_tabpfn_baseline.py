"""HEBO machinery with the surrogate swapped for a frozen TabPFN.

## Why this arm exists

Every existing ensemble-on-FM arm (`tabpfn_int_turbo_mace`, `tabpfn_marzouk_mace`,
`tabpfn_regime_mace`) changes THREE things at once relative to `hebo_gp`:

  1. the surrogate            (HEBO's GP            -> frozen TabPFN)
  2. the acquisition code     (HEBO's MACE          -> in-repo pool-based port)
  3. the inner optimizer      (NSGA-II over `space` -> TR candidate-pool enumeration)

So those arms bound the machinery AS A WHOLE; they cannot attribute a difference to
the surrogate. This arm changes ONLY (1). HEBO's real `MACE`, its real
`EvolutionOpt(es="nsga2")` inner loop, its Box-Cox/Yeo-Johnson target warping, and
its space handling are all retained verbatim by construction: we subclass
:class:`HEBOBaseline` and override nothing but ``model_name``.

## Hypothesis under test

An acquisition ensemble compensates for a poorly shaped posterior. The better the
surrogate's uncertainty, the less an ensemble buys. That predicts the pattern already
observed -- a large ensemble gain on the GP, slightly negative on the FM.

Paired contrast: ``hebo_gp`` vs ``hebo_tabpfn`` (this arm) isolates the surrogate
inside fixed machinery; ``tabpfn`` vs ``hebo_tabpfn`` isolates the machinery around a
fixed surrogate.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
from torch import FloatTensor, LongTensor

from mvbo.surrogates.tabpfn_surrogate import TabPFNSurrogate

from .hebo_baseline import HEBOBaseline

_logger = logging.getLogger(__name__)

# HEBO looks models up by string in a module-level dict; registering under this key
# is what makes `HEBO(space, model_name=_MODEL_KEY)` route to the adapter below.
_MODEL_KEY = "mvbo_tabpfn"


def _encode_for_tabpfn(
    Xc: FloatTensor,
    Xe: LongTensor,
    opt_lb: torch.Tensor,
    opt_ub: torch.Tensor,
    *,
    unit_cube: bool,
    declared_cols: list[int] | None = None,
) -> tuple[torch.Tensor, list[int]]:
    """Map HEBO's transformed ``(Xc, Xe)`` into a single design matrix for TabPFN.

    HEBO hands the model two blocks: ``Xc`` (n, num_cont) of continuous features in
    HEBO's *optimisation* space, and ``Xe`` (n, num_enum) of integer category indices.
    TabPFN wants ONE (n, d) tensor plus the column indices that are categorical.

    The continuous scaling is deliberately a switch rather than a decision, because
    the two readings disagree about what "single-factor" means and the disagreement
    is measurable rather than arguable:

    * ``unit_cube=True``  -- rescale to [0, 1] via HEBO's optimisation bounds. Matches
      how every other TabPFN arm in this repo feeds the surrogate, keeping this arm
      comparable to plain ``tabpfn`` and ``turbo_tabpfn``. Costs one transform that
      ``hebo_gp`` never applies.
    * ``unit_cube=False`` -- pass through verbatim, so the model sees precisely what
      HEBO's GP sees and the swap is literally single-factor. Costs comparability
      with the other TabPFN arms, which see unit-cube inputs.

    Running both turns the ambiguity into an encoding-sensitivity result. TabPFN
    applies its own per-column preprocessing internally, so the two may land close
    together -- that outcome is itself worth reporting, since it would say the
    scaling caveat does not bite.

    Args:
        Xc: (n, num_cont) continuous block, bounded by opt_lb/opt_ub[:num_cont].
        Xe: (n, num_enum) integer category-index block.
        opt_lb: (num_paras,) lower bounds of HEBO's optimisation space.
        opt_ub: (num_paras,) upper bounds of HEBO's optimisation space.
        unit_cube: whether to rescale the continuous block. See above.
        declared_cols: optional indices, into the continuous block ``Xc``
            (equivalently into the returned ``X``, since HEBO's enum block ``Xe`` is
            empty on every path that passes this), of columns to declare as
            categorical to TabPFN via ``cat_dims`` -- opt-in, off by default. HEBO's
            own design space still types these columns as ``int``; this only changes
            what TabPFN is told.

            HAZARD, load-bearing: a declared column MUST bypass the unit-cube
            rescale. ``TabPFNSurrogate.fit`` integer-casts every column named in
            ``cat_dims`` (``X_np[:, col] = X_np[:, col].astype(int).astype(np.float32)``).
            If a declared column had already been rescaled into ``[0, 1]``
            (``unit_cube=True`` maps level ``k`` of ``K`` to ``k/(K-1)``), that cast
            collapses every level to 0 except the top one. So a declared column is
            left at its raw integer level index regardless of ``unit_cube`` -- this
            is entailed by declaring it, not an independent choice. When
            ``unit_cube=False`` nothing is rescaled in the first place, so declared
            columns are already verbatim.

    Returns:
        (X, cat_dims) where X is (n, num_cont + num_enum) float64 and cat_dims is
        the sorted, de-duplicated union of the enum-derived categorical columns and
        ``declared_cols``.

    Raises:
        ValueError: if a ``declared_cols`` index is out of range for the continuous
            block, rather than silently mis-declaring a column.
    """
    cont = torch.as_tensor(Xc, dtype=torch.float64)
    if cont.ndim == 1:
        cont = cont.reshape(-1, 1)
    n_cont = cont.shape[1]

    declared = sorted(set(declared_cols or []))
    for idx in declared:
        if not (0 <= idx < n_cont):
            raise ValueError(
                f"declared_cols index {idx} out of range for {n_cont} continuous "
                "column(s)"
            )

    if unit_cube and n_cont > 0:
        lo = torch.as_tensor(opt_lb, dtype=torch.float64).reshape(-1)[:n_cont]
        hi = torch.as_tensor(opt_ub, dtype=torch.float64).reshape(-1)[:n_cont]
        # A degenerate (lo == hi) dimension is a fixed parameter, not an error --
        # clamping the span maps it to 0.0 instead of producing inf/nan.
        rescaled = (cont - lo) / (hi - lo).clamp_min(1e-12)
        if declared:
            # Declared columns bypass the rescale -- see the hazard note above.
            rescaled[:, declared] = cont[:, declared]
        cont = rescaled

    cat = torch.as_tensor(Xe, dtype=torch.float64)
    if cat.ndim == 1:
        cat = cat.reshape(-1, 1)
    if cat.shape[1] == 0:
        return cont, declared
    if n_cont == 0:
        return cat, list(range(cat.shape[1]))

    X = torch.cat([cont, cat], dim=1)
    cat_dims = sorted(set(range(n_cont, n_cont + cat.shape[1])) | set(declared))
    return X, cat_dims


class _TabPFNHEBOModel:
    """Adapter presenting :class:`TabPFNSurrogate` through HEBO's model interface.

    HEBO's ``BaseModel`` contract is small: ``fit(Xc, Xe, y)`` and
    ``predict(Xc, Xe) -> (mu, var)``. Two contract details matter and are easy to get
    wrong:

    * ``predict`` must return **torch** tensors -- ``hebo.optimizers.hebo`` calls
      ``.detach()`` on both returns, and ``MACE.eval`` calls ``.sqrt()`` on the variance.
    * ``y`` arrives ALREADY power-transformed by HEBO (Box-Cox or Yeo-Johnson). That
      warping is part of HEBO's machinery, so it is deliberately left in place -- do
      not undo it here or the swap stops being single-factor.

    ``support_grad`` stays False: TabPFN's predictive is not differentiable through
    the bar distribution, which routes ``EvolutionOpt`` to its NSGA-II branch. That is
    the same branch ``hebo_gp`` takes, so the inner optimizer is unchanged.
    """

    support_ts = False
    support_grad = False
    support_multi_output = False
    support_warm_start = False

    def __init__(self, num_cont: int, num_enum: int, num_out: int, **conf) -> None:
        self.num_cont = num_cont
        self.num_enum = num_enum
        self.num_out = num_out
        self.conf = conf
        self.opt_lb = conf["opt_lb"]
        self.opt_ub = conf["opt_ub"]
        self.num_uniqs = conf.get("num_uniqs")
        self.unit_cube = bool(conf.get("unit_cube", True))
        # Opt-in column indices (into the continuous block) to declare to TabPFN as
        # categorical via cat_dims. Empty by default -- see HEBOTabPFNBaseline.
        self.declared_cols = list(conf.get("declared_cat_cols") or [])
        # fit_with_cache: HEBO calls predict ~103x against a SINGLE fit (one per
        # NSGA-II generation), which is exactly the access pattern this mode exists
        # for -- it caches the encoded training context instead of re-encoding it
        # every call. Measured on genuine v3: 0.220 -> 0.116 s/predict (1.9x).
        #
        # DECLARE THIS IN THE METHODS. It is NOT numerically free: max abs
        # prediction difference vs the default fit_preprocessors is 1.2e-3, so this
        # arm's surrogate is not bit-identical to plain `tabpfn` / `turbo_tabpfn`,
        # which run the default. Adopted because per-cell cost varies ~66x across
        # the engineering tier (cantilever_beam 2.5 s/iter vs clutch_brake 163
        # s/iter) and the slow cells otherwise exceed mit_normal_gpu's 6 h cap.
        #
        # v3-INTENDED: stock TabPFN v2.6 rejects this value ("fit_with_cache is not
        # supported for TabPFN v2.6 yet"). The MVBO_TABPFN_EXPECT=v3 guard hard-fails
        # a v2 fit -- but ONLY WHEN THAT VARIABLE IS SET. Observed 2026-08-22 on
        # decode504 with it unset: the run logged `fit_mode: 'fit_with_cache'` and
        # `resolved v2` (11.1M params) and proceeded, because the VENDORED v2 fork is
        # not stock v2.6 and does not reject the value. So a v2 route CAN reach this
        # silently; the guard is what prevents it, not the fork. Set
        # MVBO_TABPFN_EXPECT=v3 on every launch of this arm. The corpus runs are v3
        # (58.3M params, `x_embed.weight`), verified from their own logs.
        # Device was omitted here until 2026-08-22, so this arm silently took
        # TabPFNSurrogate's "cpu" default: `surrogate.tabpfn.device=cuda` on the
        # command line is echoed into the wandb config but never reached the model,
        # and every corpus run of this arm is CPU-bound as a result. Auto-detect is
        # the idiom the other frozen-model arms already use (turbo_baseline.py:238).
        # An explicit `device` in model_config still wins, for a forced-CPU control.
        device = self.conf.get("device") or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._surrogate = TabPFNSurrogate(fit_mode="fit_with_cache", device=device)
        # float32 throughout the HEBO boundary: MACE.eval allocates its objective
        # buffer as torch.zeros(n, 3) (default dtype) and index-puts our values into
        # it, so returning float64 raises 'Index put requires ... dtypes match'.
        # HEBO's own models return FloatTensor, so matching them is also the
        # faithful choice for a single-factor swap.
        self._noise = torch.zeros(num_out, dtype=torch.float32)

    def fit(self, Xc: FloatTensor, Xe: LongTensor, y: FloatTensor) -> None:
        X, cat_dims = _encode_for_tabpfn(
            Xc, Xe, self.opt_lb, self.opt_ub,
            unit_cube=self.unit_cube, declared_cols=self.declared_cols,
        )
        resolved_cat_dims = cat_dims or None
        self._surrogate.fit(
            X,
            torch.as_tensor(y, dtype=torch.float64).reshape(-1),
            cat_dims=resolved_cat_dims,
            cat_cardinalities=self.num_uniqs,
        )
        # Diagnostic campaign evidence -- one grep-able line per fit. See the class
        # docstring's "declare the nominal column" hazard for why this matters: the
        # only way to confirm a declared column actually reached TabPFN as
        # categorical (rather than being silently dropped or mis-indexed) is to log
        # what was passed, not to infer it from the arm name.
        declared_nuniq = [
            int(torch.unique(X[:, c]).numel()) for c in self.declared_cols
        ]
        # declared_max is the decisive check that the rescale bypass held. A raw
        # K-level index column maxes at K-1 (e.g. 3.0); the same column rescaled
        # into [0, 1] maxes at 1.0. The distinct-value COUNT cannot tell these
        # apart -- both show K -- but TabPFNSurrogate.fit's integer cast would
        # collapse the rescaled version to 2 levels inside the model. So log the
        # magnitude, not just the count.
        declared_max = [float(X[:, c].max()) for c in self.declared_cols]
        _logger.info(
            "HEBOTABPFN_FIT cat_dims=%s n_estimators=%s unit_cube=%s "
            "declared_cols=%s X_shape=%s declared_nuniq=%s declared_max=%s",
            resolved_cat_dims,
            getattr(self._surrogate, "n_estimators", None),
            self.unit_cube,
            self.declared_cols,
            tuple(X.shape),
            declared_nuniq,
            declared_max,
        )

    def predict(self, Xc: FloatTensor, Xe: LongTensor) -> tuple[FloatTensor, FloatTensor]:
        X, _ = _encode_for_tabpfn(
            Xc, Xe, self.opt_lb, self.opt_ub,
            unit_cube=self.unit_cube, declared_cols=self.declared_cols,
        )
        # Go through predict_distribution rather than TabPFNSurrogate.predict so the
        # logits can be aligned to the criterion's own dtype FIRST. Without this,
        # criterion.mean() raises
        #     addmv input tensors must have the same dtype, but got Double, Float, Double
        # on constrained engineering cells (cantilever_beam), though not on the
        # all-categorical cells the arm was first probed on -- so it survives a
        # categorical smoke test and dies on the tier this experiment targets.
        # Fixed here rather than in TabPFNSurrogate because that class is shared by
        # every other TabPFN arm in the frozen corpus.
        dist = self._surrogate.predict_distribution(X)
        if isinstance(dist, dict) and "criterion" in dist:
            crit, logits = dist["criterion"], dist["logits"]
            ref = getattr(getattr(crit, "borders", None), "dtype", None) or logits.dtype
            logits = torch.as_tensor(logits).to(ref)
            mu = crit.mean(logits).detach().cpu()
            var = crit.variance(logits).detach().cpu()
        else:
            mu, var = self._surrogate.predict(X)
        # Compute in float64 (TabPFN's precision), cast at the boundary -- see the
        # dtype note in __init__.
        mu = torch.as_tensor(mu, dtype=torch.float64).reshape(-1, self.num_out)
        var = torch.as_tensor(var, dtype=torch.float64).reshape(-1, self.num_out)
        # MACE takes sqrt(var); a non-positive variance would produce NaN objectives
        # and silently poison the whole NSGA-II population.
        var = var.clamp_min(1e-12)
        return mu.to(torch.float32), var.to(torch.float32)

    @property
    def noise(self) -> FloatTensor:
        return self._noise

    def sample_y(self, Xc, Xe, n_samples: int = 1) -> FloatTensor:
        mu, var = self.predict(Xc, Xe)
        sigma = var.sqrt()
        return torch.stack([mu + sigma * torch.randn_like(mu) for _ in range(n_samples)])


def _register_model() -> None:
    """Insert the adapter into HEBO's model registry (idempotent)."""
    from hebo.models.model_factory import model_dict  # type: ignore[import-not-found]

    if _MODEL_KEY not in model_dict:
        model_dict[_MODEL_KEY] = _TabPFNHEBOModel


class HEBOTabPFNBaseline(HEBOBaseline):
    """HEBO machinery, TabPFN surrogate, unit-cube continuous encoding.

    Single-factor swap against ``hebo_gp``; the encoding matches the other TabPFN
    arms so this is also directly comparable to plain ``tabpfn``.
    """

    surrogate_label = "hebo_tabpfn"
    hebo_model_name = _MODEL_KEY
    unit_cube = True
    # Opt-in: declare the problem's categorical columns to TabPFN via cat_dims.
    # Off by default -- see HEBOTabPFNDeclBaseline for the arm that turns this on.
    declare_categoricals: bool = False

    @property
    def name(self) -> str:
        return "hebo_tabpfn"

    def _hebo_model_config(self, space) -> dict:
        _register_model()
        cfg: dict = {
            "opt_lb": space.opt_lb,
            "opt_ub": space.opt_ub,
            "unit_cube": self.unit_cube,
        }
        # HEBO's own model_config property appends num_uniqs when the space has
        # categoricals; it only does so for its built-in names, so set it here.
        if space.num_categorical > 0:
            cfg["num_uniqs"] = [
                len(space.paras[name].categories) for name in space.enum_names
            ]
        if self.declare_categoricals:
            # HEBOBaseline._build_design_space types every categorical variable as
            # a HEBO `int` param, so it lands in `space.numeric_names`, not
            # `space.enum_names` -- `space.num_categorical` is always 0 for this
            # arm's design space (see the module hazard note). The declared columns
            # must therefore be located BY NAME among numeric_names, not by any
            # positional assumption about where categoricals would sit if HEBO
            # typed them natively.
            cat_names = {
                v.name for v in self.search_space.variables
                if v.var_type == "categorical"
            }
            declared = [
                j for j, nm in enumerate(space.numeric_names) if nm in cat_names
            ]
            if not declared:
                # Silently running an undeclared arm under a "declared" label would
                # poison the campaign -- fail loudly instead.
                var_names = [v.name for v in self.search_space.variables]
                raise RuntimeError(
                    "declare_categoricals=True but no categorical variables found "
                    f"among this problem's {len(var_names)} variable(s): {var_names}"
                )
            cfg["declared_cat_cols"] = declared
        return cfg


class HEBOTabPFNRawBaseline(HEBOTabPFNBaseline):
    """As :class:`HEBOTabPFNBaseline`, but the continuous block is passed verbatim.

    The literal single-factor reading: TabPFN sees exactly the inputs HEBO's GP sees.
    Paired against ``hebo_tabpfn`` this measures the encoding sensitivity instead of
    assuming it away.
    """

    surrogate_label = "hebo_tabpfn_raw"
    unit_cube = False

    @property
    def name(self) -> str:
        return "hebo_tabpfn_raw"


class HEBOTabPFNUndeclBaseline(HEBOTabPFNBaseline):
    """:class:`HEBOTabPFNBaseline`, relabelled as the declared-vs-undeclared control.

    Identical to ``hebo_tabpfn`` in every behavioural respect -- it inherits
    everything from :class:`HEBOTabPFNBaseline` and overrides nothing but the label.
    It exists only so the diagnostic campaign's control arm carries its own
    ``hebo_tabpfn_undecl`` name instead of colliding with the corpus's existing
    ``hebo_tabpfn`` rows, which were never run with this instrumentation. Pair it
    with :class:`HEBOTabPFNDeclBaseline` for the declared-column contrast.
    """

    surrogate_label = "hebo_tabpfn_undecl"

    @property
    def name(self) -> str:
        return "hebo_tabpfn_undecl"


class HEBOTabPFNDeclBaseline(HEBOTabPFNBaseline):
    """:class:`HEBOTabPFNBaseline` with the problem's categorical column(s) declared.

    The only intended difference from its undeclared twin
    (:class:`HEBOTabPFNUndeclBaseline`) is that the nominal column reaches TabPFN
    through ``categorical_features_indices`` (i.e. ``cat_dims``) instead of arriving
    as an undeclared integer feature. That declaration is not free: TabPFN
    integer-casts every declared column (``TabPFNSurrogate.fit``), so the column
    consequently bypasses the unit-cube rescale that every other continuous column
    still gets -- see the hazard note on ``_encode_for_tabpfn``. Everything else
    (HEBO's MACE, its NSGA-II inner loop, its target warping, ``n_estimators``) is
    inherited verbatim from :class:`HEBOTabPFNBaseline`.
    """

    surrogate_label = "hebo_tabpfn_decl"
    declare_categoricals = True

    @property
    def name(self) -> str:
        return "hebo_tabpfn_decl"
