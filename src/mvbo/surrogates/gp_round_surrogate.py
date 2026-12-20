"""GP surrogate with the transformed-kernel correction for integer dims.

Implements the transformed-kernel correction of Garrido-Merchan &
Hernandez-Lobato, *Dealing with Categorical and Integer-valued Variables in
Bayesian Optimization with Gaussian Processes*, Neurocomputing 380 (2020),
pp. 20-35 (arXiv:1805.03463): round integer-valued dims BEFORE the kernel
evaluates them, rather than letting the GP treat them as plain continuous
inputs and rounding only when a candidate is materialized in the search
space (the naive "continuous relaxation" default). The paired naive arm is
``gp`` (``mvbo.surrogates.gp_surrogate.GPSurrogate``); this class changes
exactly one factor relative to it — the input transform seen by the kernel
— and reuses everything else (acquisition, search-space handling,
categorical treatment, manifold-learning path) unmodified.

Implementation note on where the rounding grid comes from
-----------------------------------------------------------
``BaseSurrogate.fit`` (see ``mvbo/surrogates/base.py``) hands the surrogate
already-transformed data: ``mvbo.bo_loop`` min-max normalizes continuous AND
integer dims to ``[0, 1]`` (``ContinuousNormalizer``, refit each iteration
from the observed running history) before calling ``surrogate.fit``. The
surrogate itself never sees the raw per-dim bounds, only ``int_dims``
(column indices) and ``int_cardinalities`` (number of admissible integer
levels per dim). Botorch's ``Round`` transform rounds to the nearest whole
number in whatever units it is given — meaningful only in "raw integer
count" units, not directly on ``[0, 1]``-scaled floats (rounding a `[0,1]`
value collapses any dim with cardinality > 2 to just two levels).

So this class treats the incoming ``[0, 1]`` values for each integer dim as
if they were already an affine rescaling of the raw grid ``{0, ..., card -
1}`` (which is exactly what ``ContinuousNormalizer`` produces whenever the
observed min/max span the dim's true low/high — the same assumption the
naive ``gp`` arm's own downstream "round in the search space" step relies
on). Concretely the input transform chain is:

    unnormalize (``[0, 1] -> [0, card - 1]`` per int dim, identity on the
    rest) -> ``Round(integer_indices=int_dims)`` (snap to the nearest whole
    grid point) -> renormalize (``[0, card - 1] -> [0, 1]``) -> whatever
    ``GPSurrogate._build_input_transform`` would already build (plain
    ``Normalize``, or ``Normalize -> Warp`` when ``input_warp=True``).

This only changes what the KERNEL is fit on; the acquisition-side candidate
generation / rounding-in-the-search-space machinery in ``bo_loop.py`` is
untouched.

Limitation: the manifold-learning code path (``use_manifold_learning=True``)
re-embeds categoricals into a learned latent space and does not preserve
column indices, so ``int_dims`` no longer line up with columns of the
combined tensor. That path is not corrected here and falls back to the
parent's (un-rounded) manifold behavior — ``gp_round`` is intended to be run
with ``use_manifold_learning=False`` (the default), matching the paired
``gp`` arm's canonical config.
"""

from __future__ import annotations

import torch
from botorch.models.transforms.input import ChainedInputTransform, Normalize, Round

from mvbo.surrogates.gp_surrogate import GPSurrogate


class GPRoundSurrogate(GPSurrogate):
    """``GPSurrogate`` with a rounding input transform for integer dims.

    See module docstring for the Garrido-Merchan & Hernandez-Lobato (2020)
    reference and the exact transform chain. Everything else (constructor
    signature, categorical handling, manifold-learning path, acquisition)
    is inherited from :class:`GPSurrogate` unchanged.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._int_dims: list[int] = []
        self._int_cardinalities: list[int] = []

    def fit(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        cat_dims: list[int] | None = None,
        cat_cardinalities: list[int] | None = None,
        int_dims: list[int] | None = None,
        int_cardinalities: list[int] | None = None,
    ) -> None:
        """Fit the GP, remembering ``int_dims``/``int_cardinalities`` for the
        rounding input transform built in :meth:`_build_input_transform`.

        Unlike :meth:`GPSurrogate.fit`, these arguments are NOT ignored.
        """
        self._int_dims = list(int_dims) if int_dims else []
        self._int_cardinalities = list(int_cardinalities) if int_cardinalities else []
        if len(self._int_dims) != len(self._int_cardinalities):
            raise ValueError(
                "int_dims and int_cardinalities must have matching length "
                f"(got {len(self._int_dims)} and {len(self._int_cardinalities)})."
            )
        super().fit(
            X,
            y,
            cat_dims=cat_dims,
            cat_cardinalities=cat_cardinalities,
            int_dims=int_dims,
            int_cardinalities=int_cardinalities,
        )

    def _build_input_transform(self, d: int):
        """Prepend an unnormalize -> Round -> renormalize stage for int dims.

        Falls back to :meth:`GPSurrogate._build_input_transform` unchanged
        (plain ``Normalize``, or ``Normalize -> Warp``) when there are no
        integer dims to round — the exact ``gp`` behavior on all-continuous
        or all-categorical problems.
        """
        base = super()._build_input_transform(d)
        if not self._int_dims:
            return base

        # Bounds for the "raw grid" unnormalize/renormalize pair: identity
        # ([0, 1]) on every dim except the integer ones, which map to
        # [0, cardinality - 1] (the grid Round snaps to). `max(card - 1, 1)`
        # guards against a degenerate cardinality-1 dim (zero-range bounds).
        bounds = torch.zeros(2, d, dtype=torch.float64)
        bounds[1, :] = 1.0
        for idx, card in zip(self._int_dims, self._int_cardinalities):
            bounds[1, idx] = float(max(card - 1, 1))

        unnormalize = Normalize(
            d=d,
            bounds=bounds,
            transform_on_train=True,
            transform_on_eval=True,
            transform_on_fantasize=True,
            reverse=True,
        )
        round_tf = Round(
            integer_indices=list(self._int_dims),
            transform_on_train=True,
            transform_on_eval=True,
            transform_on_fantasize=True,
        )
        renormalize = Normalize(
            d=d,
            bounds=bounds,
            transform_on_train=True,
            transform_on_eval=True,
            transform_on_fantasize=True,
        )
        return ChainedInputTransform(
            unnormalize=unnormalize,
            round=round_tf,
            renormalize=renormalize,
            base=base,
        )
