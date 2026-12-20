"""BoLoopMethod — the in-repo BO loop, exposed as a registry-uniform Method.

Wraps :class:`mvbo.bo_loop.BayesianOptimizationLoop` so "your loop with a
particular surrogate/acquisition/sampler/transforms" is a single named
Method object instead of an `if optimizer_type == "bo_loop":` special case
in ``scripts/run_experiment.py``.

The body of ``run()`` is functionally identical to the corresponding block
in ``run_experiment.py`` prior to the refactor — same surrogate construction,
same :class:`BOConfig` fields, same :class:`BayesianOptimizationLoop` call.
The parity test in ``tests/test_method_registry.py`` pins this.

See ``docs/migration_method_registry.md`` for the migration context.
"""

from __future__ import annotations

from typing import Any, ClassVar

from mvbo.bo_loop import BayesianOptimizationLoop, BOConfig, BOResult
from mvbo.optimizers.base import Method


class BoLoopMethod(Method):
    """Run ``BayesianOptimizationLoop`` with a configured surrogate stack.

    The protagonist of both investigations (``tabpfn_bar_ei_sobol``) is just
    this class with a particular kwargs bundle; ablations
    (``tabpfn_gaussian_ei_sobol``, ``tabpfn_bar_ei_sobol_tr``, …) are the
    same class with different kwargs. The class is arena-agnostic; which
    surrogate/acquisition combinations belong in which arena is described by
    the ``configs/problem/*.yaml`` files, not enforced here.
    """

    problem_classes: ClassVar[frozenset[str]] = frozenset({"mixed_cat", "mixed_int"})
    family: ClassVar[str] = "other"

    def __init__(
        self,
        *,
        # ----- method config (the "what kind of bo_loop is this") -----------
        surrogate_name: str,
        surrogate_kwargs: dict[str, Any] | None = None,
        acquisition: str = "ei",
        use_bar_ei: bool = True,
        acq_beta: float = 2.0,
        candidate_sampler: str = "sobol",
        n_candidates: int = 2000,
        nsga2_pop: int = 100,
        nsga2_gens: int = 100,
        input_transform: str = "normalize",
        output_transform: str = "standardize",
        batch_size: int = 1,
        recalibrator_name: str | None = None,
        recalibrator_min_history: int = 5,
        pr_score_entropy_coef: float = 0.0,
        pr_score_temp_floor: float | None = None,
        pr_score_tr_hamming_radius: int | None = None,
        pr_score_tr_cont_length: float | None = None,
        pr_score_n_steps: int = 64,
        pr_score_n_samples: int = 32,
        pr_score_n_cont_candidates: int = 8,
        # ----- Method base args (the "what problem is this run on") ---------
        search_space,
        objective_fn,
        n_init: int,
        n_iterations: int,
        seed: int = 0,
        wandb_run: object | None = None,
        optimal_value: float | None = None,
    ) -> None:
        super().__init__(
            search_space=search_space,
            objective_fn=objective_fn,
            n_init=n_init,
            n_iterations=n_iterations,
            seed=seed,
            wandb_run=wandb_run,
            optimal_value=optimal_value,
        )
        self.surrogate_name = surrogate_name
        self.surrogate_kwargs = dict(surrogate_kwargs or {})
        self.acquisition = acquisition
        self.use_bar_ei = use_bar_ei
        self.acq_beta = acq_beta
        self.candidate_sampler = candidate_sampler
        self.n_candidates = n_candidates
        self.nsga2_pop = nsga2_pop
        self.nsga2_gens = nsga2_gens
        self.input_transform = input_transform
        self.output_transform = output_transform
        self.batch_size = batch_size
        self.recalibrator_name = recalibrator_name
        self.recalibrator_min_history = recalibrator_min_history
        self.pr_score_entropy_coef = pr_score_entropy_coef
        self.pr_score_temp_floor = pr_score_temp_floor
        self.pr_score_tr_hamming_radius = pr_score_tr_hamming_radius
        self.pr_score_tr_cont_length = pr_score_tr_cont_length
        self.pr_score_n_steps = pr_score_n_steps
        self.pr_score_n_samples = pr_score_n_samples
        self.pr_score_n_cont_candidates = pr_score_n_cont_candidates

    @property
    def name(self) -> str:
        return f"bo_loop:{self.surrogate_name}"

    def _build_surrogate(self):
        """Construct the surrogate from ``surrogate_name`` + ``surrogate_kwargs``.

        Body lifted verbatim from the legacy ``if cfg.surrogate.name == ...``
        block in ``scripts/run_experiment.py`` so existing sweep configs map
        unchanged into ``surrogate_kwargs``.
        """
        if self.surrogate_name in ("gp", "hebo_gp_ei", "gp_warp_mace"):
            from mvbo.surrogates import GPSurrogate
            return GPSurrogate(**self.surrogate_kwargs)
        if self.surrogate_name == "gp_round":
            from mvbo.surrogates import GPRoundSurrogate
            return GPRoundSurrogate(**self.surrogate_kwargs)
        if self.surrogate_name == "tabpfn":
            from mvbo.surrogates import TabPFNSurrogate
            return TabPFNSurrogate(**self.surrogate_kwargs)
        if self.surrogate_name == "mixed_gp":
            from mvbo.surrogates import MixedGPSurrogate
            return MixedGPSurrogate(**self.surrogate_kwargs)
        raise ValueError(
            f"Unknown surrogate {self.surrogate_name!r}. "
            f"Choose from: gp, hebo_gp_ei, gp_warp_mace, gp_round, tabpfn, mixed_gp."
        )

    def run(self) -> BOResult:
        cfg = BOConfig(
            n_init=self.n_init,
            n_iterations=self.n_iterations,
            batch_size=self.batch_size,
            n_candidates=self.n_candidates,
            candidate_sampler=self.candidate_sampler,
            nsga2_pop=self.nsga2_pop,
            nsga2_gens=self.nsga2_gens,
            seed=self.seed,
            acquisition=self.acquisition,
            use_bar_ei=self.use_bar_ei,
            acq_beta=self.acq_beta,
            output_transform=self.output_transform,
            input_transform=self.input_transform,
            recalibrator_name=self.recalibrator_name,
            recalibrator_min_history=self.recalibrator_min_history,
            pr_score_entropy_coef=self.pr_score_entropy_coef,
            pr_score_temp_floor=self.pr_score_temp_floor,
            pr_score_tr_hamming_radius=self.pr_score_tr_hamming_radius,
            pr_score_tr_cont_length=self.pr_score_tr_cont_length,
            pr_score_n_steps=self.pr_score_n_steps,
            pr_score_n_samples=self.pr_score_n_samples,
            pr_score_n_cont_candidates=self.pr_score_n_cont_candidates,
        )
        loop = BayesianOptimizationLoop(
            surrogate=self._build_surrogate(),
            search_space=self.search_space,
            objective_fn=self.objective_fn,
            config=cfg,
            wandb_run=self.wandb_run,
            optimal_value=self.optimal_value,
        )
        return loop.run()


__all__ = ["BoLoopMethod"]
