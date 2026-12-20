"""Main Bayesian optimization loop."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from itertools import product
from typing import Callable

import torch

from mvbo.acquisitions.ei import ExpectedImprovement
from mvbo.acquisitions.optimizer import AcquisitionOptimizer
from mvbo.acquisitions.pbest import ProbabilityOfBest
from mvbo.acquisitions.pi import ProbabilityOfImprovement
from mvbo.acquisitions.thompson import ThompsonSampling
from mvbo.acquisitions.ucb import UpperConfidenceBound
from mvbo.surrogates.base import BaseSurrogate
from mvbo.transforms.input_transforms import InputTransform, get_input_transform
from mvbo.transforms.output_transforms import OutputTransform, get_output_transform
from mvbo.utils.search_space import MixedVariableSearchSpace

logger = logging.getLogger(__name__)


@dataclass
class BOConfig:
    """Configuration for the BO loop."""

    n_init: int = 10                  # Number of random initial evaluations
    n_iterations: int = 50            # Number of BO iterations
    batch_size: int = 1               # Points to suggest per iteration
    n_candidates: int = 2000          # Candidates for acquisition optimizer
    candidate_sampler: str = "sobol" # "sobol" | "random" | "botorch_mixed" | "botorch_acqf" | "nsga2" | "pr_score" | "pr_score_tr"
    # NSGA-II acquisition maximiser (candidate_sampler="nsga2"), matching HEBO's
    # call site: EvolutionOpt(..., pop=100, iters=100). Note HEBO's EvolutionOpt
    # class default is iters=500; the value it actually runs is 100.
    nsga2_pop: int = 100
    nsga2_gens: int = 100
    seed: int = 0
    acquisition: str = "ei"         # "ei" | "ucb" | "cei" | "thompson" | "pbest" | "mace" | "pi"
    use_bar_ei: bool = True           # Use bar-distribution EI when available
    acq_beta: float = 2.0             # Beta for UCB (unused if EI is selected)
    output_transform: str = "standardize"  # "standardize" | "rank" | "log" | "none"
    input_transform: str = "normalize"     # "normalize" | "none"
    # Direction-D Tier-1 recalibration. None (default) leaves the BO loop
    # unchanged; "isotonic" fits sklearn isotonic on the BO trajectory's
    # accumulated PIT history; "aci" runs Gibbs--Candès EWMA scalar
    # bias-correction. See mvbo.recalibration.
    recalibrator_name: str | None = None
    recalibrator_min_history: int = 5  # Iters of PIT history before the recalibrator becomes non-identity
    # Oracle recalibration (recalibrator_name="oracle_isotonic"): instead of the
    # ~t-point online PIT history, refit the isotonic warp each iter on a fresh
    # held-out grid of `recalibrator_oracle_grid` points scored against the TRUE
    # objective at the current model state. Diagnostic for "is recalibration
    # data-limited, or is coverage simply not the BO-rank lever?" (Direction-D).
    recalibrator_oracle_grid: int = 256
    # pr_score / pr_score_tr exploration + trust-region knobs (all OFF by
    # default; see mvbo.acquisitions.pr_reparam.pr_score_optimize). Entropy
    # reg + temperature floor fight REINFORCE mode collapse; the Hamming-ball
    # TR (pr_score_tr only) restricts sampling to a ball around the current
    # incumbent.
    pr_score_entropy_coef: float = 0.0
    pr_score_temp_floor: float | None = None
    pr_score_tr_hamming_radius: int | None = None
    pr_score_tr_cont_length: float | None = None
    # pr_score / pr_score_tr REINFORCE budget (steps x samples x cont-candidates).
    # Defaults 64/32/8 are the historical effective values; set 32/8/4 to run the
    # Sobol-cost-matched "line" (~1024 acq point-evals/iter ~= the other arms' 2000).
    pr_score_n_steps: int = 64
    pr_score_n_samples: int = 32
    pr_score_n_cont_candidates: int = 8


@dataclass
class BOResult:
    """Stores the result of a BO run."""

    X_all: torch.Tensor               # All evaluated points, shape (n_init + n_iter, d)
    y_all: torch.Tensor               # All observed values, shape (n_init + n_iter,)
    best_values: list[float] = field(default_factory=list)  # Best value after each iteration
    best_x: torch.Tensor | None = None

    @property
    def best_y(self) -> float:
        return float(self.y_all.min())


# Output/input transforms are looked up by name in their respective
# registries (mvbo.transforms.{output,input}_transforms). These thin
# wrappers preserve the historical private-helper names; new code can call
# get_output_transform / get_input_transform directly.
def _make_output_transform(name: str) -> OutputTransform:
    return get_output_transform(name)


def _make_input_transform(name: str) -> InputTransform:
    return get_input_transform(name)


def _make_recalibrator(name: str | None, min_history: int = 5):
    """Build a Direction-D Tier-1 recalibrator by name. ``None`` returns ``None``."""
    if not name or str(name).lower() in {"none", "null", "off", "raw"}:
        return None
    canonical = str(name).lower()
    if canonical in {"isotonic", "iso"}:
        from mvbo.recalibration import IsotonicRecalibrator

        return IsotonicRecalibrator(min_history=min_history)
    if canonical in {"aci", "gibbs_candes"}:
        from mvbo.recalibration import ACIRecalibrator

        return ACIRecalibrator(min_history=max(1, min_history))
    if canonical in {"oracle_isotonic", "oracle", "oracle_iso"}:
        # Oracle = the same isotonic warp; bo_loop feeds it a large held-out PIT
        # sample at the current state instead of the online trajectory history.
        from mvbo.recalibration import IsotonicRecalibrator

        return IsotonicRecalibrator(min_history=min_history)
    raise ValueError(
        f"Unknown recalibrator_name={name!r}. Expected one of: "
        "None, 'raw', 'isotonic', 'aci', 'oracle_isotonic'."
    )


class BayesianOptimizationLoop:
    """Main BO loop: init -> surrogate fit -> acquire -> evaluate -> repeat.

    Supports any BaseSurrogate and any mixed-variable search space. The
    acquisition function defaults to EI (exact bar-distribution EI for TabPFN,
    Gaussian EI for GP).

    Args:
        surrogate: A BaseSurrogate instance (GP, TabPFN, etc.).
        search_space: The mixed-variable search space to optimize over.
        objective_fn: Callable(x: (d,) tensor) -> float. The expensive function.
        config: BO hyperparameters.
        wandb_run: Active wandb run for logging (or None to disable).
        optimal_value: Known global optimum of the objective (for simple regret).
        output_transform: OutputTransform instance (overrides config.output_transform).
        input_transform: InputTransform instance (overrides config.input_transform).
    """

    def __init__(
        self,
        surrogate: BaseSurrogate,
        search_space: MixedVariableSearchSpace,
        objective_fn: Callable[[torch.Tensor], float],
        config: BOConfig | None = None,
        wandb_run: object | None = None,
        optimal_value: float | None = None,
        output_transform: OutputTransform | None = None,
        input_transform: InputTransform | None = None,
    ) -> None:
        self.surrogate = surrogate
        self.search_space = search_space
        self.objective_fn = objective_fn
        self.config = config or BOConfig()
        self.wandb_run = wandb_run
        self.optimal_value = optimal_value
        # "nsga2" is handled in run() (it needs the acquisition's multi-objective
        # view, which AcquisitionOptimizer's scalar contract cannot express), so
        # this instance is only ever the Sobol fallback for that path.
        self._optimizer = AcquisitionOptimizer(
            n_candidates=self.config.n_candidates,
            sampler=("sobol" if self.config.candidate_sampler == "nsga2"
                     else self.config.candidate_sampler),
            seed=self.config.seed,
            pr_score_entropy_coef=self.config.pr_score_entropy_coef,
            pr_score_temp_floor=self.config.pr_score_temp_floor,
            pr_score_tr_hamming_radius=self.config.pr_score_tr_hamming_radius,
            pr_score_tr_cont_length=self.config.pr_score_tr_cont_length,
            pr_score_n_steps=self.config.pr_score_n_steps,
            pr_score_n_samples=self.config.pr_score_n_samples,
            pr_score_n_cont_candidates=self.config.pr_score_n_cont_candidates,
        )
        self._output_transform: OutputTransform = (
            output_transform
            if output_transform is not None
            else _make_output_transform(self.config.output_transform)
        )
        self._input_transform: InputTransform = (
            input_transform
            if input_transform is not None
            else _make_input_transform(self.config.input_transform)
        )

        # Direction-D Tier-1 recalibrator (None if disabled). PIT history is
        # accumulated across BO iters; the recalibrator's CDF warp is applied
        # inside the Bar-EI computation so the acquisition sees the recalibrated
        # predictive, not the surrogate's raw output. PIT logged at
        # diagnostics/pit_at_proposed is still the UNCALIBRATED PIT so the
        # next-iter recalibrator update is unbiased (we never push a
        # post-recalibration PIT back into the same recalibrator's history).
        self._recalibrator = _make_recalibrator(
            self.config.recalibrator_name,
            min_history=self.config.recalibrator_min_history,
        )
        self._pit_history: list[float] = []
        # Constraint-violation / feasibility bookkeeping. Populated from
        # `objective_fn.last_eval_info` when the objective is a constraint-aware
        # adapter (e.g. bocode engineering benchmarks); stays empty/None
        # otherwise, in which case no feasibility keys are added to step_diag.
        self._last_batch_eval_infos: list[dict | None] = []
        self._n_feasible_total: int = 0
        self._first_feasible_iter: int | None = None
        # Full constraint matrix + raw (unfolded) objective, buffered across
        # ALL iterations (init design + each BO step), in RAW input space,
        # aligned row-for-row with X_all. Populated from
        # `_last_batch_eval_infos` at the same points feasibility is counted
        # (see `_accumulate_constraint_buffers`). Stays `None` for the whole
        # run when the objective has no constraint notion (synthetic
        # benchmarks) -- a no-op, so the "cei" acquisition path is simply
        # never selected for them (falls back to plain EI).
        self._G_all: torch.Tensor | None = None
        self._raw_obj_all: torch.Tensor | None = None
        # CEI-on-unconstrained-objective fallback: warn once, not every iter.
        self._cei_fallback_warned: bool = False
        # Oracle recalibration mode: refit the warp each iter on a held-out grid
        # scored against the true objective, not the online PIT history.
        self._oracle_recal = str(self.config.recalibrator_name or "").lower() in {
            "oracle_isotonic", "oracle", "oracle_iso"
        }
        self._last_oracle_diag: dict[str, float] = {}

    def run(self) -> BOResult:
        """Execute the full BO loop.

        Returns:
            BOResult with all evaluations and best-value trajectory.
        """
        from mvbo.utils.calibration import calibration_diagnostics_at_x
        from mvbo.utils.logging import build_step_diagnostics, log_final, log_init, log_iteration

        cfg = self.config
        torch.manual_seed(cfg.seed)

        # MACE returns a one-hot over the candidate pool (a uniform pick off the
        # Pareto front cannot be expressed as a dense per-candidate score), so
        # `topk` batching and the BoTorch acquisition path are both meaningless
        # for it. Fail here rather than after n_init objective evaluations.
        if cfg.acquisition == "mace":
            if cfg.batch_size != 1:
                raise ValueError(
                    "acquisition='mace' supports batch_size=1 only; got "
                    f"{cfg.batch_size}. The Pareto pick selects a single point."
                )
            if cfg.candidate_sampler in {"botorch", "botorch_acqf", "botorch_mixed", "gradient"}:
                raise ValueError(
                    f"acquisition='mace' requires a batched candidate pool "
                    f"(candidate_sampler='sobol', 'random' or 'nsga2'); got "
                    f"{cfg.candidate_sampler!r}. MACE is set-relative — it scores "
                    f"the whole pool at once and has no single-point BoTorch form."
                )
        if cfg.candidate_sampler == "nsga2" and cfg.acquisition != "mace":
            # The NSGA-II path evolves the acquisition's Pareto front, so it needs
            # the multi-objective view that only MACE exposes (`.objectives`).
            raise ValueError(
                f"candidate_sampler='nsga2' currently requires acquisition='mace'; "
                f"got {cfg.acquisition!r}."
            )

        t_start = time.perf_counter()

        # --- Initial design: scrambled Sobol (matched to TuRBO/MCBO baselines) ---
        logger.info(f"Collecting {cfg.n_init} initial Sobol evaluations (seed={cfg.seed})...")
        X_init = self.search_space.sample_sobol(cfg.n_init, seed=cfg.seed)
        y_init = self._evaluate_batch(X_init)

        # Feasibility of the initial design — counted here BEFORE the first
        # X_next evaluation overwrites `_last_batch_eval_infos`. Convention:
        # first_feasible_iter = 0 means "already feasible in the initial
        # design" (BO iterations below are 1-indexed). No-op for non-adapter
        # benchmarks (all infos None).
        init_infos = [info for info in self._last_batch_eval_infos if info is not None]
        if init_infos:
            self._n_feasible_total = sum(1 for info in init_infos if info["feasible"])
            if self._n_feasible_total > 0:
                self._first_feasible_iter = 0
        self._accumulate_constraint_buffers(self._last_batch_eval_infos)

        X_all = X_init
        y_all = y_init
        best_values = [float(y_all.min())]
        logger.info(f"Init best: {best_values[0]:.4f}")

        log_init(self.wandb_run, y_init.tolist(), elapsed_s=time.perf_counter() - t_start)

        # --- BO iterations ---
        for iteration in range(cfg.n_iterations):
            iter_start = time.perf_counter()
            y_best_before = float(y_all.min())

            cat_dims = self.search_space.categorical_dims
            cat_cardinalities = self.search_space.cat_cardinalities
            int_dims = self.search_space.integer_dims
            int_cardinalities = self.search_space.int_cardinalities
            cont_and_int = self.search_space.continuous_dims + int_dims

            # Fit and apply input transform
            self._input_transform.fit(X_all, cat_dims, cont_and_int)
            X_t = self._input_transform.transform(X_all)

            # Fit and apply output transform
            self._output_transform.fit(y_all)
            y_t = self._output_transform.transform(y_all)

            # Fit surrogate on transformed data
            self.surrogate.fit(
                X_t,
                y_t,
                cat_dims=cat_dims or None,
                cat_cardinalities=cat_cardinalities or None,
                int_dims=int_dims or None,
                int_cardinalities=int_cardinalities or None,
            )

            # Direction-D Tier-1: refit recalibrator on the accumulated PIT
            # history BEFORE the acquisition consumes the predictive. The
            # recalibrator's update is idempotent on full-history input
            # (isotonic refits from scratch; ACI processes only new entries).
            if self._recalibrator is not None:
                if self._oracle_recal:
                    # Best-achievable recalibration: fit the warp on a large
                    # held-out PIT sample at the CURRENT model state (surrogate
                    # just fitted above), scored against the true objective.
                    oracle_pits = self._oracle_pit_sample()
                    if len(oracle_pits) >= self.config.recalibrator_min_history:
                        self._recalibrator.update(oracle_pits)
                    # Out-of-sample guardrail: an INDEPENDENT grid the warp was
                    # NOT fit on, so post-warp KS-uniformity is non-vacuous.
                    val_pits = self._oracle_pit_sample()
                    self._last_oracle_diag = self._oracle_robustness_diag(oracle_pits, val_pits)
                    logger.info(
                        "recalibrator=%s refit at iter %d on oracle grid n=%d (val n=%d)",
                        self.config.recalibrator_name, iteration + 1, len(oracle_pits), len(val_pits),
                    )
                elif self._pit_history:
                    self._recalibrator.update(self._pit_history)
                    logger.info(
                        "recalibrator=%s refit at iter %d on PIT history n=%d",
                        self.config.recalibrator_name, iteration + 1, len(self._pit_history),
                    )

            # Build acquisition in transformed output space.
            if cfg.acquisition == "ei":
                y_best_t = float(y_t.min())
                acq_fn = ExpectedImprovement(
                    y_best=y_best_t,
                    use_bar_distribution=cfg.use_bar_ei,
                    recalibrator=self._recalibrator,
                )
            elif cfg.acquisition == "pi":
                # Probability of improvement at the incumbent: the in-class control
                # for prop:c3-quantile. PI reports F(y_best | x), a level-set
                # functional of the predictive CDF, so a monotone recalibration map
                # applied uniformly over the candidate set relabels quantile levels
                # without reordering candidates -- unlike EI, whose integral below
                # the incumbent lets two crossing predictives exchange places.
                #
                # The recalibrator MUST be threaded here. `ucb`, `thompson`, `pbest`
                # and `mace` silently ignore `bo.recalibrator_name`; a PI wired in
                # their style would run all four warps on the identical raw
                # predictive and return a perfect null for the wrong reason.
                #
                # `bo.use_bar_ei` is not consulted: it is an EI/CEI-internal
                # sub-choice. PI uses the bar predictive unconditionally.
                y_best_t = float(y_t.min())
                acq_fn = ProbabilityOfImprovement(
                    y_best=y_best_t,
                    recalibrator=self._recalibrator,
                )
            elif cfg.acquisition == "ucb":
                acq_fn = UpperConfidenceBound(beta=cfg.acq_beta)
            elif cfg.acquisition == "cei":
                acq_fn = self._build_cei_acquisition(X_t, y_t, cat_dims, cat_cardinalities, int_dims, int_cardinalities)
            elif cfg.acquisition == "thompson":
                # Marginal TS / p_best sampling: one independent draw per
                # candidate from the bar distribution, argmax over the shared
                # candidate batch. Same single batched forward pass as EI.
                # See docs/prereg_pbest_selection.md.
                acq_fn = ThompsonSampling()
            elif cfg.acquisition == "pbest":
                # Exact probability-of-best over the candidate set (the mode of
                # the same p_best distribution marginal TS samples from). Set-
                # relative: requires the optimizer's single batched evaluation.
                acq_fn = ProbabilityOfBest()
            elif cfg.acquisition == "mace":
                # HEBO's 3-objective acquisition ensemble (LCB, logEI, logPI) with
                # a uniform pick off the Pareto front. Set-relative like `pbest`:
                # one batched forward pass over the shared candidate pool, then a
                # front computed across that pool.
                #
                # This exists to split the frozen-corpus contrast
                # `hebo_gp - hebo_gp_ei` (= MACE + NSGA-II + HEBO's loop, +0.354)
                # into its factors. Paired with surrogate `gp_warp_mace`, the only
                # difference from `hebo_gp_ei` is this selection rule.
                #
                # tau is HEBO's `py_best`: the surrogate's PREDICTED mean at the
                # incumbent, not the observed minimum (hebo/optimizers/hebo.py:151).
                from mvbo.acquisitions.mace import MACE, mace_kappa

                incumbent_idx = int(y_t.argmin())
                with torch.no_grad():
                    py_best, _ = self.surrogate.predict(X_t[incumbent_idx : incumbent_idx + 1])
                acq_fn = MACE(
                    tau=float(py_best.reshape(-1)[0]),
                    kappa=mace_kappa(n_obs=X_t.shape[0], dim=X_t.shape[1]),
                    seed=cfg.seed + 11000 + iteration,
                )
            else:
                raise ValueError(
                    f"Unknown acquisition: {cfg.acquisition!r}. "
                    f"Expected 'ei', 'ucb', 'cei', 'thompson', 'pbest', 'mace', or 'pi'."
                )

            # Wrap acquisition function to apply input transform to raw candidates
            input_transform = self._input_transform

            def transformed_acq(
                X_raw: torch.Tensor, surrogate: BaseSurrogate
            ) -> torch.Tensor:
                return acq_fn(input_transform.transform(X_raw), surrogate)

            # Optimise acquisition
            use_botorch_optimizer = cfg.candidate_sampler in {"botorch", "botorch_acqf", "botorch_mixed"}
            if cfg.candidate_sampler == "nsga2":
                # Evolve MACE's 3-objective front instead of drawing one Sobol
                # pool. Everything else is held fixed, so `gp_warp_mace_nsga2`
                # minus `gp_warp_mace` isolates THE MAXIMISER — the contrast the
                # paper claims via `hebo_gp - hebo_gp_ei` but does not have.
                from mvbo.acquisitions.nsga2 import nsga2_front

                front = nsga2_front(
                    objectives_fn=lambda X_raw: acq_fn.objectives(
                        input_transform.transform(X_raw), self.surrogate
                    ),
                    search_space=self.search_space,
                    pop=cfg.nsga2_pop,
                    n_gen=cfg.nsga2_gens,
                    seed=cfg.seed + 21000 + iteration,
                    x0=X_all[int(y_all.argmin())],   # HEBO's initial_suggest=best_x
                )
                if front is None or front.shape[0] == 0:
                    logger.warning("NSGA-II returned no solution; falling back to Sobol.")
                    X_next = self._optimizer.optimize(
                        acquisition_fn=transformed_acq,
                        surrogate=self.surrogate,
                        search_space=self.search_space,
                        batch_size=cfg.batch_size,
                    )
                else:
                    # Same seeded uniform pick off the front as the Sobol path —
                    # only the candidate SET differs. (HEBO also picks uniformly
                    # off its front when n_suggestions == 1, hebo.py:182.)
                    sel = transformed_acq(front, self.surrogate)
                    X_next = front[int(sel.argmax())].unsqueeze(0)
            elif use_botorch_optimizer:
                from mvbo.surrogates.gp_surrogate import GPSurrogate
                from mvbo.surrogates.mixed_gp_surrogate import MixedGPSurrogate
                from mvbo.surrogates.tabpfn_surrogate import TabPFNSurrogate

                can_use_botorch = False
                if isinstance(self.surrogate, GPSurrogate):
                    can_use_botorch = not self.surrogate.use_manifold_learning and self.surrogate.model is not None
                elif isinstance(self.surrogate, MixedGPSurrogate):
                    can_use_botorch = self.surrogate.model is not None
                elif isinstance(self.surrogate, TabPFNSurrogate):
                    can_use_botorch = (
                        getattr(self.surrogate, "backend", "tabpfn") == "botorch_pfn"
                        and self.surrogate.model is not None
                    )

                if not can_use_botorch:
                    logger.warning(
                        "candidate_sampler='%s' is only supported for plain GP, MixedGP, or the TabPFN BoTorch PFN backend; "
                        "falling back to Sobol sampler for this surrogate.",
                        cfg.candidate_sampler,
                    )
                    fallback_optimizer = AcquisitionOptimizer(
                        n_candidates=cfg.n_candidates,
                        sampler="sobol",
                        seed=cfg.seed,
                    )
                    X_next = fallback_optimizer.optimize(
                        acquisition_fn=transformed_acq,
                        surrogate=self.surrogate,
                        search_space=self.search_space,
                        batch_size=cfg.batch_size,
                    )
                else:
                    model = self.surrogate.model
                    if cfg.acquisition == "ei":
                        from botorch.acquisition.analytic import ExpectedImprovement as BoExpectedImprovement

                        botorch_acqf = BoExpectedImprovement(model=model, best_f=float(y_t.min()), maximize=False)
                    elif cfg.acquisition == "ucb":
                        from botorch.acquisition.analytic import UpperConfidenceBound as BoUpperConfidenceBound

                        botorch_acqf = BoUpperConfidenceBound(model=model, beta=cfg.acq_beta, maximize=False)
                    else:
                        raise ValueError(
                            f"Acquisition {cfg.acquisition!r} is not supported with a botorch "
                            f"candidate sampler. Expected 'ei' or 'ucb'; 'thompson' needs the "
                            f"sobol/random sampler (batched candidate scoring)."
                        )

                    lb, ub = [], []
                    for var in self.search_space.variables:
                        if var.var_type in ("continuous", "integer"):
                            if cfg.input_transform == "normalize":
                                lb.append(0.0)
                                ub.append(1.0)
                            else:
                                lo, hi = var.bounds
                                lb.append(float(lo))
                                ub.append(float(hi))
                        else:
                            lb.append(0.0)
                            ub.append(float(len(var.categories) - 1))
                    bounds_t = torch.tensor([lb, ub], dtype=torch.float64)

                    cat_dims = self.search_space.categorical_dims
                    if cfg.candidate_sampler in {"botorch", "botorch_acqf"}:
                        fixed_features_list = [{}] if cat_dims else None
                        X_next_t = self._optimizer.optimize(
                            acquisition_fn=transformed_acq,
                            surrogate=self.surrogate,
                            search_space=self.search_space,
                            batch_size=cfg.batch_size,
                            botorch_acqf=botorch_acqf,
                            botorch_bounds=bounds_t,
                            fixed_features_list=fixed_features_list,
                        )
                        X_next = self.search_space.clamp(
                            self._input_transform.untransform(X_next_t)
                        )
                    else:
                        fixed_features_list = [{}]
                        if cat_dims:
                            cat_values = [
                                list(range(len(self.search_space.variables[d].categories)))
                                for d in cat_dims
                            ]
                            n_fixed = 1
                            for vals in cat_values:
                                n_fixed *= len(vals)
                            max_fixed_features = 256
                            if n_fixed > max_fixed_features:
                                logger.warning(
                                    "Too many categorical assignments (%d) for botorch_mixed; "
                                    "falling back to Sobol sampler.",
                                    n_fixed,
                                )
                                fallback_optimizer = AcquisitionOptimizer(
                                    n_candidates=cfg.n_candidates,
                                    sampler="sobol",
                                    seed=cfg.seed,
                                )
                                X_next = fallback_optimizer.optimize(
                                    acquisition_fn=transformed_acq,
                                    surrogate=self.surrogate,
                                    search_space=self.search_space,
                                    batch_size=cfg.batch_size,
                                )
                            else:
                                fixed_features_list = [
                                    {d: float(v) for d, v in zip(cat_dims, combo)}
                                    for combo in product(*cat_values)
                                ]
                                X_next_t = self._optimizer.optimize(
                                    acquisition_fn=transformed_acq,
                                    surrogate=self.surrogate,
                                    search_space=self.search_space,
                                    batch_size=cfg.batch_size,
                                    botorch_acqf=botorch_acqf,
                                    botorch_bounds=bounds_t,
                                    fixed_features_list=fixed_features_list,
                                )
                                X_next = self.search_space.clamp(
                                    self._input_transform.untransform(X_next_t)
                                )
                        else:
                            X_next_t = self._optimizer.optimize(
                                acquisition_fn=transformed_acq,
                                surrogate=self.surrogate,
                                search_space=self.search_space,
                                batch_size=cfg.batch_size,
                                botorch_acqf=botorch_acqf,
                                botorch_bounds=bounds_t,
                                fixed_features_list=fixed_features_list,
                            )
                            X_next = self.search_space.clamp(
                                self._input_transform.untransform(X_next_t)
                            )
            else:
                # Current best-so-far RAW incumbent, for the pr_score_tr
                # Hamming-ball trust region (every other sampler ignores it).
                # X_all/y_all always have >= n_init rows here, so argmin is safe.
                incumbent = X_all[y_all.argmin()]
                X_next = self._optimizer.optimize(
                    acquisition_fn=transformed_acq,
                    surrogate=self.surrogate,
                    search_space=self.search_space,
                    batch_size=cfg.batch_size,
                    incumbent=incumbent,
                )

            # Evaluate objective (raw space)
            y_next = self._evaluate_batch(X_next)

            X_all = torch.cat([X_all, X_next], dim=0)
            y_all = torch.cat([y_all, y_next], dim=0)

            y_best_new = float(y_all.min())
            best_values.append(y_best_new)
            elapsed = time.perf_counter() - iter_start
            elapsed_total = time.perf_counter() - t_start

            logger.info(
                f"Iter {iteration + 1:03d}/{cfg.n_iterations}: "
                f"y_next={float(y_next.min()):.4f}, best={y_best_new:.4f}, "
                f"time={elapsed:.1f}s"
            )

            acq_at_next = 0.0
            try:
                with torch.no_grad():
                    acq_at_next = float(transformed_acq(X_next, self.surrogate).max().item())
            except Exception:
                pass

            step_diag = build_step_diagnostics(
                train_X=X_all,
                cat_dims=cat_dims,
                acq_value_at_x_next=acq_at_next,
                y_best_before=y_best_before,
                y_next=float(y_next.min()),
                cat_cardinalities=cat_cardinalities,
                x_next=X_next,
                surrogate=self.surrogate,
            )

            # Feasibility / constraint-violation diagnostics — only populated
            # when the objective is a constraint-aware adapter (e.g. bocode
            # engineering benchmarks via `_BocodeAdapter.last_eval_info`).
            # Non-adapter benchmarks leave `_last_batch_eval_infos` full of
            # Nones, so this is a no-op (zero behaviour change) for them.
            batch_infos = [info for info in self._last_batch_eval_infos if info is not None]
            if batch_infos:
                n_feasible_batch = sum(1 for info in batch_infos if info["feasible"])
                self._n_feasible_total += n_feasible_batch
                if self._first_feasible_iter is None and n_feasible_batch > 0:
                    self._first_feasible_iter = iteration + 1
                step_diag["feasible"] = (
                    bool(batch_infos[0]["feasible"])
                    if len(batch_infos) == 1
                    else n_feasible_batch / len(batch_infos)
                )
                step_diag["violation"] = max(info["violation"] for info in batch_infos)
                step_diag["n_feasible_total"] = self._n_feasible_total
                step_diag["first_feasible_iter"] = self._first_feasible_iter
            self._accumulate_constraint_buffers(self._last_batch_eval_infos)

            # Calibration diagnostic suite at the proposed point. The surrogate
            # is still fitted on the PRE-iter training set, so the predictive
            # F̂_x(y_next) here is the *next-step* predictive — exactly what
            # mirrors the BO acquisition decision that drove this iter. PIT
            # alone is necessary-not-sufficient for multimodal bar predictives
            # (Gneiting et al. 2007); the full suite (NLL, CRPS, mode count,
            # quantiles) is the diagnostic for that case.
            # See mvbo.utils.calibration.calibration_diagnostics_at_x.
            try:
                X_next_t = self._input_transform.transform(X_next)
                y_next_t = float(self._output_transform.transform(y_next).min().item())
                calib_diags = calibration_diagnostics_at_x(
                    self.surrogate, X_next_t[0], y_next_t
                )
            except Exception as exc:  # noqa: BLE001 — degrade gracefully
                logger.debug(
                    "Calibration diagnostics failed (iter %d): %s",
                    iteration + 1, exc,
                )
                calib_diags = {
                    k: math.nan for k in (
                        "pit", "nll", "crps", "n_modes", "entropy", "width_5_95",
                        "q10", "q25", "q50", "q75", "q90",
                    )
                }
            for diag_key, diag_val in calib_diags.items():
                step_diag[f"diagnostics/{diag_key}_at_proposed"] = diag_val

            # Direction-D Tier-1: accumulate the UNCALIBRATED PIT (the
            # surrogate's raw prediction quality at the proposed point) into
            # the recalibrator's training history. Recalibrated PITs are NOT
            # fed back (that would create a fixed point of the warp and
            # collapse adaptation). For analysis, log the recalibrator state
            # at this iter so the W&B trace captures the warp's trajectory.
            pit_raw = calib_diags.get("pit", math.nan)
            if self._recalibrator is not None and isinstance(pit_raw, float) and math.isfinite(pit_raw):
                self._pit_history.append(float(pit_raw))
            if self._recalibrator is not None:
                step_diag["diagnostics/recalibrator_name"] = self.config.recalibrator_name or ""
                step_diag["diagnostics/recalibrator_n_history"] = float(len(self._pit_history))
                if self._oracle_recal and self._last_oracle_diag:
                    step_diag.update(self._last_oracle_diag)
                alpha = getattr(self._recalibrator, "alpha", None)
                if alpha is not None:
                    step_diag["diagnostics/recalibrator_alpha"] = float(alpha)
                # Recalibrated PIT for ablation analysis. Same y_next, same x,
                # but apply the (already-fitted, pre-update) warp to the PIT
                # the surrogate would have produced. Useful for "did the warp
                # actually move calibration?" without re-running BO.
                if isinstance(pit_raw, float) and math.isfinite(pit_raw):
                    try:
                        warped = self._recalibrator.warp_cdf(pit_raw)
                        step_diag["diagnostics/pit_recalibrated_at_proposed"] = (
                            float(warped) if not hasattr(warped, "shape") else float(warped)
                        )
                    except Exception:  # noqa: BLE001
                        step_diag["diagnostics/pit_recalibrated_at_proposed"] = math.nan

            log_iteration(
                run=self.wandb_run,
                iteration=iteration + 1,
                y_next=float(y_next.min()),
                y_best=y_best_new,
                n_evals=X_all.shape[0],
                elapsed_s=elapsed_total,
                optimal_value=self.optimal_value,
                extra=step_diag,
            )

        best_idx = y_all.argmin()
        result = BOResult(
            X_all=X_all,
            y_all=y_all,
            best_values=best_values,
            best_x=X_all[best_idx],
        )

        log_final(self.wandb_run, result, optimal_value=self.optimal_value)
        return result

    def _oracle_pit_sample(self) -> list[float]:
        """PIT sample at the current model state on a held-out grid scored
        against the TRUE objective. The oracle recalibrator fits its warp on
        this (vs the online trajectory's ~t points), removing the
        "recalibration was data-limited" objection. Uses a single batched
        predictive forward over the grid (see :meth:`_batch_pit`)."""
        n = max(1, int(self.config.recalibrator_oracle_grid))
        X_grid = self.search_space.sample_random(n)
        y_grid = self._evaluate_batch(X_grid)
        X_grid_t = self._input_transform.transform(X_grid)
        y_grid_t = self._output_transform.transform(y_grid)
        return self._batch_pit(X_grid_t, y_grid_t)

    def _batch_pit(self, X_t: torch.Tensor, y_t: torch.Tensor) -> list[float]:
        """PIT for a batch of (x, y) via ONE surrogate forward + a vectorised
        bar CDF — the same batched ``predict_distribution`` pattern the
        acquisition uses. Falls back to per-point ``pit_at_x`` when the
        surrogate exposes no batched bar predictive (e.g. a GP)."""
        from mvbo.utils.calibration import pit_at_x

        m = int(X_t.shape[0])
        y_arr = torch.as_tensor(y_t, dtype=torch.float64).reshape(-1)

        dist = None
        try:
            dist = self.surrogate.predict_distribution(X_t)
        except Exception:  # noqa: BLE001
            dist = None

        extracted = self._extract_batch_bar(dist, m) if dist is not None else None
        self._oracle_batched = extracted is not None
        if extracted is not None:
            borders, probs2d = extracted                       # (B+1,), (m, B)
            widths = (borders[1:] - borders[:-1]).clamp(min=1e-12)  # (B,)
            lower = borders[:-1]                               # (B,)
            contrib = ((y_arr[:, None] - lower[None, :]) / widths[None, :]).clamp(0.0, 1.0)
            pit = (probs2d * contrib).sum(dim=1)               # (m,)
            return [float(p) for p in pit.tolist() if math.isfinite(p)]

        # Fallback: per-point (GP surrogate / unrecognised bar shape).
        pits: list[float] = []
        for i in range(m):
            try:
                p = pit_at_x(self.surrogate, X_t[i], float(y_arr[i]))
            except Exception:  # noqa: BLE001
                continue
            if isinstance(p, float) and math.isfinite(p):
                pits.append(p)
        return pits

    @staticmethod
    def _extract_batch_bar(dist, m: int):
        """Extract ``(borders (B+1,), probs (m, B))`` from a *batched* bar
        predictive, or ``None``. Unlike ``calibration._extract_bar_distribution``
        (which collapses to a single row), this keeps the batch dimension."""
        if isinstance(dist, dict):
            try:
                borders_raw = dist["criterion"].borders
                logits = torch.as_tensor(dist["logits"])
                probs = torch.softmax(logits, dim=-1).to(torch.float64)
            except (KeyError, TypeError, AttributeError):
                return None
        elif hasattr(dist, "borders") and hasattr(dist, "probabilities"):
            borders_raw = dist.borders
            probs = torch.as_tensor(dist.probabilities, dtype=torch.float64)
        else:
            return None
        probs2d = probs.reshape(-1, probs.shape[-1])
        if probs2d.shape[0] != m:
            return None
        borders = torch.as_tensor(borders_raw, dtype=torch.float64)
        # pip tabpfn>=8 keeps these on the model device; the caller's y_arr is CPU,
        # so hand back CPU tensors (m x B float64 is small) to keep _batch_pit single-device.
        return borders.detach().cpu(), probs2d.detach().cpu()

    def _oracle_robustness_diag(
        self, fit_pits: list[float], val_pits: list[float] | None = None
    ) -> dict[str, float]:
        """Guardrail diagnostics. The meaningful check is post-warp KS-uniformity
        on an INDEPENDENT validation grid (the warp was NOT fit on it) — so a
        null BO-rank result cannot be dismissed as 'your oracle was not actually
        calibrated'. In-sample (fit-grid) KS is also logged but is near-vacuous
        for isotonic and only confirms the warp mechanism ran."""
        import numpy as np
        from scipy.stats import kstest

        out: dict[str, float] = {"diagnostics/oracle_grid_n": float(len(fit_pits))}
        out["diagnostics/oracle_batched"] = 1.0 if getattr(self, "_oracle_batched", False) else 0.0

        def _ks(p) -> float:
            try:
                return float(kstest(np.asarray(p, dtype=float), "uniform").pvalue)
            except Exception:  # noqa: BLE001
                return math.nan

        def _warp(p):
            return np.asarray(self._recalibrator.warp_cdf(np.asarray(p, dtype=float)), dtype=float)

        if len(fit_pits) >= 3:
            fa = np.asarray(fit_pits, dtype=float)
            out["diagnostics/oracle_fit_pit_mean_pre"] = float(fa.mean())
            out["diagnostics/oracle_fit_pit_ks_p_pre"] = _ks(fa)
            if self._recalibrator is not None:
                wf = _warp(fa)
                out["diagnostics/oracle_fit_pit_mean_post"] = float(wf.mean())
                out["diagnostics/oracle_fit_pit_ks_p_post"] = _ks(wf)
        if val_pits and len(val_pits) >= 3 and self._recalibrator is not None:
            va = np.asarray(val_pits, dtype=float)
            out["diagnostics/oracle_val_pit_mean_pre"] = float(va.mean())
            out["diagnostics/oracle_val_pit_ks_p_pre"] = _ks(va)
            wv = _warp(va)
            out["diagnostics/oracle_val_pit_mean_post"] = float(wv.mean())
            out["diagnostics/oracle_val_pit_ks_p_post"] = _ks(wv)
        return out

    def _accumulate_constraint_buffers(self, infos: list[dict | None]) -> None:
        """Append one batch's raw constraints + raw objective to `_G_all` /
        `_raw_obj_all`, aligned row-for-row with the corresponding rows just
        appended to `X_all` (init design, or one BO iteration's batch).

        No-op (both stay `None` for the whole run) whenever the objective has
        no constraint notion: `info is None` (no adapter -- e.g. synthetic
        benchmarks) or `info["constraints"] is None` (an adapter present but
        the wrapped problem reports zero constraints). This is a per-objective
        invariant (`last_eval_info` is either always populated with the same
        contract, or never populated at all -- see `BaseBenchmark` /
        `_BocodeAdapter`), so once triggered it holds for the rest of the run.
        """
        rows_g: list[list[float]] = []
        rows_raw: list[float] = []
        for info in infos:
            if info is None or info.get("constraints") is None:
                return
            rows_g.append([float(v) for v in info["constraints"]])
            rows_raw.append(float(info["raw_objective"]))

        G_batch = torch.tensor(rows_g, dtype=torch.float64)
        raw_batch = torch.tensor(rows_raw, dtype=torch.float64)
        self._G_all = G_batch if self._G_all is None else torch.cat([self._G_all, G_batch], dim=0)
        self._raw_obj_all = (
            raw_batch if self._raw_obj_all is None else torch.cat([self._raw_obj_all, raw_batch], dim=0)
        )

    def _build_cei_acquisition(
        self,
        X_t: torch.Tensor,
        y_t: torch.Tensor,
        cat_dims: list[int],
        cat_cardinalities: list[int],
        int_dims: list[int],
        int_cardinalities: list[int],
    ):
        """Build the "cei" acquisition for this iteration.

        If the objective has no constraint notion (`_G_all is None`), CEI is
        a no-op-equivalent: fall back to plain EI (warn once, not every
        iter) -- this is the same `ExpectedImprovement` construction as the
        "ei" branch above, so a run on an unconstrained benchmark with
        `acquisition="cei"` is indistinguishable from `acquisition="ei"`.
        Otherwise, fit one fresh `GPSurrogate` per constraint column (on the
        same transformed X the objective surrogate sees, target standardised
        per-column like `y`) and wrap them + a base EI (incumbent = best
        FEASIBLE point, or best-penalised point if none feasible yet) in a
        `ConstrainedExpectedImprovement`.
        """
        from mvbo.acquisitions.constrained_ei import (
            ConstrainedExpectedImprovement,
            _StandardizedConstraintModel,
            feasible_incumbent,
        )

        if self._G_all is None:
            if not self._cei_fallback_warned:
                logger.warning(
                    "bo.acquisition='cei' requested but the objective reports "
                    "no constraints (last_eval_info['constraints'] is None, or "
                    "the objective never populates last_eval_info) -- CEI is a "
                    "no-op on this benchmark; falling back to plain EI for the "
                    "whole run."
                )
                self._cei_fallback_warned = True
            return ExpectedImprovement(
                y_best=float(y_t.min()),
                use_bar_distribution=self.config.use_bar_ei,
                recalibrator=self._recalibrator,
            )

        from mvbo.surrogates.gp_surrogate import GPSurrogate
        from mvbo.transforms.output_transforms import Standardize

        constraint_models = []
        for j in range(self._G_all.shape[1]):
            g_col = self._G_all[:, j].to(torch.float64)
            g_transform = Standardize()
            g_transform.fit(g_col)
            g_col_std = g_transform.transform(g_col)

            cm = GPSurrogate()
            cm.fit(
                X_t,
                g_col_std,
                cat_dims=cat_dims or None,
                cat_cardinalities=cat_cardinalities or None,
                int_dims=int_dims or None,
                int_cardinalities=int_cardinalities or None,
            )
            constraint_models.append(
                _StandardizedConstraintModel(cm, g_transform.mean_, g_transform.std_)
            )

        y_best_t = feasible_incumbent(y_t, self._G_all)
        base_ei = ExpectedImprovement(
            y_best=y_best_t,
            use_bar_distribution=self.config.use_bar_ei,
            recalibrator=self._recalibrator,
        )
        return ConstrainedExpectedImprovement(base_ei, constraint_models)

    def _evaluate_batch(self, X: torch.Tensor) -> torch.Tensor:
        """Evaluate the objective at each row of X.

        Args:
            X: (n, d) batch of points.

        Returns:
            (n,) objective values.
        """
        values = []
        infos: list[dict | None] = []
        for i in range(X.shape[0]):
            val = self.objective_fn(X[i])
            values.append(float(val))
            infos.append(getattr(self.objective_fn, "last_eval_info", None))
        self._last_batch_eval_infos = infos
        return torch.tensor(values, dtype=torch.float64)
