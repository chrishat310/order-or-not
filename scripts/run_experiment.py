"""Main experiment entry point.

Usage:
    python scripts/run_experiment.py
    python scripts/run_experiment.py surrogate.name=tabpfn bo.n_iterations=30
    python scripts/run_experiment.py logging.use_wandb=true
    python scripts/run_experiment.py --multirun hydra/launcher=euler surrogate.name=gp,tabpfn bo.seed=0,1,2
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

log = logging.getLogger(__name__)

# ── ANSI colours (degrade gracefully if terminal doesn't support them) ────────
_B  = "\033[1m"       # bold
_C  = "\033[96m"      # cyan
_G  = "\033[92m"      # green
_DIM = "\033[2m"      # dim
_R  = "\033[0m"       # reset


def _prompt_run_name(default_name: str, cfg: DictConfig) -> tuple[str, list[str]]:
    """Interactively prompt the user for a run name and optional tags.

    Shows a summary of the key experiment settings so the user can make an
    informed choice. Pressing Enter accepts the auto-generated default.

    Returns:
        (run_name, tags) — both ready to pass to wandb.
    """
    n_evals = cfg.bo.n_init + cfg.bo.n_iterations

    print(f"\n{_B}{_C}{'─' * 52}{_R}")
    print(f"{_B}{_C}  New experiment run{_R}")
    print(f"{_B}{_C}{'─' * 52}{_R}")
    print(f"  {'Surrogate':<14} {_B}{cfg.surrogate.name}{_R}")
    print(f"  {'Benchmark':<14} {_B}{cfg.benchmark.name}{_R}")
    print(f"  {'Seed':<14} {_B}{cfg.bo.seed}{_R}")
    print(f"  {'Evaluations':<14} {_B}{n_evals}  ({cfg.bo.n_init} init + {cfg.bo.n_iterations} BO){_R}")
    print(f"  {'Candidates':<14} {_B}{cfg.bo.n_candidates}{_R}")
    print(f"  {'Bar-dist EI':<14} {_B}{cfg.bo.use_bar_ei}{_R}")
    print(f"{_B}{_C}{'─' * 52}{_R}")

    name_input = input(
        f"  {_B}Run name{_R}  {_DIM}[{default_name}]{_R}: "
    ).strip()
    run_name = name_input if name_input else default_name

    default_tags = f"{cfg.surrogate.name}, {cfg.benchmark.name}"
    tags_input = input(
        f"  {_B}Tags{_R}      {_DIM}[{default_tags}]{_R}: "
    ).strip()
    tags_str = tags_input if tags_input else default_tags
    tags = [t.strip() for t in tags_str.split(",") if t.strip()]

    notes = input(f"  {_B}Notes{_R}     {_DIM}(optional, stored in wandb){_R}: ").strip()

    print(f"{_B}{_C}{'─' * 52}{_R}")
    print(f"  {_G}Starting:{_R} {_B}{run_name}{_R}")
    print(f"{_B}{_C}{'─' * 52}{_R}\n")

    return run_name, tags, notes or None


def _is_multirun() -> bool:
    """Return True when Hydra is running a --multirun sweep."""
    try:
        from hydra.types import RunMode
        return HydraConfig.get().mode == RunMode.MULTIRUN
    except Exception:
        return False


def _is_interactive_session() -> bool:
    """Return True when stdin/stdout are attached to a terminal."""
    return sys.stdin.isatty() and sys.stdout.isatty()


@hydra.main(config_path="../configs", config_name="default", version_base="1.3")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(level=getattr(logging, cfg.logging.log_level, logging.INFO))

    optimizer_type = cfg.optimizer.type
    log.info(f"Optimizer: {optimizer_type}")
    if optimizer_type == "bo_loop":
        log.info(f"Surrogate: {cfg.surrogate.name}")
    log.info(f"Benchmark: {cfg.benchmark.name}")

    # --- Build benchmark ---
    optimal_value: float | None = None
    try:
        from mvbo.benchmarks import BraninWithCategoricals, MixedAckley, get_benchmark

        benchmark = get_benchmark(cfg.benchmark.name)
    except ValueError as exc:
        raise ValueError(f"Unknown benchmark: {cfg.benchmark.name}") from exc

    search_space = benchmark.search_space
    objective_fn = benchmark
    if isinstance(benchmark, BraninWithCategoricals):
        optimal_value = benchmark.optimal_value(category=0)
    elif isinstance(benchmark, MixedAckley):
        optimal_value = 0.0

    # --- Run name & tags ---
    if optimizer_type == "bo_loop":
        # The pool passes `+surrogate.label=<arm>`; without it, every TabPFN-family
        # arm (tabpfn / pr_score / pr_score_ent / pr_score_tr) shares surrogate.name
        # ="tabpfn" and their wandb runs collide under one name (mvbo-pr-costmatched
        # is unreadable for exactly this reason).
        run_label = cfg.surrogate.get("label", cfg.surrogate.name)
        baseline_surrogate_label: str | None = None
    else:
        # Each baseline reports its own surrogate (e.g. SMAC=rf, HEBO=hebo_gp,
        # Optuna=tpe, MCBO Casmopolitan=casmo_gp). Override the run label and
        # the wandb config so we never see `surrogate.name=gp` for non-GP runs.
        from mvbo.optimizers import get_surrogate_label
        baseline_surrogate_label = get_surrogate_label(optimizer_type)
        run_label = baseline_surrogate_label
    default_name = f"{run_label}-{cfg.benchmark.name}-seed{cfg.bo.seed}"
    notes = None

    if cfg.logging.use_wandb and not _is_multirun() and _is_interactive_session() and optimizer_type == "bo_loop":
        # Interactive prompt for single local runs with a TTY
        run_name, tags, notes = _prompt_run_name(default_name, cfg)
    else:
        # Multirun / cluster / non-interactive / baseline: use the auto-generated name
        run_name = default_name
        tags = [run_label, cfg.benchmark.name]
        if baseline_surrogate_label is not None:
            tags.append(optimizer_type)

    # --- Initialise wandb ---
    from mvbo.utils.logging import setup_wandb
    flat_cfg = OmegaConf.to_container(cfg, resolve=True)
    if baseline_surrogate_label is not None:
        # Surface the actual surrogate used by the baseline so wandb's
        # `surrogate.name` filter groups runs correctly.
        flat_cfg.setdefault("surrogate", {})["name"] = baseline_surrogate_label
    if notes:
        flat_cfg["notes"] = notes

    wandb_run = setup_wandb(
        project=cfg.logging.wandb_project,
        name=run_name,
        config=flat_cfg,
        entity=cfg.logging.get("wandb_entity") or None,
        tags=tags,
        mode=cfg.logging.get("wandb_mode", "online"),
        disabled=not cfg.logging.use_wandb,
        notes=notes,
    )

    # --- Run optimizer (unified Method-registry dispatch) ---
    # The METHOD_REGISTRY (mvbo.optimizers) maps optimizer_type -> Method class
    # for every method in the repo: "bo_loop" -> BoLoopMethod (wraps the in-repo
    # BayesianOptimizationLoop with a configurable surrogate stack), and every
    # baseline (hebo, smac, optuna_tpe, turbo, casmopolitan, …) via BaseBaseline.
    # See docs/migration_method_registry.md for the design.
    from mvbo.optimizers import get_method, METHOD_REGISTRY

    if optimizer_type not in METHOD_REGISTRY:
        raise ValueError(
            f"Unknown method {optimizer_type!r}. "
            f"Choose from: {sorted(METHOD_REGISTRY)}"
        )

    if optimizer_type == "bo_loop":
        # Translate the existing cfg.surrogate.* + cfg.bo.* fields into
        # BoLoopMethod kwargs. botorch_mixed/Sobol compatibility check
        # preserved verbatim from the legacy dispatcher so any surrogate that
        # can't take a botorch_mixed sampler still gets the same Sobol fallback.
        candidate_sampler = cfg.bo.candidate_sampler
        gp_uses_manifold_learning = bool(getattr(cfg.surrogate.gp, "use_manifold_learning", False))
        tabpfn_uses_botorch_pfn = (
            cfg.surrogate.name == "tabpfn"
            and getattr(cfg.surrogate.tabpfn, "backend", "tabpfn") == "botorch_pfn"
        )
        if candidate_sampler == "botorch_mixed" and not (
            (cfg.surrogate.name in ("gp", "gp_round") and not gp_uses_manifold_learning)
            or cfg.surrogate.name == "mixed_gp"
            or cfg.surrogate.name == "hebo_gp_ei"
            or tabpfn_uses_botorch_pfn
        ):
            log.warning(
                "bo.candidate_sampler='botorch_mixed' is only supported for GP, MixedGP, or the TabPFN BoTorch PFN backend. "
                "Using 'sobol' for surrogate '%s'.",
                cfg.surrogate.name,
            )
            candidate_sampler = "sobol"

        # Per-surrogate kwargs: mirror exactly what the legacy code passed.
        if cfg.surrogate.name == "gp":
            gp_cfg = cfg.surrogate.gp
            surrogate_kwargs = dict(
                model_type=gp_cfg.model_type,
                use_manifold_learning=gp_cfg.use_manifold_learning,
                manifold_embedding_dim=gp_cfg.manifold_embedding_dim,
                embedding_type=gp_cfg.embedding_type,
                max_embedding_dim=gp_cfg.max_embedding_dim,
            )
        elif cfg.surrogate.name == "gp_round":
            # Garrido-Merchan & Hernandez-Lobato (2020) transformed-kernel
            # correction for integer dims — see
            # mvbo.surrogates.gp_round_surrogate.GPRoundSurrogate. Shares
            # cfg.surrogate.gp exactly like the paired `gp` arm above; the
            # only difference is the surrogate class BoLoopMethod resolves
            # `surrogate_name="gp_round"` to.
            gp_cfg = cfg.surrogate.gp
            surrogate_kwargs = dict(
                model_type=gp_cfg.model_type,
                use_manifold_learning=gp_cfg.use_manifold_learning,
                manifold_embedding_dim=gp_cfg.manifold_embedding_dim,
                embedding_type=gp_cfg.embedding_type,
                max_embedding_dim=gp_cfg.max_embedding_dim,
            )
        elif cfg.surrogate.name == "hebo_gp_ei":
            # HEBO-GP (EI): SingleTaskGP + Kumaraswamy input warp, analytic EI,
            # bo_loop mixed optimizer. The acquisition-matched EI sibling of the
            # MACE `hebo` baseline; single-factor warp ablation vs `gp`.
            surrogate_kwargs = dict(model_type="single_task", input_warp=True)
        elif cfg.surrogate.name == "gp_warp_mace":
            # Identical surrogate to hebo_gp_ei (SingleTaskGP + Kumaraswamy input
            # warp); the acquisition is what differs. Isolates MACE inside the
            # confounded `hebo_gp - hebo_gp_ei` contrast.
            surrogate_kwargs = dict(model_type="single_task", input_warp=True)
        elif cfg.surrogate.name == "tabpfn":
            surrogate_kwargs = dict(
                device=cfg.surrogate.tabpfn.device,
                n_estimators=cfg.surrogate.tabpfn.n_estimators,
                backend=cfg.surrogate.tabpfn.backend,
                use_categorical_features=OmegaConf.select(
                    cfg, "surrogate.tabpfn.use_categorical_features", default=True
                ),
                model_path=OmegaConf.select(
                    cfg, "surrogate.tabpfn.model_path", default=None
                ),
            )
        elif cfg.surrogate.name == "mixed_gp":
            surrogate_kwargs = {}
        else:
            raise ValueError(f"Unknown surrogate: {cfg.surrogate.name}")

        # The MACE arm's identity IS its acquisition, so bind it here rather than
        # trusting the launcher to pass `bo.acquisition=mace`. A `gp_warp_mace`
        # run that silently executed EI would be indistinguishable from
        # `hebo_gp_ei` in wandb — the same label-decoupling failure that has
        # already cost this project three separate bugs this fortnight.
        acquisition = cfg.bo.acquisition
        if cfg.surrogate.name == "gp_warp_mace" and acquisition != "mace":
            log.warning(
                "surrogate.name='gp_warp_mace' forces bo.acquisition='mace' "
                "(config asked for %r).",
                acquisition,
            )
            acquisition = "mace"

        method_kwargs = dict(
            surrogate_name=cfg.surrogate.name,
            surrogate_kwargs=surrogate_kwargs,
            acquisition=acquisition,
            use_bar_ei=cfg.bo.use_bar_ei,
            acq_beta=cfg.bo.acq_beta,
            candidate_sampler=candidate_sampler,
            n_candidates=cfg.bo.n_candidates,
            nsga2_pop=OmegaConf.select(cfg, "bo.nsga2_pop", default=100),
            nsga2_gens=OmegaConf.select(cfg, "bo.nsga2_gens", default=100),
            input_transform=cfg.bo.input_transform,
            output_transform=cfg.bo.output_transform,
            batch_size=cfg.bo.batch_size,
            recalibrator_name=OmegaConf.select(cfg, "bo.recalibrator_name", default=None),
            recalibrator_min_history=OmegaConf.select(cfg, "bo.recalibrator_min_history", default=5),
            pr_score_entropy_coef=OmegaConf.select(cfg, "bo.pr_score_entropy_coef", default=0.0),
            pr_score_temp_floor=OmegaConf.select(cfg, "bo.pr_score_temp_floor", default=None),
            pr_score_tr_hamming_radius=OmegaConf.select(
                cfg, "bo.pr_score_tr_hamming_radius", default=None
            ),
            pr_score_tr_cont_length=OmegaConf.select(cfg, "bo.pr_score_tr_cont_length", default=None),
            pr_score_n_steps=OmegaConf.select(cfg, "bo.pr_score_n_steps", default=64),
            pr_score_n_samples=OmegaConf.select(cfg, "bo.pr_score_n_samples", default=32),
            pr_score_n_cont_candidates=OmegaConf.select(cfg, "bo.pr_score_n_cont_candidates", default=8),
        )
    else:
        method_kwargs = {}

    method = get_method(
        optimizer_type,
        search_space=search_space,
        objective_fn=objective_fn,
        n_init=cfg.bo.n_init,
        n_iterations=cfg.bo.n_iterations,
        seed=cfg.bo.seed,
        wandb_run=wandb_run,
        optimal_value=optimal_value,
        **method_kwargs,
    )
    result = method.run()

    log.info(f"Optimization complete. Best value: {result.best_y:.4f}")
    log.info(f"Best x: {result.best_x}")
    log.info(f"Total evaluations: {result.X_all.shape[0]}")
    if optimal_value is not None:
        log.info(f"Simple regret: {max(result.best_y - optimal_value, 0):.4f}")

    # Stage-0 encoding-panel support: persist the raw (X, y) trajectory + the
    # discrete-dim metadata needed to refit ordinal/categorical lenses offline.
    # Opt-in via bo.dump_history=true; written to the per-run Hydra output dir,
    # the only place X_all/y_all survive (wandb logs only proposed-x scalars).
    if OmegaConf.select(cfg, "bo.dump_history", default=False) and hasattr(result, "X_all"):
        import torch

        dump_path = Path(HydraConfig.get().runtime.output_dir) / "history.pt"
        torch.save(
            {
                "X_all": result.X_all.detach().cpu(),
                "y_all": result.y_all.detach().cpu(),
                "best_values": list(result.best_values),
                "benchmark": cfg.benchmark.name,
                "optimizer": optimizer_type,
                "surrogate": OmegaConf.select(cfg, "surrogate.name", default=None),
                "seed": int(cfg.bo.seed),
                "n_init": int(cfg.bo.n_init),
                "continuous_dims": list(search_space.continuous_dims),
                "integer_dims": list(search_space.integer_dims),
                "int_cardinalities": list(search_space.int_cardinalities),
                "categorical_dims": list(search_space.categorical_dims),
                "cat_cardinalities": list(search_space.cat_cardinalities),
            },
            dump_path,
        )
        log.info(f"Dumped (X, y) history + discrete-dim metadata -> {dump_path}")


if __name__ == "__main__":
    main()
