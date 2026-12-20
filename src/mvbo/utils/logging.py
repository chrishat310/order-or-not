"""wandb logging utilities for the BO loop."""

from __future__ import annotations

import logging
import math
import time

import torch

logger = logging.getLogger(__name__)


def setup_wandb(
    project: str,
    name: str,
    config: dict,
    entity: str | None = None,
    tags: list[str] | None = None,
    mode: str = "online",
    disabled: bool = False,
    notes: str | None = None,
) -> object | None:
    """Initialise a wandb run.

    Args:
        project: wandb project name.
        name: Human-readable run name (e.g. "gp-branin-seed0").
        config: Flat dict of hyperparameters logged to the run.
        entity: wandb entity (username or team). None = your default.
        tags: Optional list of string tags for filtering runs.
        mode: "online" | "offline" | "disabled". Use "offline" on cluster
              compute nodes without internet; sync later with `wandb sync`.
        disabled: Hard-disable wandb without changing mode.

    Returns:
        wandb Run object, or None if disabled / not installed.
    """
    if disabled:
        return None

    try:
        import wandb
    except ImportError:
        logger.warning("wandb not installed. Run `pip install wandb`.")
        return None

    run = wandb.init(
        project=project,
        name=name,
        config=config,
        entity=entity or None,
        tags=tags or [],
        notes=notes,
        mode=mode,
        reinit="finish_previous",
    )
    wandb.define_metric("elapsed_s")
    wandb.define_metric("y_best", step_metric="elapsed_s", summary="min")
    wandb.define_metric("y_next", step_metric="elapsed_s")
    wandb.define_metric("simple_regret", step_metric="elapsed_s", summary="min")
    wandb.define_metric("log_simple_regret", step_metric="elapsed_s", summary="min")
    logger.info(f"wandb run initialised: {run.url if mode == 'online' else '(offline)'}")
    return run


def log_init(run: object | None, y_init: list[float], elapsed_s: float = 0.0) -> None:
    """Log the random initialisation phase as step 0.

    Args:
        run: wandb run object.
        y_init: List of objective values from the initial random evaluations.
        elapsed_s: Cumulative wall-clock seconds from run start (includes init time).
    """
    if run is None:
        return
    try:
        import wandb
        wandb.log(
            {
                "phase": "init",
                "y_best": min(y_init),
                "y_mean_init": sum(y_init) / len(y_init),
                "n_evals": len(y_init),
                "elapsed_s": elapsed_s,
            },
            step=0,
        )
    except Exception as e:
        logger.warning(f"wandb log_init failed: {e}")


def log_iteration(
    run: object | None,
    iteration: int,
    y_next: float,
    y_best: float,
    n_evals: int,
    elapsed_s: float | None = None,
    optimal_value: float | None = None,
    extra: dict | None = None,
) -> None:
    """Log a single BO iteration.

    Args:
        run: wandb run object (or None to skip).
        iteration: BO iteration index (1-based).
        y_next: Objective value of the newly evaluated point.
        y_best: Best observed value so far (running minimum).
        n_evals: Total number of objective evaluations so far.
        elapsed_s: Wall-clock seconds taken for this iteration.
        optimal_value: Known global optimum (to compute simple regret). None if unknown.
        extra: Additional key-value pairs to log.
    """
    if run is None:
        return
    try:
        import wandb
        payload: dict = {
            "iteration": iteration,
            "y_next": y_next,
            "y_best": y_best,
            "n_evals": n_evals,
        }
        if elapsed_s is not None:
            payload["elapsed_s"] = elapsed_s
        if optimal_value is not None:
            regret = max(y_best - optimal_value, 0.0)
            payload["simple_regret"] = regret
            payload["log_simple_regret"] = math.log10(max(regret, 1e-10))
        if extra:
            payload.update(extra)
        wandb.log(payload, step=iteration)
    except Exception as e:
        logger.warning(f"wandb log_iteration failed: {e}")


# Restored verbatim from an earlier `mvbo/acquisitions/bar_acquisitions.py`
# module that is not on the release tree; only this helper was reached from here.
def _unpack_bar_dist(
    dist: object,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract probability mass, borders, and bin centres from a bar distribution.

    Handles both the TabPFN native dict format and BoundedRiemannPosterior-like
    objects (botorch_community backend).

    Args:
        dist: Bar distribution object.

    Returns:
        probs: (m, n_bins) probability mass per bin, float64.
        borders: (n_bins+1,) bin edge values, float64.
        bin_centres: (n_bins,) midpoint of each bin, float64.
    """
    if isinstance(dist, dict):
        try:
            borders = dist["criterion"].borders  # (n_bins+1,)
            logits = dist["logits"]               # (m, n_bins) log-probs
            probs = torch.softmax(logits, dim=-1).to(torch.float64)
        except (KeyError, TypeError) as e:
            raise AttributeError(
                f"Unexpected bar distribution dict format. "
                f"Expected keys 'criterion' and 'logits'. Error: {e}"
            ) from e
    elif hasattr(dist, "borders") and hasattr(dist, "probabilities"):
        borders = dist.borders
        probs = torch.as_tensor(dist.probabilities, dtype=torch.float64)
    else:
        raise AttributeError(
            "Unexpected bar distribution format. Expected a TabPFN dict with "
            "'criterion' and 'logits' keys, or a BoundedRiemannPosterior-like object."
        )

    if probs.ndim == 3 and probs.shape[0] == 1:
        probs = probs.squeeze(0)
    borders = torch.as_tensor(borders, dtype=torch.float64)
    bin_centres = (borders[:-1] + borders[1:]) / 2.0
    return probs, borders, bin_centres


def build_step_diagnostics(
    train_X: "torch.Tensor",
    cat_dims: list[int],
    acq_value_at_x_next: float,
    y_best_before: float,
    y_next: float,
    bar_dist: object | None = None,
    cat_cardinalities: list[int] | None = None,
    x_next: "torch.Tensor | None" = None,
    surrogate: object | None = None,
) -> dict:
    """Build a flat dict of per-step diagnostic metrics for wandb logging.

    Args:
        train_X: (n, d) all observations including the latest one.
        cat_dims: Categorical dimension indices in the search space.
        acq_value_at_x_next: Acquisition value evaluated at the proposed point.
        y_best_before: Best observed value *before* adding the new point.
        y_next: Objective value of the newly evaluated point.
        bar_dist: Optional bar distribution at x_next (TabPFN only). When
            provided, logs entropy and a histogram of probabilities.
        cat_cardinalities: Number of categories per categorical dim. When
            provided, enables entropy and fraction-explored metrics.
        x_next: (1, d) or (d,) proposed point. When provided, logs which
            level was proposed for each categorical dim.

    Returns:
        Flat dict suitable for passing to log_iteration(extra=...).
    """
    import torch

    metrics: dict = {
        "diagnostics/acq_value_at_proposed": acq_value_at_x_next,
        "diagnostics/y_next": y_next,
        "diagnostics/y_improvement": max(0.0, y_best_before - y_next),
    }

    # Per-dim proposed-x scalars — enables offline trajectory replay for
    # post-hoc recalibration work without needing full BoResult artifacts.
    if x_next is not None:
        x_flat = x_next.reshape(-1, train_X.shape[-1])[0] if x_next.ndim >= 1 else x_next
        for j, val in enumerate(x_flat.tolist()):
            metrics[f"x_proposed/dim{j}"] = float(val)

    # Per-category observation counts + exploration metrics
    for j, dim_idx in enumerate(cat_dims):
        cat_values = train_X[:, dim_idx]
        unique, counts = torch.unique(cat_values, return_counts=True)
        for val, count in zip(unique.tolist(), counts.tolist()):
            metrics[f"cat_coverage/dim{j}_level{int(val)}"] = count

        # Entropy and coverage fraction (requires cardinalities)
        if cat_cardinalities is not None and j < len(cat_cardinalities):
            n_cats = cat_cardinalities[j]
            probs = counts.float() / counts.sum().float()
            entropy = -(probs * (probs + 1e-12).log()).sum().item()
            metrics[f"cat_exploration/dim{j}_entropy"] = entropy
            metrics[f"cat_exploration/dim{j}_entropy_norm"] = entropy / math.log(max(n_cats, 2))
            metrics[f"cat_exploration/dim{j}_frac_explored"] = len(unique) / n_cats

        # Which level was just proposed
        if x_next is not None:
            x_flat = x_next.reshape(-1, train_X.shape[-1]) if x_next.ndim == 2 else x_next.unsqueeze(0)
            metrics[f"cat_exploration/dim{j}_proposed"] = int(x_flat[0, dim_idx].item())

    # Bar distribution diagnostics at x_next
    if bar_dist is not None:
        try:
            probs, borders, bin_centres = _unpack_bar_dist(bar_dist)
            if probs.ndim == 2 and probs.shape[0] == 1:
                probs = probs.squeeze(0)
            elif probs.ndim == 2:
                # If multiple rows, take the first (should be one point)
                probs = probs[0]
            entropy = -(probs * (probs + 1e-12).log()).sum().item()
            metrics["bar_dist/entropy"] = entropy
            try:
                import wandb

                metrics["bar_dist/probs_hist"] = wandb.Histogram(
                    probs.detach().cpu().float().numpy()
                )
            except Exception:
                pass
        except Exception as e:
            logger.debug("bar_dist diagnostics failed: %s", e)

    return metrics


def log_final(run: object | None, result: object, optimal_value: float | None = None) -> None:
    """Log final summary metrics and finish the run.

    Args:
        run: wandb run object.
        result: BOResult instance with X_all, y_all, best_values, best_x.
        optimal_value: Known global optimum for final regret computation.
    """
    if run is None:
        return
    try:
        import wandb
        summary: dict = {
            "final/best_y": result.best_y,
            "final/n_evals": result.X_all.shape[0],
        }
        if optimal_value is not None:
            regret = max(result.best_y - optimal_value, 0.0)
            summary["final/simple_regret"] = regret
            summary["final/log_simple_regret"] = math.log10(max(regret, 1e-10))
        if result.best_x is not None:
            summary["final/best_x"] = result.best_x.tolist()

        wandb.summary.update(summary)

        table = wandb.Table(
            columns=["iteration", "y_best"],
            data=[[i, v] for i, v in enumerate(result.best_values)],
        )
        wandb.log({"convergence_curve": wandb.plot.line(
            table, x="iteration", y="y_best", title="Best value vs. iteration"
        )})
        run.finish()
        logger.info("wandb run finished.")
    except Exception as e:
        logger.warning(f"wandb log_final failed: {e}")
