"""Score-function Probabilistic Reparameterization acquisition optimizer.

Optimizes over a PRODUCT of independent Categorical distributions — one per
discrete dimension — using REINFORCE with an EMA baseline.  Only valid
on-vertex (integer/categorical) configs are ever evaluated, avoiding the
off-vertex predictive-variance pathology that arises when a frozen TabPFN
surrogate receives relaxed simplex points.

Algorithm (v1 — REINFORCE / score-function estimator):
    For each gradient step:
      1. Sample S discrete configs Z_s ~ q_θ  (product-Categorical).
      2. For each Z_s, draw M Sobol inner candidates over continuous dims.
      3. Assemble S*M raw points; evaluate acquisition_fn in a single batch.
      4. Reward = max over M continuous candidates per discrete config.
      5. Update global best tracker.
      6. REINFORCE loss = -mean((reward - baseline).detach() * log q_θ(Z)).
      7. Adam step on logits θ; baseline updated via EMA.
    Return top-`batch_size` raw points by acquisition value.

Future lower-variance estimators (TODOs):
    - CARMS: Dimitriev & Zhou (2021) "CARMS: Categorical-Antithetic-REINFORCE
      Multi-Sample Gradient Estimator", NeurIPS 2021.
      https://arxiv.org/abs/2110.05475
    - RODEO: Shi et al. (2022) "Gradient Estimation with Discrete Stein
      Operators", NeurIPS 2022.  https://arxiv.org/abs/2202.09497
    Both require multi-sample control-variate bookkeeping that adds code
    complexity without changing the on-vertex constraint — implement once the
    v1 REINFORCE baseline is benchmarked.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.quasirandom import SobolEngine

from mvbo.utils.search_space import MixedVariableSearchSpace


class DiscreteReparam:
    """Per-dimension logit table for a product of Categorical distributions.

    Each discrete dimension d has K_d learnable logits θ_d ∈ R^{K_d}.
    The distribution is q_θ = ∏_d Categorical(softmax(θ_d / temperature)).

    Args:
        search_space: Mixed-variable search space.
        temperature: Softmax temperature (>0); lower → sharper distribution.
        device: Torch device for logit tensors.
        dtype: Dtype for logit tensors (float64 matches the rest of the codebase).
        temp_floor: Optional floor on the EFFECTIVE softmax temperature — when
            set, every softmax/log-softmax in this class uses
            ``max(temperature, temp_floor)`` instead of ``temperature`` alone,
            which keeps q_θ from sharpening below a minimum smoothness (an
            exploration knob against REINFORCE mode collapse). ``None``
            (default) leaves the effective temperature equal to
            ``temperature`` — i.e. identical to the pre-existing behaviour.
    """

    def __init__(
        self,
        search_space: MixedVariableSearchSpace,
        temperature: float = 1.0,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float64,
        temp_floor: float | None = None,
    ) -> None:
        self.search_space = search_space
        self.temperature = temperature
        self.device = device
        self.dtype = dtype
        self.temp_floor = temp_floor

        # Build (cardinality, dim_index) pairs for every discrete dimension in
        # the order they appear in the raw tensor so assembly is index-aligned.
        self._discrete_info: list[tuple[int, int]] = []  # (cardinality, col_index)
        for i, var in enumerate(search_space.variables):
            if var.var_type == "integer":
                lo, hi = int(var.bounds[0]), int(var.bounds[1])
                cardinality = hi - lo + 1
                self._discrete_info.append((cardinality, i))
            elif var.var_type == "categorical":
                cardinality = len(var.categories)
                self._discrete_info.append((cardinality, i))

        # Initialise logits to zero (uniform distribution).
        self.logits: list[Tensor] = [
            torch.zeros(k, dtype=dtype, device=device, requires_grad=True)
            for k, _ in self._discrete_info
        ]

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def n_discrete(self) -> int:
        """Number of discrete dimensions managed by this object."""
        return len(self._discrete_info)

    def parameters(self) -> list[Tensor]:
        """Return logit tensors (for passing to an optimizer)."""
        return self.logits

    def _eff_temp(self) -> float:
        """Effective softmax temperature: ``max(temperature, temp_floor)``.

        When ``temp_floor`` is ``None`` (default) this is exactly
        ``self.temperature`` — identical to the pre-existing behaviour.
        Sampling and log-prob MUST both call this (never ``self.temperature``
        directly) so the REINFORCE gradient stays valid.
        """
        if self.temp_floor is not None:
            return max(self.temperature, self.temp_floor)
        return self.temperature

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def _probs(self) -> list[Tensor]:
        """Return softmax probabilities for each discrete dim."""
        return [torch.softmax(logit / self._eff_temp(), dim=0) for logit in self.logits]

    def sample(self, n_samples: int, generator: torch.Generator | None = None) -> Tensor:
        """Draw *n_samples* discrete configs from q_θ.

        Returns:
            Tensor of shape (n_samples, n_discrete) with INTEGER raw values.
            For integer dims: raw value = lo + sampled_index.
            For categorical dims: raw value = sampled_index (0 .. K-1).
        """
        cols: list[Tensor] = []
        for dim_idx, (k, col_i) in enumerate(self._discrete_info):
            probs = torch.softmax(self.logits[dim_idx] / self._eff_temp(), dim=0)
            # torch.multinomial requires float32 for the probability vector.
            indices = torch.multinomial(
                probs.float(),
                num_samples=n_samples,
                replacement=True,
                generator=generator,
            ).to(self.dtype)  # cast back to working dtype
            var = self.search_space.variables[col_i]
            if var.var_type == "integer":
                lo = int(var.bounds[0])
                cols.append(indices + lo)
            else:
                cols.append(indices)
        return torch.stack(cols, dim=1)  # (n_samples, n_discrete)

    def log_prob(self, Z: Tensor, free_mask: Tensor | None = None) -> Tensor:
        """Compute log q_θ(Z) for each row in Z.

        Args:
            Z: Tensor of shape (n_samples, n_discrete) with raw values as
               returned by :meth:`sample`.
            free_mask: Optional bool Tensor of shape (n_samples, n_discrete).
                When provided, a dimension only contributes its log-prob to a
                given row where the mask is True (used for the Hamming-ball
                trust-region variant, where non-free dims are clamped to the
                incumbent and must not enter the REINFORCE log-prob). When
                ``None`` (default), behaves exactly as before — every dim
                contributes for every row.

        Returns:
            Tensor of shape (n_samples,) — sum of log-probs over dims
            (over only the free dims per-row when ``free_mask`` is given).
        """
        log_p = torch.zeros(Z.shape[0], dtype=self.dtype, device=self.device)
        for dim_idx, (k, col_i) in enumerate(self._discrete_info):
            var = self.search_space.variables[col_i]
            if var.var_type == "integer":
                lo = int(var.bounds[0])
                indices = (Z[:, dim_idx] - lo).long()
            else:
                indices = Z[:, dim_idx].long()
            log_probs = torch.log_softmax(self.logits[dim_idx] / self._eff_temp(), dim=0)
            if free_mask is None:
                log_p = log_p + log_probs[indices]
            else:
                log_p = log_p + free_mask[:, dim_idx].to(self.dtype) * log_probs[indices]
        return log_p

    def argmax(self) -> Tensor:
        """Return the greedy (argmax) raw discrete config.

        Returns:
            Tensor of shape (n_discrete,) with raw values.
        """
        vals: list[Tensor] = []
        for dim_idx, (k, col_i) in enumerate(self._discrete_info):
            idx = self.logits[dim_idx].argmax()
            var = self.search_space.variables[col_i]
            if var.var_type == "integer":
                lo = int(var.bounds[0])
                vals.append((idx + lo).to(self.dtype))
            else:
                vals.append(idx.to(self.dtype))
        return torch.stack(vals)

    # ------------------------------------------------------------------
    # Distribution characterisation helpers
    # ------------------------------------------------------------------

    def entropy(self) -> Tensor:
        """Per-discrete-dim Shannon entropy H(q_θ) of the softmax distribution.

        Uses the natural logarithm convention: H = -sum_k p_k log(p_k).
        For a uniform distribution over K categories, H = log(K).

        Returns:
            Tensor of shape (n_discrete,) — one entropy per discrete dimension.
        """
        entropies: list[Tensor] = []
        for logit in self.logits:
            log_p = torch.log_softmax(logit / self._eff_temp(), dim=0)  # (K,)
            p = log_p.exp()
            h = -(p * log_p).sum()
            entropies.append(h)
        return torch.stack(entropies)  # (n_discrete,)

    def joint_entropy(self) -> float:
        """Sum of per-dim entropies (product distribution → entropies are additive).

        Returns:
            Scalar float — total joint entropy in nats.
        """
        return float(self.entropy().sum().item())

    def n_modes(self, threshold: float = 0.15) -> Tensor:
        """Per-dim count of categories whose softmax probability exceeds *threshold*.

        A category is counted as a "mode" when its marginal probability is large
        enough to represent a meaningful concentration of mass.  With a uniform
        distribution over K categories, every category has probability 1/K, so
        n_modes equals K when threshold < 1/K and 0 when threshold > 1/K.

        Args:
            threshold: Probability threshold above which a category is a mode.
                Default 0.15 (i.e. a category must attract ≥15 % of the mass).

        Returns:
            Tensor of shape (n_discrete,) with dtype long — count per dimension.
        """
        counts: list[Tensor] = []
        for logit in self.logits:
            p = torch.softmax(logit / self._eff_temp(), dim=0)  # (K,)
            counts.append((p > threshold).sum())
        return torch.stack(counts).long()  # (n_discrete,)


# ---------------------------------------------------------------------------
# Main optimizer entry point
# ---------------------------------------------------------------------------


def pr_score_optimize(
    acquisition_fn,
    surrogate,
    search_space: MixedVariableSearchSpace,
    batch_size: int,
    *,
    n_steps: int = 64,
    n_samples: int = 32,
    n_cont_candidates: int = 8,
    lr: float = 0.1,
    temperature: float = 1.0,
    ema_decay: float = 0.7,
    seed: int | None = None,
    return_distribution: bool = False,
    entropy_coef: float = 0.0,
    temp_floor: float | None = None,
    incumbent: Tensor | None = None,
    tr_hamming_radius: int | None = None,
    tr_cont_length: float | None = None,
) -> Tensor | tuple[Tensor, DiscreteReparam]:
    """Score-function PR optimizer — gradient ascent on a discrete distribution.

    Args:
        acquisition_fn: Callable(X: Tensor(m, d), surrogate) -> Tensor(m,).
            Must return acquisition VALUES to MAXIMISE.  Surrogate may be None
            for analytic mock functions (used in unit tests).
        surrogate: Fitted surrogate model passed through to acquisition_fn.
        search_space: The mixed-variable search space.
        batch_size: Number of top candidates to return.
        n_steps: Number of REINFORCE gradient steps.
        n_samples: Number of discrete configs S sampled per step.
        n_cont_candidates: Number of Sobol continuous candidates M per config.
        lr: Adam learning rate for the logit parameters.
        temperature: Softmax temperature for the Categorical distributions.
        ema_decay: EMA decay for the REINFORCE baseline (0 < decay < 1).
        seed: Optional integer seed for reproducibility.
        return_distribution: If True, return ``(best_candidates, reparam)`` where
            *reparam* is the terminal :class:`DiscreteReparam` after the ascent.
            If False (default), return only *best_candidates* — behaviour is
            byte-identical to the original signature.
        entropy_coef: Entropy-regularization coefficient (>= 0). When > 0, the
            REINFORCE loss subtracts ``entropy_coef * reparam.entropy().sum()``
            (the differentiable joint entropy, in nats) so gradient ascent
            also maximises q_θ's entropy — an exploration fix against mode
            collapse. ``0.0`` (default) disables this term entirely, leaving
            the loss byte-identical to the original REINFORCE loss.
        temp_floor: Optional floor on q_θ's effective softmax temperature
            (see :class:`DiscreteReparam`). ``None`` (default) leaves the
            effective temperature equal to ``temperature`` — identical to the
            original behaviour.
        incumbent: Optional RAW-space best-so-far config, shape (d,). Only
            consumed when ``tr_hamming_radius`` is also set (Hamming-ball
            trust-region variant); ignored otherwise.
        tr_hamming_radius: Optional Hamming-ball radius (over the discrete
            dims) around ``incumbent``. The trust-region variant is ACTIVE
            only when both this and ``incumbent`` are not ``None``; when
            inactive (either is ``None``, the default), sampling is exactly
            the full product-Categorical / full-range Sobol as before.
        tr_cont_length: Optional continuous trust-region box length, as a
            FRACTION of each continuous dim's full range, centred on
            ``incumbent``'s continuous coordinates. Only used when the
            Hamming-ball TR is active; ``None`` (default) samples continuous
            candidates over the full [lo, hi] range as before.

    Returns:
        When ``return_distribution=False`` (default):
            Tensor of shape (batch_size, d) — top candidates in raw space,
            passed through search_space.clamp.
        When ``return_distribution=True``:
            Tuple ``(best_candidates, reparam)`` where *best_candidates* is the
            same Tensor as above and *reparam* is the fitted
            :class:`DiscreteReparam` capturing the converged q_θ.
    """
    dtype = torch.float64
    dim = search_space.dim
    cont_dims = search_space.continuous_dims

    # ------------------------------------------------------------------
    # Edge case: no discrete dims — pure Sobol fallback
    # ------------------------------------------------------------------
    if not (search_space.integer_dims or search_space.categorical_dims):
        engine_seed = seed if seed is not None else 0
        engine = SobolEngine(dimension=dim, scramble=True, seed=engine_seed)
        total = n_steps * n_samples * n_cont_candidates
        X_unit = engine.draw(total).to(dtype)
        X = torch.zeros(total, dim, dtype=dtype)
        for i, var in enumerate(search_space.variables):
            lo, hi = var.bounds
            X[:, i] = X_unit[:, i] * (hi - lo) + lo
        X = search_space.clamp(X)
        with torch.no_grad():
            acq_vals = acquisition_fn(X, surrogate).reshape(-1).to(X.device)
        top_k = min(batch_size, X.shape[0])
        best = X[acq_vals.topk(top_k).indices]
        if return_distribution:
            # No discrete dims — return a trivially empty DiscreteReparam.
            empty_reparam = DiscreteReparam(
                search_space, temperature=temperature, dtype=dtype, temp_floor=temp_floor
            )
            return best, empty_reparam
        return best

    # ------------------------------------------------------------------
    # Set up generator for reproducibility
    # ------------------------------------------------------------------
    generator = torch.Generator()
    if seed is not None:
        generator.manual_seed(seed)

    # ------------------------------------------------------------------
    # Build per-dim Categorical distributions
    # ------------------------------------------------------------------
    reparam = DiscreteReparam(
        search_space, temperature=temperature, dtype=dtype, temp_floor=temp_floor
    )

    # Map discrete slot → original column index (for raw tensor assembly)
    discrete_col_indices = [col_i for (_, col_i) in reparam._discrete_info]

    # ------------------------------------------------------------------
    # Hamming-ball trust-region setup (Change B). Active only when BOTH
    # tr_hamming_radius and incumbent are provided; otherwise every branch
    # below is skipped and sampling is exactly the full-space path.
    # ------------------------------------------------------------------
    tr_active = tr_hamming_radius is not None and incumbent is not None
    incumbent_discrete: Tensor | None = None
    incumbent_cont: Tensor | None = None
    if tr_active:
        incumbent_discrete = incumbent[discrete_col_indices].to(dtype)
        if cont_dims:
            incumbent_cont = incumbent[cont_dims].to(dtype)

    # ------------------------------------------------------------------
    # Adam optimizer for logits
    # ------------------------------------------------------------------
    opt = torch.optim.Adam(reparam.parameters(), lr=lr)

    # ------------------------------------------------------------------
    # EMA baseline (scalar)
    # ------------------------------------------------------------------
    ema_baseline: float | None = None

    # ------------------------------------------------------------------
    # Global candidate tracker — store all (X, acq_val) seen so far
    # ------------------------------------------------------------------
    all_X: list[Tensor] = []
    all_acq: list[Tensor] = []

    # ------------------------------------------------------------------
    # Continuous Sobol engine for inner sampling (re-seeded each step to
    # keep variance low while remaining deterministic given a seed)
    # ------------------------------------------------------------------
    n_cont = len(cont_dims)

    for step in range(n_steps):
        # ---- (a) Sample S discrete configs --------------------------------
        Z = reparam.sample(n_samples, generator=generator)  # (S, n_discrete)

        # ---- (a') Hamming-ball trust region: clamp non-free dims to the
        # incumbent, keeping only `r` randomly-chosen free dims per row. -----
        free_mask: Tensor | None = None
        if tr_active:
            r = min(tr_hamming_radius, reparam.n_discrete)
            rand_vals = torch.rand(
                n_samples, reparam.n_discrete, generator=generator, dtype=dtype
            )
            free_mask = torch.zeros(n_samples, reparam.n_discrete, dtype=torch.bool)
            if r > 0:
                _, free_idx = rand_vals.topk(r, dim=1, largest=False)
                free_mask.scatter_(1, free_idx, True)
            non_free = ~free_mask
            if non_free.any():
                Z = Z.clone()
                Z[non_free] = incumbent_discrete.expand(n_samples, -1)[non_free]

        # ---- (b) Draw M Sobol continuous candidates per config ------------
        if n_cont > 0 and n_cont_candidates > 0:
            cont_seed = (seed + step * 1000) if seed is not None else step * 1000
            cont_engine = SobolEngine(dimension=n_cont, scramble=True, seed=cont_seed)
            cont_unit = cont_engine.draw(n_samples * n_cont_candidates).to(dtype)
            # (S * M, n_cont) in [0, 1]
            cont_raw = torch.zeros(n_samples * n_cont_candidates, n_cont, dtype=dtype)
            for j_cont, col_i in enumerate(cont_dims):
                var = search_space.variables[col_i]
                lo, hi = var.bounds
                if tr_active and tr_cont_length is not None:
                    rng = hi - lo
                    center = float(incumbent_cont[j_cont])
                    lo_tr = min(max(center - 0.5 * tr_cont_length * rng, lo), hi)
                    hi_tr = min(max(center + 0.5 * tr_cont_length * rng, lo), hi)
                    cont_raw[:, j_cont] = cont_unit[:, j_cont] * (hi_tr - lo_tr) + lo_tr
                else:
                    cont_raw[:, j_cont] = cont_unit[:, j_cont] * (hi - lo) + lo
            M = n_cont_candidates
        else:
            M = 1

        # ---- Assemble full raw tensor (S*M, d) ----------------------------
        total_pts = n_samples * M
        X_batch = torch.zeros(total_pts, dim, dtype=dtype)

        # Fill discrete dims: each discrete config Z[s] is broadcast over M rows
        for slot, col_i in enumerate(discrete_col_indices):
            # Z[:, slot] has shape (S,); repeat each value M times
            X_batch[:, col_i] = Z[:, slot].repeat_interleave(M)

        # Fill continuous dims
        if n_cont > 0 and n_cont_candidates > 0:
            for j_cont, col_i in enumerate(cont_dims):
                X_batch[:, col_i] = cont_raw[:, j_cont]

        # ---- (c) Evaluate acquisition (single batched call) ---------------
        with torch.no_grad():
            acq_flat = acquisition_fn(X_batch, surrogate).reshape(-1).to(X_batch.device)  # (S*M,)

        acq_matrix = acq_flat.reshape(n_samples, M)  # (S, M)

        # ---- (d) Reward = max over M continuous candidates ----------------
        reward, best_m_idx = acq_matrix.max(dim=1)  # (S,)

        # Store best raw point per discrete config
        for s in range(n_samples):
            best_row = s * M + best_m_idx[s].item()
            all_X.append(X_batch[best_row])
            all_acq.append(acq_flat[best_row])

        # ---- (e) EMA baseline update --------------------------------------
        reward_mean = reward.mean().item()
        if ema_baseline is None:
            ema_baseline = reward_mean
        else:
            ema_baseline = ema_decay * ema_baseline + (1.0 - ema_decay) * reward_mean

        # ---- (f) REINFORCE loss + Adam step --------------------------------
        log_probs = reparam.log_prob(Z, free_mask=free_mask)  # (S,) — differentiable via logits

        advantage = (reward.detach() - ema_baseline).to(dtype)
        pg_loss = -(advantage * log_probs).mean()
        if entropy_coef > 0.0:
            ent = reparam.entropy().sum()  # differentiable joint entropy (nats); maximize it
            loss = pg_loss - entropy_coef * ent
        else:
            loss = pg_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    # ------------------------------------------------------------------
    # Return top batch_size candidates
    # ------------------------------------------------------------------
    all_X_tensor = torch.stack(all_X, dim=0)    # (n_steps*S, d)
    all_acq_tensor = torch.stack(all_acq, dim=0)  # (n_steps*S,)

    top_k = min(batch_size, all_X_tensor.shape[0])
    top_indices = all_acq_tensor.topk(top_k).indices
    best = search_space.clamp(all_X_tensor[top_indices])
    if return_distribution:
        return best, reparam
    return best
