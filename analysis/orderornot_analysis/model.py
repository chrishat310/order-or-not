"""Hierarchical Binomial model, NUTS run with retry schedule and gates, contrasts, diagnostics.

Ported from the paper's frozen analysis. Model, priors, sampler settings, diagnostic
primitives (rank-normalized folded split R-hat, ESS, quantile MCSE; ArviZ 0.19 algorithms)
and the posterior predictive check follow the original logic. Every fit is sampled afresh;
no earlier posterior is reused.
"""
import json
import os
import sys
import time

# Environment of the original runs: CPU only, no GPU preallocation, single-threaded kernels.
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ.setdefault(_k, '1')

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import numpyro  # noqa: E402
import numpyro.diagnostics as ndiag  # noqa: E402
import numpyro.distributions as dist  # noqa: E402
import pandas as pd  # noqa: E402
from numpyro.infer import MCMC, NUTS  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.fft import next_fast_len  # noqa: E402

from . import config as C  # noqa: E402


# --- model --------------------------------------------------------------------------

def model(arm_idx, cell_idx, n, n_arm, n_cell, k=None, alpha_sd=5., sigma_scale=1.5):
    alpha = numpyro.sample('alpha', dist.Normal(0., alpha_sd).expand([n_arm]))
    sigma_cell = numpyro.sample('sigma_cell', dist.HalfNormal(sigma_scale))
    sigma_ac = numpyro.sample('sigma_ac', dist.HalfNormal(sigma_scale))
    with numpyro.plate('cells', n_cell):
        z_cell = numpyro.sample('z_cell', dist.Normal(0, 1))
    z_ac = numpyro.sample('z_ac', dist.Normal(0, 1).expand([n_arm, n_cell]).to_event(2))
    logit = alpha[arm_idx] + sigma_cell * z_cell[cell_idx] + sigma_ac * z_ac[arm_idx, cell_idx]
    numpyro.deterministic('sigma_cell_', sigma_cell)
    numpyro.sample('obs', dist.Binomial(total_count=n, logits=logit), obs=k)


# --- diagnostics (ArviZ 0.19 algorithms) -----------------------------------------------

def split(x):
    x = np.asarray(x, dtype=float)
    h = x.shape[1] // 2
    return np.concatenate([x[:, :h], x[:, -h:]], axis=0)


def z_rank(x):
    r = stats.rankdata(x, method='average')
    return stats.norm.ppf((r - .375) / (x.size + .25)).reshape(x.shape)


def rhat(x):
    x = np.asarray(x, dtype=float)
    n = x.shape[1]
    within = np.var(x, axis=1, ddof=1).mean()
    between = n * np.var(x.mean(axis=1), ddof=1)
    return float(np.sqrt((between / within + n - 1) / n))


def rank_rhat(x):
    s = split(x)
    return max(rhat(z_rank(s)), rhat(z_rank(np.abs(s - np.median(s)))))


def autocov(x, axis=1):
    x = np.asarray(x, dtype=float)
    n = x.shape[axis]
    f = np.fft.rfft(x - x.mean(axis=axis, keepdims=True), n=next_fast_len(2 * n), axis=axis)
    return np.fft.irfft(f * np.conjugate(f), n=next_fast_len(2 * n), axis=axis)[:, :n] / n


def ess(x):
    """Geyer initial-positive/monotone sequence; ArviZ 0.19 ESS algorithm."""
    x = np.asarray(x, dtype=float)
    if np.ptp(x) < np.finfo(float).resolution:
        return float(x.size)
    m, n = x.shape
    ac = autocov(x)
    w = ac[:, 0].mean() * n / (n - 1)
    vp = w * (n - 1) / n + (np.var(x.mean(axis=1), ddof=1) if m > 1 else 0.)
    rho = np.zeros(n)
    even, odd = 1., 1. - (w - ac[:, 1].mean()) / vp
    rho[:2] = [even, odd]
    t = 1
    while t < n - 3 and even + odd > 0:
        even = 1. - (w - ac[:, t + 1].mean()) / vp
        odd = 1. - (w - ac[:, t + 2].mean()) / vp
        if even + odd >= 0:
            rho[t + 1:t + 3] = [even, odd]
        t += 2
    mt = t - 2
    if even > 0:
        rho[mt + 1] = even
    t = 1
    while t <= mt - 2:
        if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t]:
            rho[t + 1:t + 3] = (rho[t - 1] + rho[t]) / 2
        t += 2
    tau = max(-1. + 2 * rho[:mt + 1].sum() + rho[mt + 1:mt + 2].sum(), 1 / np.log10(m * n))
    return float(m * n / tau)


def quantile_ess(x, p):
    return ess(split(np.asarray(x) <= np.quantile(x, p)))


def order_stat_mcse(x, p):
    """ArviZ beta/order-statistic quantile MCSE; no density bandwidth."""
    ne = quantile_ess(x, p)
    limits = stats.beta.ppf([.1586553, .8413447], ne * p + 1, ne * (1 - p) + 1)
    s = np.sort(np.asarray(x).ravel())
    lo = int(np.floor(max(limits[0] * s.size - 1, 0)))
    hi = int(np.ceil(min(limits[1] * s.size - 1, s.size - 1)))
    return float((s[hi] - s[lo]) / 2)


def metrics(x, endpoints=False):
    x = np.asarray(x, dtype=float)
    assert x.ndim == 2 and x.shape[0] == 4 and x.shape[1] >= 1500 and np.isfinite(x).all()
    se = ess(split(x))
    d = dict(rank_folded_split_Rhat=rank_rhat(x),
             bulk_ESS=ess(z_rank(split(x))),
             tail_ESS_5_95=min(quantile_ess(x, .05), quantile_ess(x, .95)),
             mean_ESS_split=se,
             mean_MCSE_split=float(x.std(ddof=1) / np.sqrt(se)),
             classic_unsplit_ESS_NumPyro=float(ndiag.effective_sample_size(x)),
             classic_unsplit_Rhat_NumPyro=float(ndiag.gelman_rubin(x)),
             classic_split_Rhat_NumPyro=float(ndiag.split_gelman_rubin(x)))
    if endpoints:
        kde = stats.gaussian_kde(x.ravel())
        d.update(mean=float(x.mean()), lower_95=float(np.quantile(x, .025)),
                 upper_95=float(np.quantile(x, .975)), P_positive=float((x > 0).mean()))
        for p, label in [(.025, 'lower'), (.975, 'upper')]:
            q = float(np.quantile(x, p))
            ni = float(ndiag.effective_sample_size((x <= q).astype(float)))
            d[f'{label}_endpoint_ESS_split'] = quantile_ess(x, p)
            d[f'{label}_endpoint_MCSE_order_statistic'] = order_stat_mcse(x, p)
            d[f'{label}_endpoint_MCSE_KDE_classic'] = float(np.sqrt(p * (1 - p) / ni) / kde([q])[0])
    return d


# --- contrasts ----------------------------------------------------------------------

def contrasts(samples, arms):
    """Equal-weight average over the observed problems of fitted success probabilities,
    differenced for each declared pair. Returns {name: (chains, draws) array}."""
    p = 1. / (1. + np.exp(-(samples['alpha'][:, :, :, None]
                            + samples['sigma_cell'][:, :, None, None] * samples['z_cell'][:, :, None, :]
                            + samples['sigma_ac'][:, :, None, None] * samples['z_ac'])))
    p = p.mean(axis=-1)
    idx = {a: i for i, a in enumerate(arms)}
    assert all(a in idx and b in idx for a, b in C.PAIRS.values())
    return {key: p[:, :, idx[a]] - p[:, :, idx[b]] for key, (a, b) in C.PAIRS.items()}


def contrast_summary(cd):
    flat = cd.reshape(-1)
    e = float(ndiag.effective_sample_size(cd))
    qs = np.quantile(flat, [.025, .975])
    kde = stats.gaussian_kde(flat)
    qmc = []
    for prob, q in zip([.025, .975], qs):
        ie = float(ndiag.effective_sample_size((cd <= q).astype(float)))
        qmc.append({'quantile': prob, 'estimate': float(q), 'indicator_effective_sample_size': ie,
                    'density_estimate': float(kde(q)[0]),
                    'delta_method_MCSE': float(np.sqrt(prob * (1 - prob) / ie) / kde(q)[0])})
    return {'mean': float(flat.mean()), 'central_95_interval': qs.tolist(),
            'P_positive': float((flat > 0).mean()), 'mcmc_effective_sample_size': e,
            'original_Rhat': float(ndiag.gelman_rubin(cd)), 'split_Rhat': float(ndiag.split_gelman_rubin(cd)),
            'mean_MCSE': float(flat.std(ddof=1) / np.sqrt(e)), 'quantile_MCSE': qmc}


# --- fitting ------------------------------------------------------------------------

def _sample(d, job, warmup, draws):
    m = MCMC(NUTS(model, target_accept_prob=C.TARGET_ACCEPT), num_warmup=warmup, num_samples=draws,
             num_chains=C.CHAINS, chain_method='sequential', progress_bar=False)
    m.run(jax.random.PRNGKey(C.SEED_FIT), arm_idx=jnp.array(d.arm_idx.to_numpy()),
          cell_idx=jnp.array(d.cell_idx.to_numpy()), n=jnp.array(d.n.to_numpy()),
          n_arm=len(job['arms']), n_cell=len(job['cells']), k=jnp.array(d.k.to_numpy()),
          alpha_sd=job['alpha_sd'], sigma_scale=job['sigma_scale'],
          extra_fields=('diverging', 'num_steps', 'accept_prob', 'potential_energy', 'energy'))
    samples = {k: np.asarray(v) for k, v in m.get_samples(group_by_chain=True).items()}
    extras = {k: np.asarray(v) for k, v in m.get_extra_fields(group_by_chain=True).items()}
    return samples, extras


def run_fit(job, d, save_draws_to=None, log=print):
    """Run one sampling job. ``d`` is the count design (arm_idx, cell_idx, k, n).

    Samples with the retry schedule until the convergence gates pass; raises
    AssertionError if the final schedule still fails. Returns the result dict.
    """
    t0 = time.perf_counter()
    attempts = []
    for warmup, draws in C.RETRY_SCHEDULE:
        samples, extras = _sample(d, job, warmup, draws)
        rh = max(float(np.max(ndiag.gelman_rubin(v))) for v in samples.values())
        rank = max(rank_rhat(v.reshape(4, draws, -1)[:, :, i])
                   for name, v in samples.items() if name != 'sigma_cell_'
                   for i in range(v.reshape(4, draws, -1).shape[-1]))
        div = int(extras['diverging'].sum())
        sat = int((extras['num_steps'] >= C.MAX_STEPS_SATURATED).sum())
        passed = rh < 1.01 and rank < 1.01 and div == 0 and sat == 0
        attempts.append(dict(warmup=warmup, retained_per_chain=draws, max_original_Rhat=rh,
                             max_rank_folded_split_Rhat=rank, divergences=div, tree_depth_saturations=sat))
        log(json.dumps({'name': job['name'], 'attempt': attempts[-1], 'passed': passed}))
        if passed:
            break
    assert passed, 'New posterior fails convergence/energy-tree gates'

    cdraw = contrasts(samples, job['arms'])
    csum = {k: contrast_summary(v) for k, v in cdraw.items()}
    mets = {k: metrics(v, endpoints=True) for k, v in cdraw.items()}
    sites = []
    for name, v in samples.items():
        if name == 'sigma_cell_':
            continue
        sh = v.reshape(v.shape[0], v.shape[1], -1)
        rows = [metrics(sh[:, :, i]) for i in range(sh.shape[-1])]
        sites.append(dict(site=name,
                          max_rank_folded_split_Rhat=max(r['rank_folded_split_Rhat'] for r in rows),
                          min_bulk_ESS=min(r['bulk_ESS'] for r in rows),
                          min_tail_ESS=min(r['tail_ESS_5_95'] for r in rows)))
    rank = max(r['max_rank_folded_split_Rhat'] for r in sites)
    div = int(extras['diverging'].sum())
    sat = int((extras['num_steps'] >= C.MAX_STEPS_SATURATED).sum())
    assert rank < C.GATES['max_rank_folded_split_rhat'] and div == 0 and sat == 0
    energy = extras['energy']
    bfmi = (np.diff(energy, axis=1) ** 2).mean(axis=1) / energy.var(axis=1)
    assert min(bfmi) > C.GATES['min_energy_bfmi']
    assert len(csum) == C.GATES['contrasts_per_fit']

    # limited posterior predictive check on the count blocks
    pooled = {k: v.reshape((-1,) + v.shape[2:]) for k, v in samples.items()}
    ai, ci = d.arm_idx.to_numpy(), d.cell_idx.to_numpy()
    logits = (pooled['alpha'][:, ai] + pooled['sigma_cell'][:, None] * pooled['z_cell'][:, ci]
              + pooled['sigma_ac'][:, None] * pooled['z_ac'][:, ai, ci])
    probability = 1 / (1 + np.exp(-logits))
    n, k = d.n.to_numpy(), d.k.to_numpy()
    rng = np.random.default_rng(C.SEED_FIT)
    replicated = rng.binomial(n[None, :], probability)
    mean = n[None, :] * probability
    variance = mean * (1 - probability)
    obs = (((k[None, :] - mean) ** 2) / (variance + 1e-9)).sum(axis=1)
    rep = (((replicated - mean) ** 2) / (variance + 1e-9)).sum(axis=1)
    ppc = dict(present_blocks=len(d), replicated_datasets=len(probability),
               posterior_predictive_P_replicated_Pearson_ge_observed=float((rep >= obs).mean()),
               observed_extreme_blocks=int(((k == 0) | (k == n)).sum()),
               replicated_extreme_block_central_95_interval=np.quantile(
                   ((replicated == 0) | (replicated == n[None, :])).sum(axis=1), [.025, .975]).tolist())

    if save_draws_to is not None:
        save_draws_to.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_draws_to / 'posterior_by_chain.npz', **samples)
        np.savez_compressed(save_draws_to / 'sampler_fields_by_chain.npz', **extras)
        np.savez_compressed(save_draws_to / 'contrast_draws_by_chain.npz', **cdraw)

    meta = {k: v for k, v in job.items() if k not in ('arms', 'cells')}
    return {**meta, 'arms': job['arms'], 'cells': job['cells'], 'seed': C.SEED_FIT, 'attempts': attempts,
            'fit_elapsed_seconds': time.perf_counter() - t0, 'max_rank_folded_split_Rhat': rank,
            'min_bulk_ESS': min(r['min_bulk_ESS'] for r in sites),
            'min_tail_ESS': min(r['min_tail_ESS'] for r in sites),
            'divergences': div, 'tree_depth_saturations': sat, 'energy_BFMI_per_chain': bfmi.tolist(),
            'site_diagnostics': sites, 'contrasts': csum, 'contrast_modern_diagnostics': mets,
            'limited_posterior_predictive_checks': ppc, 'contrast_pairs': {k: list(v) for k, v in C.PAIRS.items()},
            'environment': {'python': sys.version, 'numpy': np.__version__, 'pandas': pd.__version__,
                            'jax': jax.__version__, 'numpyro': numpyro.__version__,
                            'jax_backend': jax.default_backend(), 'chains': '4 sequential'},
            'all_diagnostic_gates_passed': True}
