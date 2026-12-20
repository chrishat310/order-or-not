"""Tables derived from the saved fits (``<out>/fits/<job>/result.json``).

Port of the paper's export step. Tables that need only some fits are written as soon as those fits
exist; tables that span the whole 37-job plan are written only when all 37 results are present.

- ``default_baseline_contrasts.csv``: the 14 contrasts of the four baseline fits (needs those four)
- ``fitted_rates_13_arms.csv``: posterior attainment rate per arm (needs the baseline fits run with
  ``--save-draws``)
- ``all_37_jobs_14_contrasts.csv``, ``sampling_diagnostics.csv``, ``prior_grid_summary.csv``,
  ``engineering_tolerance_contrasts.csv``, ``ordinal_six_reference_omissions.csv`` (need all 37 fits)

``effective_reference_anchor_sha256`` is the SHA-256 of the dataset's six-reference anchor file of the
group; it is left empty for the leave-one-reference-out jobs (their anchors are re-derived in memory).
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .targets import build_plan


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _writecsv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _direction(c):
    lo, hi = c['central_95_interval']
    return 'positive' if lo > 0 else 'negative' if hi < 0 else 'unresolved'


def _load_results(out_dir, jobs):
    passed = {}
    for j in jobs:
        p = Path(out_dir) / 'fits' / j['name'] / 'result.json'
        if p.exists():
            r = json.loads(p.read_text())
            if r.get('all_diagnostic_gates_passed'):
                passed[j['name']] = r
    return passed


def contrast_rows(job, r, anchor_sha):
    rows = []
    for name, c in r['contrasts'].items():
        d = r['contrast_modern_diagnostics'][name]
        rows.append({'job': job['name'], 'group': job['group'], 'kind': job['kind'], 'alpha_sd': job['alpha_sd'],
                     'sigma_scale': job['sigma_scale'], 'tau': job['tau'],
                     'omitted_reference': job['omitted_reference'], 'contrast': name, 'mean': c['mean'],
                     'lower_95': c['central_95_interval'][0], 'upper_95': c['central_95_interval'][1],
                     'P_positive': c['P_positive'], 'direction': _direction(c), 'mean_pp': 100 * c['mean'],
                     'lower_95_pp': 100 * c['central_95_interval'][0], 'upper_95_pp': 100 * c['central_95_interval'][1],
                     'mean_MCSE_pp': 100 * d['mean_MCSE_split'],
                     'lower_endpoint_MCSE_pp': 100 * d['lower_endpoint_MCSE_order_statistic'],
                     'upper_endpoint_MCSE_pp': 100 * d['upper_endpoint_MCSE_order_statistic'],
                     'contrast_rank_folded_split_Rhat': d['rank_folded_split_Rhat'], 'bulk_ESS': d['bulk_ESS'],
                     'tail_ESS': d['tail_ESS_5_95'], 'lower_endpoint_ESS': d['lower_endpoint_ESS_split'],
                     'upper_endpoint_ESS': d['upper_endpoint_ESS_split'],
                     'effective_reference_anchor_sha256': anchor_sha})
    return rows


def _fitted_rates(out_dir, designs, results):
    """Posterior attainment rate per arm and group (equal weight over problems) from saved draws."""
    from .model import ess, order_stat_mcse, quantile_ess, rank_rhat, split, z_rank
    rows = []
    for group in C.GROUPS:
        name = f'{group}_thirteen_baseline'
        post = Path(out_dir) / 'fits' / name / 'posterior_by_chain.npz'
        if name not in results or not post.exists():
            return None
        r = results[name]
        d = designs[(group, 'baseline')]
        with np.load(post) as pp:
            s = {k: pp[k] for k in pp.files}
        p = (1. / (1. + np.exp(-(s['alpha'][:, :, :, None] + s['sigma_cell'][:, :, None, None] * s['z_cell'][:, :, None, :]
                                + s['sigma_ac'][:, :, None, None] * s['z_ac'])))).mean(axis=-1)
        for ai, arm in enumerate(r['arms']):
            x = p[:, :, ai]
            xf = x.astype(float)
            lo, hi = np.quantile(x, [.025, .975])
            se = ess(split(xf))
            dd = d[d.arm == arm]
            rows.append({'group': group, 'arm': arm, 'arm_idx': ai, 'problems': len(r['cells']),
                         'empirical_k': int(dd.k.sum()), 'empirical_n': int(dd.n.sum()),
                         'empirical_rate': float((dd.k / dd.n).mean()), 'posterior_mean_rate': float(x.mean()),
                         'posterior_lower_95_rate': float(lo), 'posterior_upper_95_rate': float(hi),
                         'posterior_mean_rate_pp': 100 * float(x.mean()), 'posterior_lower_95_rate_pp': 100 * float(lo),
                         'posterior_upper_95_rate_pp': 100 * float(hi),
                         'mean_MCSE_pp': 100 * float(xf.std(ddof=1) / np.sqrt(se)),
                         'lower_endpoint_MCSE_pp': 100 * order_stat_mcse(xf, .025),
                         'upper_endpoint_MCSE_pp': 100 * order_stat_mcse(xf, .975),
                         'rank_folded_split_Rhat': rank_rhat(xf), 'bulk_ESS': ess(z_rank(split(xf))),
                         'tail_ESS': min(quantile_ess(xf, .05), quantile_ess(xf, .95)),
                         'scope': 'Equal-weight posterior rate over observed problems.',
                         'OS_budget_cohort_retrospective_admission': group == 'bbob' and arm == 'hebo_tabpfn_budget'})
    return rows


def run(data_dir, out_dir):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    jobs, designs, omissions = build_plan(data_dir)
    results = _load_results(out_dir, jobs)
    out = out_dir / 'model'
    out.mkdir(parents=True, exist_ok=True)
    anchors = {g: _sha(data_dir / 'targets' / f'{g}_six_reference_anchors.csv') for g in C.GROUPS}

    def rows_of(job):
        sha = '' if job['omitted_reference'] else anchors[job['group']]
        return contrast_rows(job, results[job['name']], sha)

    baseline = [j for j in jobs if j['kind'] == 'baseline']
    written = []
    if all(j['name'] in results for j in baseline):
        _writecsv(out / 'default_baseline_contrasts.csv', [r for j in baseline for r in rows_of(j)])
        written.append('default_baseline_contrasts.csv')
        rates = _fitted_rates(out_dir, designs, results)
        if rates:
            _writecsv(out / 'fitted_rates_13_arms.csv', rates)
            written.append('fitted_rates_13_arms.csv')
        else:
            print('fitexports: fitted_rates_13_arms.csv skipped (run the baseline fits with --save-draws)')
    else:
        missing = [j['name'] for j in baseline if j['name'] not in results]
        print(f'fitexports: default_baseline_contrasts.csv skipped (missing fits: {missing})')

    missing_all = [j['name'] for j in jobs if j['name'] not in results]
    if missing_all:
        print(f'fitexports: {len(missing_all)} of {len(jobs)} fits missing; the tables that span all jobs are skipped')
    else:
        rows = [r for j in jobs for r in rows_of(j)]
        _writecsv(out / 'all_37_jobs_14_contrasts.csv', rows)
        diagnostics = []
        for j in jobs:
            r = results[j['name']]
            a = r['attempts'][-1]
            diagnostics.append({'job': j['name'], 'group': j['group'], 'kind': j['kind'], 'warmup': a['warmup'],
                                'retained_per_chain': a['retained_per_chain'], 'attempts': len(r['attempts']),
                                'rank_folded_split_Rhat_max': r['max_rank_folded_split_Rhat'],
                                'bulk_ESS_min': r['min_bulk_ESS'], 'tail_ESS_min': r['min_tail_ESS'],
                                'min_BFMI': min(r['energy_BFMI_per_chain']), 'divergences': r['divergences'],
                                'tree_depth_saturations': r['tree_depth_saturations'], 'all_gates_passed': True})
        _writecsv(out / 'sampling_diagnostics.csv', diagnostics)
        frame = pd.DataFrame(rows)
        prior = []
        for (group, key), d in frame[frame.kind.isin(['baseline', 'prior'])].groupby(['group', 'contrast']):
            prior.append({'group': group, 'contrast': key, 'settings': len(d), 'minimum_mean_pp': float(d.mean_pp.min()),
                          'maximum_mean_pp': float(d.mean_pp.max()),
                          'minimum_lower_endpoint_pp': float(d.lower_95_pp.min()),
                          'maximum_lower_endpoint_pp': float(d.lower_95_pp.max()),
                          'minimum_upper_endpoint_pp': float(d.upper_95_pp.min()),
                          'maximum_upper_endpoint_pp': float(d.upper_95_pp.max()),
                          'direction_calls': '|'.join(sorted(set(d.direction))),
                          'scope': 'Ranges over separate prior fits, not a pooled credible interval.'})
        _writecsv(out / 'prior_grid_summary.csv', prior)
        _writecsv(out / 'engineering_tolerance_contrasts.csv',
                  [r for r in rows if r['group'] in C.TAU_GROUPS and r['kind'] in ['baseline', 'tolerance']])
        lomo = []
        for o in omissions:
            name = o.get('fit_job') or o.get('reuse_job')
            for key, c in results[name]['contrasts'].items():
                lomo.append({'omitted_reference': o['omitted_reference'], 'posterior_job': name,
                             'posterior_reused_exact_same_selected13_count_design': bool(o.get('reuse_job')),
                             'changed_binomial_rows': o['changed_binomial_rows'],
                             'effective_reference_arms': '|'.join(a for a in C.REFERENCE_ARMS if a != o['omitted_reference']),
                             'primary_reference_anchor_sha256': anchors['ordinal'],
                             'effective_reference_anchor_sha256': '', 'contrast': key,
                             'mean_pp': 100 * c['mean'], 'lower_95_pp': 100 * c['central_95_interval'][0],
                             'upper_95_pp': 100 * c['central_95_interval'][1], 'direction': _direction(c)})
        _writecsv(out / 'ordinal_six_reference_omissions.csv', lomo)
        written += ['all_37_jobs_14_contrasts.csv', 'sampling_diagnostics.csv', 'prior_grid_summary.csv',
                    'engineering_tolerance_contrasts.csv', 'ordinal_six_reference_omissions.csv']
    print(f'fitexports: wrote {written} to {out}')
    return written
