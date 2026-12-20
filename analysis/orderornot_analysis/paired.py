"""Paired native-response sign and target-attainment summaries (no model fits).

Ported from the paper's frozen analysis: same algorithms, same RNG resets
(a fresh ``default_rng(20260724)`` for every resampling scheme, scope and contrast).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .targets import design, load_group, successes


def resample(a, bayesian=True):
    problems, seeds = a.shape
    draws = C.PAIRED_DRAWS
    rng = np.random.default_rng(C.SEED_PAIRED)
    fixed = a[np.arange(problems)[None, :, None], rng.integers(seeds, size=(draws, problems, seeds))].mean(axis=(1, 2))
    rng = np.random.default_rng(C.SEED_PAIRED)
    cp = rng.integers(problems, size=(draws, problems))
    sn = rng.integers(seeds, size=(draws, problems, seeds))
    two = a[cp[:, :, None], sn].mean(axis=(1, 2))
    row = {'mean': float(a.mean()),
           'fixed_problem_paired_seed_percentile_95_lower': float(np.quantile(fixed, .025)),
           'fixed_problem_paired_seed_percentile_95_upper': float(np.quantile(fixed, .975)),
           'problem_then_paired_seed_percentile_95_lower': float(np.quantile(two, .025)),
           'problem_then_paired_seed_percentile_95_upper': float(np.quantile(two, .975))}
    if bayesian:
        rng = np.random.default_rng(C.SEED_PAIRED)
        bb = rng.dirichlet(np.ones(problems), draws) @ a.mean(axis=1)
        row.update(bayesian_problem_weight_central_95_lower=float(np.quantile(bb, .025)),
                   bayesian_problem_weight_central_95_upper=float(np.quantile(bb, .975)))
    return row


def run(data_dir, out_dir):
    out = Path(out_dir) / 'paired'
    out.mkdir(parents=True, exist_ok=True)
    rows, problem, exact, dd = [], [], [], []
    for group in C.GROUPS:
        run_df, anchor, arms, cells = load_group(data_dir, group)
        assert len(arms) == 13 and all(a != 'turbo_gp_ec' for a in arms)
        scored = run_df.merge(anchor, on=['cell', 'seed'], validate='many_to_one')
        scored['success'] = (scored.final_score <= scored.L + .01 * (scored.U - scored.L)).astype(int)
        dsg = design(successes(run_df, anchor, C.PRIMARY_TAU), arms, cells)
        observed = scored.groupby(['arm', 'cell']).success.agg(['sum', 'size'])
        merged = dsg.set_index(['arm', 'cell']).join(observed)
        assert (merged.k == merged['sum']).all() and (merged.n == merged['size']).all()
        expected = pd.MultiIndex.from_product([cells, range(10)], names=['cell', 'seed'])
        y = scored.pivot(index=['cell', 'seed'], columns='arm', values='final_score').reindex(expected)
        hits = scored.pivot(index=['cell', 'seed'], columns='arm', values='success').reindex(expected)
        assert y.shape == (10 * len(cells), 13) and y.notna().all().all()
        for name, (a, b) in C.PAIRS.items():
            sign = np.sign(y[b].to_numpy() - y[a].to_numpy()).reshape(len(cells), 10)
            delta = (hits[a].to_numpy() - hits[b].to_numpy()).reshape(len(cells), 10)
            native = {'group': group, 'contrast': name, 'first_arm': a, 'second_arm': b,
                      'outcome': 'native_final_response_sign', 'problems': len(cells),
                      'paired_seed_blocks': len(expected), 'wins_first': int((sign > 0).sum()),
                      'wins_second': int((sign < 0).sum()), 'ties': int((sign == 0).sum()), **resample(sign)}
            target = {'group': group, 'contrast': name, 'first_arm': a, 'second_arm': b,
                      'outcome': 'attainment_difference_tau0.01', 'problems': len(cells),
                      'paired_seed_blocks': len(expected), 'first_hits': int(hits[a].sum()),
                      'second_hits': int(hits[b].sum()),
                      'both_success': int(((hits[a] == 1) & (hits[b] == 1)).sum()),
                      'first_only_success': int(((hits[a] == 1) & (hits[b] == 0)).sum()),
                      'second_only_success': int(((hits[a] == 0) & (hits[b] == 1)).sum()),
                      'both_failure': int(((hits[a] == 0) & (hits[b] == 0)).sum()), **resample(delta, False)}
            rows.extend([native, target])
            for j, cell in enumerate(cells):
                problem.append({'group': group, 'contrast': name, 'cell': cell, 'first_arm': a, 'second_arm': b,
                                'native_mean_sign': float(sign[j].mean()), 'wins_first': int((sign[j] > 0).sum()),
                                'wins_second': int((sign[j] < 0).sum()), 'ties': int((sign[j] == 0).sum()),
                                'attainment_difference': float(delta[j].mean())})
                for seed in range(10):
                    k = j * 10 + seed
                    exact.append({'group': group, 'contrast': name, 'cell': cell, 'seed': seed, 'first_arm': a,
                                  'second_arm': b, 'first_native_response': float(y[a].iloc[k]),
                                  'second_native_response': float(y[b].iloc[k]),
                                  'native_sign': float(sign[j, seed]), 'first_attainment': int(hits[a].iloc[k]),
                                  'second_attainment': int(hits[b].iloc[k]),
                                  'attainment_difference': int(delta[j, seed])})
        # Separate descriptive four-arm outcome; not one of the 14 pair contrasts.
        pfn = np.sign(y.tabpfn.to_numpy() - y.turbo_tabpfn_c2000.to_numpy())
        gp = np.sign(y.gp.to_numpy() - y.turbo_gp.to_numpy())
        sd = (pfn - gp).reshape(len(cells), 10)
        td = (hits.turbo_tabpfn_c2000 - hits.tabpfn - hits.turbo_gp + hits.gp).to_numpy().reshape(len(cells), 10)
        dd.extend([
            {'group': group, 'contrast': 'confinement_sign_gain_difference',
             'outcome': 'sign(y_plain_PFN-y_TR_PFN)-sign(y_plain_GP-y_TR_GP)', 'problems': len(cells),
             'paired_seed_blocks': len(expected), **resample(sd)},
            {'group': group, 'contrast': 'confinement_attainment_gain_difference',
             'outcome': 'I_TR_PFN-I_plain_PFN-I_TR_GP+I_plain_GP', 'problems': len(cells),
             'paired_seed_blocks': len(expected), **resample(td, False)}])
        print(f'paired: {group} done', flush=True)
    frame = pd.DataFrame(rows)
    frame.query("outcome == 'native_final_response_sign'").to_csv(out / 'native_response_paired_summary.csv', index=False)
    frame.query("outcome != 'native_final_response_sign'").to_csv(out / 'target_attainment_paired_summary.csv', index=False)
    pd.DataFrame(problem).to_csv(out / 'paired_results_by_problem.csv', index=False)
    pd.DataFrame(exact).to_csv(out / 'paired_exact_rows.csv', index=False)
    pd.DataFrame(dd).to_csv(out / 'supplementary_principal_confinement_DD.csv', index=False)
    print(f'paired: wrote {out}')
