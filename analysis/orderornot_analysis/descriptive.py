"""Descriptive analysis: attainment curves with bootstrap bands, un-clipped gaps, ranks.

Numeric part of the paper's frozen descriptive analysis. Figure rendering lives in
``figures/``; ``curves.csv``, ``per_problem_curves.csv`` and ``ranks.csv`` are its inputs.
"""
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .targets import design, load_group, successes

ARMS = C.DESCRIPTIVE_ARMS


def writecsv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def run(data_dir, out_dir):
    data_dir = Path(data_dir)
    out = Path(out_dir) / 'descriptive'
    out.mkdir(parents=True, exist_ok=True)
    tr = pd.read_parquet(data_dir / 'trajectories.parquet', columns=['group', 'arm', 'cell', 'seed', 'iteration', 'score'])
    curve_rows, rate_rows, problem_rows, rank_rows, pair_rows, run_rows = [], [], [], [], [], []
    per_problem_curve_rows = []
    bands, checks = {}, {}
    DRAWS = C.DESCRIPTIVE_DRAWS
    seed_sequence = np.random.SeedSequence(C.SEED_DESCRIPTIVE).spawn(len(C.GROUPS))
    for gi, g in enumerate(C.GROUPS):
        runs, a, _, cells = load_group(data_dir, g)
        Cn = len(cells)
        total = Cn * 10
        assert set(C.GROUP_ARMS[g]) == set(ARMS) and len(ARMS) == 13
        runs = runs[runs.arm.isin(ARMS)]
        assert len(runs) == 13 * total and runs.complete_200.all()
        t = tr[(tr.group == g) & tr.arm.isin(ARMS) & tr.cell.isin(cells)].copy()
        assert len(t) == 13 * total * 200
        assert not t.duplicated(['arm', 'cell', 'seed', 'iteration']).any()
        idx = pd.MultiIndex.from_product([ARMS, cells, range(10), range(1, 201)], names=['arm', 'cell', 'seed', 'iteration'])
        score_series = t.set_index(['arm', 'cell', 'seed', 'iteration']).score.reindex(idx)
        assert score_series.notna().all()
        score = score_series.to_numpy(dtype=float).reshape(13, Cn, 10, 200)
        assert np.isfinite(score).all() and np.all(np.diff(score, axis=-1) <= 0)
        ridx = pd.MultiIndex.from_product([ARMS, cells, range(10)], names=['arm', 'cell', 'seed'])
        old = runs.set_index(['arm', 'cell', 'seed']).reindex(ridx)
        first_error = float(abs(score[..., 0].reshape(-1) - old.first_score.to_numpy()).max())
        final_error = float(abs(score[..., -1].reshape(-1) - old.final_score.to_numpy()).max())
        assert np.allclose(score[..., 0].reshape(-1), old.first_score, rtol=1e-12, atol=0)
        assert np.allclose(score[..., -1].reshape(-1), old.final_score, rtol=1e-12, atol=0)
        axidx = pd.MultiIndex.from_product([cells, range(10)], names=['cell', 'seed'])
        ab = a.set_index(['cell', 'seed']).reindex(axidx)
        L = ab.L.to_numpy().reshape(Cn, 10)
        U = ab.U.to_numpy().reshape(Cn, 10)
        assert np.isfinite(L).all() and np.all(U > L)
        gap = (score - L[None, :, :, None]) / (U - L)[None, :, :, None]
        assert np.isfinite(gap).all()
        success = score <= (L + .01 * (U - L))[None, :, :, None]
        assert np.all(np.diff(success.astype(np.int8), axis=-1) >= 0)
        dsg = design(successes(runs, a, C.PRIMARY_TAU), C.GROUP_ARMS[g], cells).set_index(['arm', 'cell'])
        counts = success[..., -1].sum(axis=-1)
        for ai, arm in enumerate(ARMS):
            assert np.array_equal(counts[ai], dsg.loc[[(arm, c) for c in cells]].k.to_numpy())
            assert (dsg.loc[[(arm, c) for c in cells]].n == 10).all()
        first_hits = np.where(success.any(axis=-1), success.argmax(axis=-1) + 1, 201).astype(np.int16)
        assert np.array_equal(first_hits[..., None] <= np.arange(1, 201), success)
        rng = np.random.default_rng(seed_sequence[gi])
        boot_counts = np.empty((13, DRAWS, 200), dtype=np.uint16)
        for start in range(0, DRAWS, 1000):
            stop = min(start + 1000, DRAWS)
            B = stop - start
            cp = rng.integers(Cn, size=(B, Cn))
            sn = rng.integers(10, size=(B, Cn, 10))
            offsets = np.arange(B, dtype=np.int64)[:, None, None] * 202
            for ai in range(13):
                hits = first_hits[ai][cp[:, :, None], sn]
                hist = np.bincount((offsets + hits).reshape(-1), minlength=B * 202).reshape(B, 202)
                boot_counts[ai, start:stop] = np.cumsum(hist[:, 1:201], axis=1)
                if start == 0:
                    assert np.array_equal(boot_counts[ai, 0], (hits[0, :, :, None] <= np.arange(1, 201)).sum(axis=(0, 1)))
        lower, upper = np.quantile(boot_counts, [.025, .975], axis=1) / total
        observed = success.mean(axis=(1, 2))
        mean_gap = gap.mean(axis=(1, 2))
        median_gap = np.median(gap, axis=(1, 2))
        assert np.all(lower <= upper) and np.all((lower >= 0) & (upper <= 1))
        assert np.all(np.diff(lower, axis=-1) >= -1e-12) and np.all(np.diff(upper, axis=-1) >= -1e-12)
        ranks = pd.DataFrame(counts.T / 10, index=cells, columns=ARMS).rank(axis=1, method='average', ascending=False)
        gaps_by_problem = gap[..., -1].mean(axis=-1)
        # per-problem curves over the ten seeds (feeds the convergence figures)
        mean_gap_pp = gap.mean(axis=2)
        median_gap_pp = np.median(gap, axis=2)
        attain_pp = success.mean(axis=2)
        for ai, arm in enumerate(ARMS):
            rate_rows.append(dict(group=g, arm=arm, problems=Cn, runs=total, attaining=int(counts[ai].sum()),
                                  observed_attainment=float(observed[ai, -1]),
                                  bootstrap_lower_95=float(lower[ai, -1]), bootstrap_upper_95=float(upper[ai, -1]),
                                  mean_final_gap=float(mean_gap[ai, -1]), median_final_gap=float(median_gap[ai, -1]),
                                  mean_problem_rank=float(ranks[arm].mean()),
                                  negative_final_gaps=int((gap[ai, :, :, -1] < 0).sum()),
                                  final_gaps_above_one=int((gap[ai, :, :, -1] > 1).sum())))
            rank_rows.append(dict(group=g, arm=arm, rank_field_size=13,
                                  mean_problem_attainment_rank=float(ranks[arm].mean()),
                                  rank_definition='Descending final target attainment within each problem; average ties; equal problem mean.'))
            for ci, cell in enumerate(cells):
                problem_rows.append(dict(group=g, arm=arm, cell=cell, k=int(counts[ai, ci]), n=10,
                                         attainment=float(counts[ai, ci] / 10),
                                         mean_final_gap=float(gaps_by_problem[ai, ci]),
                                         median_final_gap=float(np.median(gap[ai, ci, :, -1])),
                                         attainment_rank=float(ranks.loc[cell, arm])))
                for seed in range(10):
                    run_rows.append(dict(group=g, arm=arm, cell=cell, seed=seed,
                                         first_score=float(score[ai, ci, seed, 0]),
                                         final_score=float(score[ai, ci, seed, -1]),
                                         L=float(L[ci, seed]), U=float(U[ci, seed]),
                                         target_1percent=float(L[ci, seed] + .01 * (U[ci, seed] - L[ci, seed])),
                                         final_gap=float(gap[ai, ci, seed, -1]),
                                         attained=int(success[ai, ci, seed, -1]),
                                         first_hit_iteration=int(first_hits[ai, ci, seed])))
            for iteration in range(200):
                curve_rows.append(dict(group=g, arm=arm, iteration=iteration + 1,
                                       attainment=float(observed[ai, iteration]),
                                       bootstrap_lower_95=float(lower[ai, iteration]),
                                       bootstrap_upper_95=float(upper[ai, iteration]),
                                       mean_normalized_gap=float(mean_gap[ai, iteration]),
                                       median_normalized_gap=float(median_gap[ai, iteration])))
        for ci, cell in enumerate(cells):          # order: group, cell, arm, iteration
            for ai, arm in enumerate(ARMS):
                for iteration in range(200):
                    per_problem_curve_rows.append(dict(group=g, cell=cell, arm=arm, iteration=iteration + 1,
                                                       mean_normalized_gap=float(mean_gap_pp[ai, ci, iteration]),
                                                       median_normalized_gap=float(median_gap_pp[ai, ci, iteration]),
                                                       attainment=float(attain_pp[ai, ci, iteration])))
        for i, j in itertools.combinations(range(13), 2):
            differences = gaps_by_problem[i] - gaps_by_problem[j]
            for ci, cell in enumerate(cells):
                pair_rows.append(dict(group=g, first_arm=ARMS[i], second_arm=ARMS[j], cell=cell,
                                      mean_gap_first_minus_second=float(differences[ci]),
                                      positive_favors='second_arm',
                                      native_response_first_wins=int((score[i, ci, :, -1] < score[j, ci, :, -1]).sum()),
                                      native_response_second_wins=int((score[i, ci, :, -1] > score[j, ci, :, -1]).sum()),
                                      native_response_ties=int((score[i, ci, :, -1] == score[j, ci, :, -1]).sum())))
        bands[g] = dict(arms=ARMS, cells=cells, mean=observed.tolist(), lower_95=lower.tolist(),
                        upper_95=upper.tolist(), mean_gap=mean_gap.tolist(), median_gap=median_gap.tolist())
        checks[g] = dict(arms=13, problems=Cn, runs=13 * total, trajectory_rows=len(t),
                         first_max_abs_error=first_error, final_max_abs_error=final_error,
                         all_finals_match_model_counts=True, negative_gap_rows=int((gap < 0).sum()),
                         gap_rows_above_one=int((gap > 1).sum()), min_normalized_gap=float(gap.min()),
                         max_normalized_gap=float(gap.max()), bootstrap_direct_spot_checks_passed=True)
        print(json.dumps(dict(completed=g, **checks[g])), flush=True)
        del boot_counts
    for name, rows in [('curves.csv', curve_rows), ('observed_rates_gaps_ranks.csv', rate_rows),
                       ('per_problem_rates_gaps_ranks.csv', problem_rows), ('ranks.csv', rank_rows),
                       ('per_problem_curves.csv', per_problem_curve_rows),
                       ('all_pairwise_problem_gaps_and_signs.csv', pair_rows),
                       ('native_final_scores_and_targets.csv', run_rows)]:
        writecsv(out / name, rows)
    method = dict(replicates=DRAWS, seed=C.SEED_DESCRIPTIVE, seed_rule='SeedSequence.spawn in declared four-group order.',
                  resampling='Resample C observed problem slots, then ten complete seed-label trajectories within each slot; share indices across all arms and times.',
                  interval='Pointwise empirical 2.5/97.5 bootstrap percentiles; not simultaneous bands or Bayesian credible intervals.',
                  targets='Six-reference anchors fixed inside bootstrap.',
                  rank='13-arm within-problem final attainment, average ties, equal weighting across observed problems.',
                  gap='(native incumbent-L)/(U-L), no clipping; negative gaps and gaps above one retained.')
    dump(out / 'curve_data.json', dict(method=method, bands=bands))
    # Plain ordinal magnitude decomposition (numbers only).
    gp = next(r for r in rate_rows if r['group'] == 'ordinal' and r['arm'] == 'gp')
    pfn = next(r for r in rate_rows if r['group'] == 'ordinal' and r['arm'] == 'tabpfn')
    by_problem = pd.DataFrame(problem_rows).query("group=='ordinal'").pivot(index='cell', columns='arm', values='mean_final_gap')
    d = by_problem.gp - by_problem.tabpfn
    magnitude = dict(mean_GP_gap=gp['mean_final_gap'], mean_TabPFN_gap=pfn['mean_final_gap'],
                     mean_GP_minus_TabPFN=float(d.mean()), problems_favoring_TabPFN=int((d > 0).sum()),
                     per_problem_GP_minus_TabPFN=d.to_dict(),
                     pressure_vessel_contribution_percent=float(100 * d['pressure_vessel'] / d.sum()),
                     cantilever_contribution_percent=float(100 * d['cantilever_beam'] / d.sum()),
                     without_pressure_vessel_mean_GP_minus_TabPFN=float(d.drop('pressure_vessel').mean()))
    dump(out / 'ordinal_plain_gap_decomposition.json', magnitude)
    dump(out / 'checks.json', dict(status='PASS', groups=checks, methods=method, selected_ids=ARMS, total_runs=len(run_rows)))
    print(f'descriptive: wrote {out}')
