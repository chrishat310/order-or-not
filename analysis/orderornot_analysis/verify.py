"""Compare regenerated outputs with the frozen reference values in ``analysis/expected``.

Integers and counts, paired outputs and descriptive outputs must match exactly.
Fit contrasts are compared with an absolute tolerance (config.FIT_VERIFY_TOLERANCE);
the absolute differences are always reported. Only stages whose outputs exist in
``out_dir`` are checked (a missing stage is reported as SKIPPED, not as a pass).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

EXPECTED = Path(__file__).resolve().parents[1] / 'expected'


def _read(path):
    return pd.read_csv(path, float_precision='round_trip')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare_frames(got, want, label):
    """Exact comparison of two tables (same rows in the same order). Returns (ok, message)."""
    if list(got.columns) != list(want.columns):
        return False, f'{label}: columns differ {list(got.columns)} vs {list(want.columns)}'
    if len(got) != len(want):
        return False, f'{label}: {len(got)} rows vs {len(want)} expected'
    worst = 0.
    ok = True
    for c in want.columns:
        g, w = got[c], want[c]
        if pd.api.types.is_numeric_dtype(w) and pd.api.types.is_numeric_dtype(g):
            both_nan = g.isna().to_numpy() & w.isna().to_numpy()
            diff = np.where(both_nan, 0., np.abs(g.to_numpy(dtype=float) - w.to_numpy(dtype=float)))
            if np.isnan(diff).any() or diff.max(initial=0.) > 0:
                ok = False
                worst = max(worst, float(np.nanmax(diff)) if np.isfinite(diff).any() else float('inf'))
        elif not (g.fillna('').astype(str).to_numpy() == w.fillna('').astype(str).to_numpy()).all():
            ok = False
            worst = float('inf')
    return ok, f'{label}: {len(want)} rows, ' + ('exact' if ok else f'MISMATCH (max abs numeric diff {worst:.3g})')


def verify_targets(out_dir):
    out = Path(out_dir) / 'targets'
    if not (out / 'designs.csv').exists():
        return None, ['targets: SKIPPED (no output)']
    msgs, ok = [], True
    key = ['group', 'design_id', 'arm', 'cell']
    got = pd.read_csv(out / 'designs.csv').sort_values(key).reset_index(drop=True)
    want = pd.read_csv(EXPECTED / 'designs.csv').sort_values(key).reset_index(drop=True)
    want = want[list(got.columns)] if set(want.columns) == set(got.columns) else want
    o, m = compare_frames(got, want, 'k,n per arm x cell, all designs (baseline, tau, omission)')
    ok &= o
    msgs.append(m)
    plan = json.loads((out / 'fit_plan.json').read_text())['jobs']
    gj = pd.DataFrame(plan)
    gj['omitted_reference'] = gj['omitted_reference'].fillna('')
    wj = pd.read_csv(EXPECTED / 'fit_jobs.csv', keep_default_na=False)
    wj['omitted_reference'] = wj['omitted_reference'].astype(str)
    cols = ['name', 'group', 'kind', 'alpha_sd', 'sigma_scale', 'tau', 'design_id', 'omitted_reference', 'design_fingerprint']
    o, m = compare_frames(gj[cols], wj[cols], 'fit job list incl. design fingerprints')
    ok &= o
    msgs.append(m)
    return ok, msgs


def verify_fits(out_dir):
    fits = sorted((Path(out_dir) / 'fits').glob('*/result.json'))
    if not fits:
        return None, ['fits: SKIPPED (no output)']
    want = pd.read_csv(EXPECTED / 'fit_contrasts.csv').set_index(['job', 'contrast'])
    wj = pd.read_csv(EXPECTED / 'fit_jobs.csv', keep_default_na=False).set_index('name')
    msgs, ok = [], True
    for p in fits:
        r = json.loads(p.read_text())
        name = r['name']
        fp_ok = r['design_fingerprint'] == wj.loc[name, 'design_fingerprint']
        diffs = []
        for c, v in r['contrasts'].items():
            w = want.loc[(name, c)]
            diffs += [abs(v['mean'] - w['mean']), abs(v['central_95_interval'][0] - w['lower_95']),
                      abs(v['central_95_interval'][1] - w['upper_95'])]
        mx = max(diffs)
        job_ok = fp_ok and len(r['contrasts']) == 14 and mx <= C.FIT_VERIFY_TOLERANCE and r['all_diagnostic_gates_passed']
        ok &= job_ok
        msgs.append(f'fit {name}: fingerprint {"match" if fp_ok else "MISMATCH"}, {len(diffs) // 3} contrasts, '
                    f'max |diff| mean/interval = {mx:.3g} (tol {C.FIT_VERIFY_TOLERANCE}) -> {"PASS" if job_ok else "FAIL"}')
    return ok, msgs


def verify_paired(out_dir):
    out = Path(out_dir) / 'paired'
    if not (out / 'native_response_paired_summary.csv').exists():
        return None, ['paired: SKIPPED (no output)']
    ok, msgs = True, []
    for name in ['native_response_paired_summary.csv', 'target_attainment_paired_summary.csv',
                 'supplementary_principal_confinement_DD.csv', 'paired_results_by_problem.csv']:
        o, m = compare_frames(_read(out / name), _read(EXPECTED / 'paired' / name), f'paired/{name}')
        ok &= o
        msgs.append(m)
    want = json.loads((EXPECTED / 'paired/file_sha256.json').read_text())
    for name, h in want.items():
        same = _sha(out / name) == h
        ok &= same
        msgs.append(f'paired/{name}: file sha256 {"identical" if same else "DIFFERS"}')
    return ok, msgs


def verify_descriptive(out_dir):
    out = Path(out_dir) / 'descriptive'
    if not (out / 'observed_rates_gaps_ranks.csv').exists():
        return None, ['descriptive: SKIPPED (no output)']
    ok, msgs = True, []
    for name in ['observed_rates_gaps_ranks.csv', 'ranks.csv', 'per_problem_rates_gaps_ranks.csv']:
        o, m = compare_frames(_read(out / name), _read(EXPECTED / 'descriptive' / name), f'descriptive/{name}')
        ok &= o
        msgs.append(m)
    curves = _read(out / 'curves.csv')
    sub = _read(EXPECTED / 'descriptive/curves_subset.csv')
    got = curves[curves.iteration.isin(sub.iteration.unique())].reset_index(drop=True)
    o, m = compare_frames(got, sub, 'descriptive/curves.csv (iterations in expected subset)')
    ok &= o
    msgs.append(m)
    a = json.loads((out / 'ordinal_plain_gap_decomposition.json').read_text())
    b = json.loads((EXPECTED / 'descriptive/ordinal_plain_gap_decomposition.json').read_text())
    same = a == b
    ok &= same
    msgs.append(f'descriptive/ordinal_plain_gap_decomposition.json: {"exact" if same else "MISMATCH"}')
    for name, h in json.loads((EXPECTED / 'descriptive/file_sha256.json').read_text()).items():
        same = _sha(out / name) == h
        ok &= same
        msgs.append(f'descriptive/{name}: file sha256 {"identical" if same else "DIFFERS"}')
    return ok, msgs


def verify_fitexports(out_dir):
    out = Path(out_dir) / 'model'
    if not (out / 'default_baseline_contrasts.csv').exists():
        return None, ['fitexports: SKIPPED (no output)']
    ok, msgs = True, []
    want = json.loads((EXPECTED / 'fitexports/file_sha256.json').read_text())
    for name, h in want.items():
        same = _sha(out / name) == h
        ok &= same
        msgs.append(f'model/{name}: file sha256 {"identical" if same else "DIFFERS"}')
    if (out / 'fitted_rates_13_arms.csv').exists():
        got, ref = _read(out / 'fitted_rates_13_arms.csv'), _read(EXPECTED / 'fitexports/fitted_rates_13_arms.csv')
        num = ref.select_dtypes('number').columns
        same_text = all((got[c].astype(str) == ref[c].astype(str)).all() for c in ref.columns if c not in num)
        worst = float((got[num] - ref[num]).abs().max().max()) if list(got.columns) == list(ref.columns) else float('inf')
        o = same_text and worst < 1e-8     # ESS/MCSE columns carry floating-point noise of ~1e-11
        ok &= o
        msgs.append(f'model/fitted_rates_13_arms.csv: {len(ref)} rows, max abs numeric diff {worst:.3g} '
                    f'(tolerance 1e-8) -> {"PASS" if o else "FAIL"}')
    # Tables spanning all 37 fits: exact on every column. The anchor-file hash of the
    # leave-one-reference-out rows is provenance of a file outside the dataset; it is left empty
    # and reported, not compared.
    for name in ALL_FIT_TABLES:
        if not (out / name).exists():
            msgs.append(f'model/{name}: SKIPPED (needs all 37 fits)')
            continue
        got, ref = _read(out / name), _read(EXPECTED / 'fitexports' / name)
        o = list(got.columns) == list(ref.columns) and len(got) == len(ref)
        skipped = 0
        if o:
            for c in ref.columns:
                g, r = got[c], ref[c]
                if c == 'effective_reference_anchor_sha256':
                    skipped = int((g.isna() & r.notna()).sum())
                    g, r = g[g.notna()], r[g.notna()]
                same = (g.isna() == r.isna()).all() and (g[g.notna()].astype(str) == r[r.notna()].astype(str)).all()
                o &= bool(same)
        ok &= o
        note = f'; {skipped} anchor-file hashes not reproduced (provenance only)' if skipped else ''
        msgs.append(f'model/{name}: {len(ref)} rows, {"exact" if o else "DIFFERS"}{note}')
    return ok, msgs


ALL_FIT_TABLES = ['all_37_jobs_14_contrasts.csv', 'sampling_diagnostics.csv', 'prior_grid_summary.csv',
                  'engineering_tolerance_contrasts.csv', 'ordinal_six_reference_omissions.csv']


def run(out_dir):
    results = {}
    for stage, fn in [('targets', verify_targets), ('fits', verify_fits), ('fitexports', verify_fitexports), ('paired', verify_paired),
                      ('descriptive', verify_descriptive)]:
        ok, msgs = fn(out_dir)
        results[stage] = ok
        print(f'[{stage}] ' + {True: 'PASS', False: 'FAIL', None: 'SKIPPED'}[ok])
        for m in msgs:
            print('   ' + m)
    failed = [s for s, ok in results.items() if ok is False]
    print('verify: ' + ('FAIL ' + ','.join(failed) if failed else 'all checked stages PASS'))
    return 0 if not failed else 1
