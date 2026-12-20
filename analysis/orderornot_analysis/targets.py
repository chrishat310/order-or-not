"""Fixed targets, success counts and the fit-job list.

``anchors_from``, ``successes`` and ``design`` are ported verbatim from the paper's
frozen analysis; ``build_plan`` reproduces the job list of the frozen input preparation.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def read_csv(path):
    return pd.read_csv(path, float_precision='round_trip')


# --- verbatim logic -----------------------------------------------------------------

def design(success, arms, cells):
    aidx = {a: i for i, a in enumerate(arms)}
    cidx = {c: i for i, c in enumerate(cells)}
    d = success.groupby(['arm', 'cell']).success.agg(['sum', 'count']).reset_index()
    d['arm_idx'] = d.arm.map(aidx)
    d['cell_idx'] = d.cell.map(cidx)
    d['k'] = d['sum'].astype(int)
    d['n'] = d['count'].astype(int)
    return d[['arm', 'cell', 'arm_idx', 'cell_idx', 'k', 'n']]


def successes(runs, anchors, tau):
    s = runs.merge(anchors[['cell', 'seed', 'L', 'U']], on=['cell', 'seed'], validate='many_to_one')
    s['success'] = (s.final_score <= s.L + tau * (s.U - s.L)).astype(int)
    return s[['arm', 'cell', 'seed', 'success']]


def anchors_from(runs):
    return runs.groupby(['cell', 'seed']).final_score.min().rename('L').to_frame().join(
        runs.groupby(['cell', 'seed']).first_score.max().rename('U')).reset_index()


def fingerprint(d, arms, cells):
    return hashlib.sha256(
        json.dumps([arms, cells], separators=(',', ':')).encode()
        + d[['arm_idx', 'cell_idx', 'k', 'n']].to_numpy(dtype=np.int64).tobytes()
    ).hexdigest()


# --- data loading -------------------------------------------------------------------

def load_group(data_dir, group):
    """Return (runs, anchors, arms, cells) for one group, validating the staged inputs."""
    data_dir = Path(data_dir)
    arms, cells = C.GROUP_ARMS[group], C.GROUP_CELLS[group]
    problems = pd.read_csv(data_dir / 'problems.csv')
    assert problems[problems.group == group].problem.tolist() == cells, f'problem order mismatch: {group}'
    runs = read_csv(data_dir / 'runs' / f'{group}.csv')
    anchors = read_csv(data_dir / 'targets' / f'{group}_six_reference_anchors.csv')
    assert set(runs.arm) == set(arms) and len(runs) == len(arms) * len(cells) * C.SEEDS_PER_PROBLEM
    assert runs.complete_200.all()
    assert set(map(tuple, runs[['arm', 'cell', 'seed']].to_numpy())) == {
        (a, c, s) for a in arms for c in cells for s in range(C.SEEDS_PER_PROBLEM)}
    return runs, anchors, arms, cells


def group_designs(data_dir, group):
    """All count designs of one group: {design_id: (design_frame, anchors_frame)}."""
    runs, anchors, arms, cells = load_group(data_dir, group)
    out = {'baseline': (design(successes(runs, anchors, C.PRIMARY_TAU), arms, cells), anchors)}
    if group in C.TAU_GROUPS:
        for tau in C.TAUS:
            out[f'tau{C.tag(tau)}'] = (design(successes(runs, anchors, tau), arms, cells), anchors)
    if group == C.OMISSION_GROUP:
        for arm in C.REFERENCE_ARMS:
            oa = anchors_from(runs[runs.arm.isin([a for a in C.REFERENCE_ARMS if a != arm])])
            assert (oa.U > oa.L).all()
            out[f'omit_{arm}'] = (design(successes(runs, oa, C.PRIMARY_TAU), arms, cells), oa)
    return out


# --- job list -----------------------------------------------------------------------

def build_plan(data_dir):
    """Build the fit-job list exactly as the frozen input preparation did.

    Returns (jobs, designs, omissions). ``jobs`` is the ordered list of sampling jobs
    (baseline, prior grid, tolerance sweep per group in GROUPS order, then the unique
    changed reference-omission designs). ``designs`` maps (group, design_id) to the
    count frame; ``omissions`` lists the six reference-omission cases and which job
    each reuses.
    """
    jobs, designs, omissions = [], {}, []
    for group in C.GROUPS:
        arms, cells = C.GROUP_ARMS[group], C.GROUP_CELLS[group]
        gd = group_designs(data_dir, group)
        for did, (d, _) in gd.items():
            designs[(group, did)] = d
        base_d = gd['baseline'][0]

        def job(name, kind, a, s, tau, did, omitted=None):
            d = designs[(group, did)]
            return {'name': name, 'group': group, 'kind': kind, 'alpha_sd': a, 'sigma_scale': s,
                    'tau': tau, 'design_id': did, 'omitted_reference': omitted,
                    'arms': arms, 'cells': cells, 'design_fingerprint': fingerprint(d, arms, cells)}

        jobs.append(job(f'{group}_thirteen_baseline', 'baseline', C.DEFAULT_ALPHA_SD,
                        C.DEFAULT_SIGMA_SCALE, C.PRIMARY_TAU, 'baseline'))
        grid = C.PRIOR_GRID_FULL if group in C.FULL_GRID_GROUPS else C.PRIOR_GRID_CORNERS
        for a, s in grid:
            if (a, s) == (C.DEFAULT_ALPHA_SD, C.DEFAULT_SIGMA_SCALE):
                continue
            jobs.append(job(f'{group}_thirteen_prior_alpha{C.tag(a)}_sigma{C.tag(s)}', 'prior', a, s,
                            C.PRIMARY_TAU, 'baseline'))
        if group in C.TAU_GROUPS:
            for tau in C.TAUS:
                if tau == C.PRIMARY_TAU:
                    # the tau=1% design must equal the baseline count design
                    assert gd[f'tau{C.tag(tau)}'][0].equals(base_d)
                    continue
                td = gd[f'tau{C.tag(tau)}'][0]
                assert td.drop(columns='k').equals(base_d.drop(columns='k'))
                jobs.append(job(f'{group}_thirteen_tau{C.tag(tau)}', 'tolerance', C.DEFAULT_ALPHA_SD,
                                C.DEFAULT_SIGMA_SCALE, tau, f'tau{C.tag(tau)}'))
        if group == C.OMISSION_GROUP:
            base_fp = fingerprint(base_d, arms, cells)
            for arm in C.REFERENCE_ARMS:
                od = designs[(group, f'omit_{arm}')]
                fp = fingerprint(od, arms, cells)
                omissions.append({'omitted_reference': arm, 'design_id': f'omit_{arm}', 'fingerprint': fp,
                                  'same_design_as_baseline': fp == base_fp,
                                  'changed_binomial_rows': int((od.k.to_numpy() != base_d.k.to_numpy()).sum()),
                                  'changed_success_count_net': int(od.k.sum() - base_d.k.sum())})
    seen = {}
    for o in omissions:
        if o['same_design_as_baseline']:
            o['reuse_job'] = 'ordinal_thirteen_baseline'
            continue
        if o['fingerprint'] in seen:
            o['reuse_job'] = seen[o['fingerprint']]
            continue
        name = 'ordinal_thirteen_anchoromit_' + o['omitted_reference']
        seen[o['fingerprint']] = name
        o['fit_job'] = name
        a, s, did = C.DEFAULT_ALPHA_SD, C.DEFAULT_SIGMA_SCALE, o['design_id']
        d = designs[('ordinal', did)]
        jobs.append({'name': name, 'group': 'ordinal', 'kind': 'anchor', 'alpha_sd': a, 'sigma_scale': s,
                     'tau': C.PRIMARY_TAU, 'design_id': did, 'omitted_reference': o['omitted_reference'],
                     'arms': C.GROUP_ARMS['ordinal'], 'cells': C.GROUP_CELLS['ordinal'],
                     'design_fingerprint': fingerprint(d, C.GROUP_ARMS['ordinal'], C.GROUP_CELLS['ordinal'])})
    return jobs, designs, omissions


def designs_long(designs):
    """Long table (design_id, group, arm, cell, k, n) of every design."""
    rows = []
    for (group, did), d in designs.items():
        t = d[['arm', 'cell', 'k', 'n']].copy()
        t.insert(0, 'group', group)
        t.insert(0, 'design_id', did)
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def write_targets(data_dir, out_dir):
    """CLI ``targets``: write designs, the job list and the omission plan."""
    out = Path(out_dir) / 'targets'
    out.mkdir(parents=True, exist_ok=True)
    jobs, designs, omissions = build_plan(data_dir)
    designs_long(designs).to_csv(out / 'designs.csv', index=False)
    plan = [{k: v for k, v in j.items() if k not in ('arms', 'cells')} for j in jobs]
    (out / 'fit_plan.json').write_text(json.dumps({'jobs': plan, 'reference_omissions': omissions}, indent=2) + '\n')
    print(f'targets: {len(designs)} designs, {len(jobs)} sampling jobs -> {out}')
    return jobs, designs, omissions
