"""Attainment curves with bootstrap bands and the per-problem convergence panels."""
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from . import style as S
from ._common import save

ARMS = S.ARMS
COLORS, STYLES, NAMES, LW = S.colors(), S.styles(), S.names(), S.line_widths()

# Configurations left out of the main-text attainment figure (the full field is in the appendix).
SKIP_SUCCESS = {'turbo_tabpfn_c2000', 'gp_tr_mace_nsga2', 'tabpfn_nsga2_mace', 'hebo_gp_ei', 'turbo_gp'}


def _legend(fig, y, ncol, fs, cols, stys, nams, lws, handlelength=2.2, columnspacing=1.1, handletextpad=.5,
            labelspacing=.5):
    return fig.legend([Line2D([], [], color=c, ls=s, lw=max(1.4, w)) for c, s, w in zip(cols, stys, lws)], nams,
                      loc='upper center', bbox_to_anchor=(.5, y), ncol=ncol, frameon=False, fontsize=fs,
                      handlelength=handlelength, columnspacing=columnspacing, handletextpad=handletextpad,
                      labelspacing=labelspacing)


def _attainment(inp, out_dir, stem, arms, ncol, height=5.6, top=.845, alpha=.045, bottom=.085, hspace=.30, legend_y=.985, legend_kw=None):
    curves = inp.curves()
    assert len(curves) == 10400
    idx = [ARMS.index(a) for a in arms]
    cols, stys, nams, lws = ([x[i] for i in idx] for x in (COLORS, STYLES, NAMES, LW))
    with plt.rc_context(S.RC_MAIN):
        fig, axs = plt.subplots(2, 2, figsize=(7.2, height), sharex=True, sharey=True)
        fig.subplots_adjust(left=.09, right=.985, bottom=bottom, top=top, wspace=.2, hspace=hspace)
        for ax, g, title in zip(axs.flat, S.GROUPS, S.GROUP_LABELS):
            for a, c, s, w in zip(arms, cols, stys, lws):
                d = curves[(curves.group == g) & (curves.arm == a)].sort_values('iteration')
                assert len(d) == 200
                ax.step(d.iteration, 100 * d.attainment, where='post', color=c, ls=s, lw=w)
                ax.fill_between(d.iteration, 100 * d.bootstrap_lower_95, 100 * d.bootstrap_upper_95, step='post',
                                color=c, alpha=alpha, lw=0)
            ax.set_title(title, fontweight='bold')
            ax.set_xlim(1, 200)
            ax.set_ylim(0, 102)
            ax.set_xticks([1, 50, 100, 150, 200])
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.grid(alpha=.17)
            ax.set_xlabel('BO iteration')
            if ax in axs[:, 0]:
                ax.set_ylabel('Target attainment (%)')
        _legend(fig, legend_y, ncol, (legend_kw or {}).pop('fs', 7.4), cols, stys, nams, lws, **(legend_kw or {}))
        return save(fig, out_dir, stem)


def success(inp, out_dir):
    arms = [a for a in ARMS if a not in SKIP_SUCCESS]
    return _attainment(inp, out_dir, 'fig_success_fixed13_20261020', arms, 4)


def success_fullfield(inp, out_dir):
    """All 13 configurations. RECONSTRUCTED: the script that produced the paper's version was not found.

    Layout (page 7.2 x 6.0 in, axes margins) and legend settings were fitted so the axes area matches the
    paper's PDF pixel for pixel; the legend block still differs slightly (see analysis/README.md).
    """
    return _attainment(inp, out_dir, 'fig_success_fullfield_20261107', ARMS, 4, height=6.0, top=.775,
                        legend_kw=dict(fs=7.0, handlelength=1.6))


# (group, first, last+1, output stem)
CONVERGENCE_PANELS = [
    ('ordinal', 0, 8, 'fig_convergence_ordinal_engineering_fixed13_20261020'),
    ('bbob', 0, 8, 'fig_convergence_ordinal_synthetic_a_fixed13_20261020'),
    ('bbob', 8, 15, 'fig_convergence_ordinal_synthetic_b_fixed13_20261020'),
    ('cat_plain_eng', 0, 4, 'fig_convergence_categorical_engineering_fixed13_20261020'),
    ('catcontrol6', 0, 6, 'fig_convergence_categorical_synthetic_fixed13_20261020'),
]


def _cells(group, start, stop):
    from .. import config as C
    cells = list(C.GROUP_CELLS[group])
    if group == 'bbob':
        cells = sorted(cells, key=lambda x: int(x.split('_f')[1].split('_')[0]))
    return cells[start:stop]


def _convergence(inp, out_dir, group, start, stop, stem):
    per = inp.per_problem_curves()
    assert len(per) == 85800 and per.cell.nunique() == 33
    cells = _cells(group, start, stop)
    nr = math.ceil(len(cells) / 2)
    height = 1.34 * nr + 1.35
    with plt.rc_context(S.RC_MAIN):
        fig, axs = plt.subplots(nr, 2, figsize=(6.8, height), squeeze=False)
        fig.subplots_adjust(left=.13, right=.975, bottom=.43 / height, top=1 - 1.2 / height, wspace=.3, hspace=.5)
        for ci, cell in enumerate(cells):
            ax = axs.flat[ci]
            vals = []
            for arm, c, s, w in zip(ARMS, COLORS, STYLES, LW):
                d = per[(per.group == group) & (per.cell == cell) & (per.arm == arm)].sort_values('iteration')
                assert len(d) == 200
                v = d.mean_normalized_gap.to_numpy()
                assert np.isfinite(v).all() and np.all(np.diff(v) <= 1e-10)
                vals.append(v)
                ax.step(d.iteration, v, where='post', c=c, ls=s, lw=w * 0.92)
            vals = np.asarray(vals)
            lo, hi = float(vals.min()), float(vals.max())
            bottom = min(0, lo) - max(.001, .04 * abs(lo))
            top = hi * 1.12 + .001
            ax.set_yscale('symlog', linthresh=.01, linscale=.7, base=10)
            ax.set_ylim(bottom, top)
            ax.set_xlim(1, 200)
            ax.set_xticks([1, 50, 100, 150, 200])
            ax.axhline(0, color='#888888', lw=.5)
            if bottom <= .01 <= top:
                ax.axhline(.01, color='#777777', lw=.6, ls=(0, (4, 3)), zorder=1)
            ax.grid(axis='y', color='#D6D1C6', alpha=.65, lw=.5)
            ax.set_axisbelow(True)
            ax.set_title(f'({chr(97 + ci)}) ' + S.problem_label(cell), loc='left', fontsize=8.4, pad=5)
            if ci % 2 == 0:
                ax.set_ylabel('Mean response gap', fontsize=8)
            if ci // 2 == nr - 1:
                ax.set_xlabel('BO iteration', fontsize=8)
            ax.tick_params(labelsize=7.2)
            ax.minorticks_off()
        for i in range(len(cells), nr * 2):
            axs.flat[i].set_visible(False)
        _legend(fig, .995, 3, 6.9, COLORS, STYLES, NAMES, LW)
        return save(fig, out_dir, stem)


def convergence_functions():
    """{stem: render function} of the five convergence figures."""
    def make(g, a, b, stem):
        return lambda inp, out_dir: _convergence(inp, out_dir, g, a, b, stem)
    return {stem: make(g, a, b, stem) for g, a, b, stem in CONVERGENCE_PANELS}
