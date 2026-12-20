"""Forest figures of the fitted attainment contrasts: plain TabPFN vs GP, and the HEBO comparisons."""
import matplotlib.pyplot as plt

from . import style as S
from ._common import save


def _setup(ax, limits, ticks):
    ax.set_xlim(*limits)
    ax.set_xticks(ticks)
    ax.axvline(0, color='#777777', lw=.8, zorder=0)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0, pad=6)


def _draw(ax, rows):
    for i, r in enumerate(rows):
        color = 'black' if i in (0, 2) else '#8A939B'
        ax.errorbar(r['mean'], 3 - i, xerr=[[r['mean'] - r.lower_95], [r.upper_95 - r['mean']]], fmt='o', ms=5,
                    color=color, elinewidth=1.7, capsize=3, capthick=1.1)
    ax.set_yticks([3, 2, 1, 0], S.GROUP_LABELS)
    ax.set_ylim(-.55, 3.55)


def _contrasts(df, key):
    return [df[(df.group == g) & (df.contrast == key)].iloc[0] for g in S.GROUPS]


def plain_comparison(inp, out_dir):
    df = inp.baseline_contrasts()
    with plt.rc_context(S.RC_MAIN):
        fig, ax = plt.subplots(figsize=(6.7, 2.45))
        fig.subplots_adjust(left=.34, right=.97, bottom=.25, top=.82)
        _setup(ax, (-.17, .37), [-.1, 0, .1, .2, .3])
        _draw(ax, _contrasts(df, 'plain_PFN_minus_GP'))
        ax.set_xlabel('Target-attainment probability difference: TabPFN - GP', labelpad=7, color='black')
        ax.set_title('Positive favors TabPFN', pad=10, color='black', fontweight='bold')
        return save(fig, out_dir, 'fig_plain_comparison_fixed13_20261020')


def search_comparison(inp, out_dir):
    df = inp.baseline_contrasts()
    keys = ['HEBO_PFN_minus_plain_PFN', 'HEBO_GP_minus_plain_GP', 'HEBO_PFN_minus_GP']
    titles = ['HEBO-TabPFN\nminus plain TabPFN', 'HEBO-GP\nminus plain GP', 'HEBO-TabPFN\nminus HEBO-GP']
    with plt.rc_context(S.RC_MAIN):
        fig, axs = plt.subplots(1, 3, figsize=(7.2, 3), sharey=True)
        fig.subplots_adjust(left=.28, right=.985, bottom=.23, top=.74, wspace=.22)
        for i, (ax, key, title) in enumerate(zip(axs, keys, titles)):
            _setup(ax, (-.56, .72), [-.5, 0, .5])
            _draw(ax, _contrasts(df, key))
            ax.set_title(chr(97 + i) + ') ' + title, fontsize=8.2, pad=13, fontweight='bold')
            ax.tick_params(axis='y', labelleft=i == 0)
        fig.text(.62, .955, 'Positive favors the first named configuration', ha='center', va='top', fontsize=9)
        fig.text(.61, .035, 'Difference in target-attainment probability', ha='center', va='bottom', fontsize=9)
        return save(fig, out_dir, 'fig_search_comparison_fixed13_20261020')
