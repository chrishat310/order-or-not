"""Rank diagrams: the 13-configuration connector figure and the wider eight-method field."""
import matplotlib.pyplot as plt
import numpy as np

from . import style as S
from ._common import save

TITLES = S.GROUP_LABELS


def connectors_stacked(inp, out_dir):
    """Average target-attainment ranks of the 13 configurations, one connector diagram per group."""
    ranks = inp.ranks()
    assert len(ranks) == 52 and (ranks.rank_field_size == 13).all()
    arms = S.ARMS
    values = {g: dict(zip(ranks[ranks.group == g].arm, ranks[ranks.group == g].mean_problem_attainment_rank))
              for g in S.GROUPS}
    assert all(set(v) == set(arms) for v in values.values())
    palette = dict(zip(arms, S.colors()))
    dashes = dict(zip(arms, S.styles()))
    labels = dict(zip(arms, S.names()))
    with plt.rc_context(S.RC_CONNECTORS):
        fig, axes = plt.subplots(4, 1, figsize=(6.9, 7.8))
        fig.subplots_adjust(left=.02, right=.98, top=.922, bottom=.038, hspace=.30)
        text_boxes = []
        for j, (g, title) in enumerate(zip(S.GROUPS, TITLES)):
            ax = axes.flat[j]
            order = sorted(arms, key=lambda a: (values[g][a], arms.index(a)))
            # Label gutters lie outside the rank axis (beyond rank 13 and rank 1), so no label
            # runs across another connector's vertical drop.
            ax.set_xlim(20.5, -7.5)
            ax.set_ylim(-2.00, .35)
            ax.axis('off')
            ax.plot([1, 13], [0, 0], color='black', lw=.9)
            for k in range(1, 14):
                ax.plot([k, k], [0, .045], color='black', lw=.8)
                ax.text(k, .075, str(k), ha='center', va='bottom', fontsize=8)
            left, right = order[len(order) // 2:][::-1], order[:len(order) // 2]
            for side, items in [('left', left), ('right', right)]:
                endpoint = 13.5 if side == 'left' else .5
                for i, arm in enumerate(items):
                    y = -.24 - .27 * i
                    rank = values[g][arm]
                    line, = ax.plot([rank, rank, endpoint], [0, y, y], color=palette[arm], lw=1.25, ls=dashes[arm],
                                    solid_capstyle='butt')
                    assert list(line.get_xdata())[:2] == [rank, rank]
                    label = ax.text(endpoint, y, labels[arm], ha='right' if side == 'left' else 'left', va='bottom',
                                    fontsize=7.4, fontweight='bold', linespacing=1.05, color=palette[arm],
                                    bbox=dict(facecolor='white', edgecolor='none', pad=.35))
                    text_boxes.append((g, arm, label))
            ax.set_title(f'({chr(97 + j)}) {title}', fontweight='bold', fontsize=9, pad=7)
        fig.suptitle('Average target-attainment ranks - best on the right', fontsize=11, y=.993)
        fig.text(.5, .010, 'Descriptive ranks; no significance test is encoded', ha='center', fontsize=8)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [(g, arm, t.get_window_extent(renderer)) for g, arm, t in text_boxes]
        overlaps = [[g, arm, g2, arm2] for i, (g, arm, b) in enumerate(boxes) for g2, arm2, b2 in boxes[i + 1:]
                    if b.overlaps(b2)]
        outside = [[g, arm] for g, arm, b in boxes
                   if b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.width or b.y1 > fig.bbox.height]
        assert not overlaps, overlaps
        assert not outside, outside
        return save(fig, out_dir, 'fig_rank_fixed13_connectors_stacked')


# ---- the wider eight-method field --------------------------------------------------------

WIDER_TITLES = ['Ordinal engineering', 'Ordinal controls', 'Categorical engineering', 'Categorical controls']
# The paper excludes Ackley-53d from the categorical controls (6 problems, not 7). Panel ranks are
# the mean of the stored per-problem ranks over the retained problems. Targets are set per
# problem and seed, so the excluded problem does not change the other problems' ranks. Two
# configurations (rf, tpe) that lacked only Ackley-53d runs become eligible target references on
# the six problems; recomputing the targets with them, on the earlier run corpus, gives the same
# per-problem ranks (checked when this figure was rebuilt; that corpus is not part of the dataset).
PAPER_EXCLUDED_PROBLEMS = ('ackley_53d',)
# Methods outside the 13-configuration field: published baselines on the ordinal panels
# (GP-round, MVRSM) and the categorical panels (CoCaBO, LVGP). MVRSM is grey: it has neither a
# GP nor a TabPFN surrogate underneath.
EXTERNAL_LABELS = {'gp_round': 'GP-round', 'mvrsm': 'MVRSM', 'cocabo_gp': 'CoCaBO', 'lvgp': 'LVGP'}
EXTERNAL_COLORS = {'gp_round': '#167e5f', 'mvrsm': '#4d4d4d', 'cocabo_gp': '#7f3b08', 'lvgp': '#5f378b'}
EXTERNAL_STYLES = {'gp_round': (0, (1, 1.6)), 'mvrsm': (0, (9, 3)), 'cocabo_gp': (0, (1, 1.6)),
                   'lvgp': (0, (9, 3))}


def wider_field(inp, out_dir, exclude=PAPER_EXCLUDED_PROBLEMS, stem='fig_rank_full_penalized_v5'):
    """Average ranks of eight methods per panel, from the staged full-field summary (earlier corpus).

    ``exclude`` lists problems dropped before averaging the per-problem ranks; ``exclude=()``
    reproduces the earlier seven-problem version of the figure.
    """
    summary = inp.full_field_values()
    for d in summary['panels'].values():
        percell = d['final_percell_ranks']
        problems = [c for c in percell[d['roster'][0]] if c not in exclude]
        d['n_problems'] = len(problems)
        d['ranks'] = {arm: float(np.mean([percell[arm][c] for c in problems])) for arm in d['roster']}
    assert len(summary['panels']) == 4 and summary['tau'] == .01
    colors = {a: c for a, c in zip(S.ARMS, S.colors())}
    colors.update(EXTERNAL_COLORS)
    styles = dict(zip(S.ARMS, S.styles()))
    styles.update(EXTERNAL_STYLES)
    labels = {a: S.DISPLAY[a] for a in S.ARMS}
    labels.update(EXTERNAL_LABELS)
    for key, d in summary['panels'].items():
        cols = [colors[a] for a in d['roster']]
        assert len(set(cols)) == len(cols), f'{key}: two methods share a colour'
    with plt.rc_context(S.RC_WIDER_FIELD):
        fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.2))
        for j, (key, data) in enumerate(summary['panels'].items()):
            roster = data['roster']
            values = np.asarray([data['ranks'][arm] for arm in roster], dtype=float)
            # Equal average ranks are placed in reverse roster order. This is the order in the
            # paper's figure (originally produced by an unstable argsort under numpy 2.x) and
            # makes the result independent of the numpy version.
            order = [roster[i] for i in sorted(range(len(roster)), key=lambda i: (values[i], -i))]
            ax = axes.flat[j]
            ax.set_xlim(len(roster) + 1.0, 0)
            ax.set_ylim(-1.30 - (.22 if len(roster) > 8 else 0), .37)
            ax.axis('off')
            ax.plot([1, len(roster)], [0, 0], color='black', lw=.9)
            for k in range(1, len(roster) + 1):
                ax.plot([k, k], [0, .045], color='black', lw=.8)
                ax.text(k, .075, str(k), ha='center', va='bottom', fontsize=9.5)
            left = order[len(order) // 2:][::-1]
            right = order[:len(order) // 2]
            for side, items in [('left', left), ('right', right)]:
                endpoint = len(roster) + .85 if side == 'left' else .15
                for i, arm in enumerate(items):
                    y = -.25 - .25 * i
                    val = data['ranks'][arm]
                    ax.plot([val, val, endpoint], [0, y, y], color=colors[arm], linestyle=styles[arm], lw=1.2)
                    ax.text(endpoint, y, labels[arm], ha='left' if side == 'left' else 'right', va='bottom',
                            fontsize=9.5, fontweight='bold', color=colors[arm],
                            bbox=dict(facecolor='white', edgecolor='none', pad=.3))
            ax.set_title(f"({chr(97 + j)}) {WIDER_TITLES[j]} ({data['n_problems']})", loc='center', fontweight='bold', color='black',
                         fontsize=10)
        fig.set_size_inches(8.0, 4.3 if all(len(d['roster']) <= 8 for d in summary['panels'].values()) else 4.7)
        fig.subplots_adjust(left=.02, right=.98, top=.82, bottom=.08, wspace=.20, hspace=.45)
        fig.suptitle('Average target-attainment ranks — best on the right', fontsize=11, color='black', y=.985)
        fig.text(.5, .01, 'Descriptive ranks · no significance test is encoded', ha='center', fontsize=9)
        return save(fig, out_dir, stem)
