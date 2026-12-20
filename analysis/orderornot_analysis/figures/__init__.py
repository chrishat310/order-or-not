"""Figure renderers of the paper. ``run(data_dir, out_dir, only)`` writes PDFs to ``<out_dir>/figures``.

Every figure is drawn from tables produced by the analysis steps (``descriptive``, ``fitexports``)
or from the released dataset; none re-computes a statistic. See ``REGISTRY`` for the figure names.
"""
from . import curves, forest, ranks, schematic
from ._common import Inputs

# name (= output stem) -> (renderer, where it is used in the paper)
REGISTRY = {
    'fig_two_regimes_iso': (schematic.two_regimes, 'main'),
    'fig_plain_comparison_fixed13_20261020': (forest.plain_comparison, 'main'),
    'fig_search_comparison_fixed13_20261020': (forest.search_comparison, 'main'),
    'fig_success_fixed13_20261020': (curves.success, 'main'),
    'fig_rank_full_penalized_v5': (ranks.wider_field, 'main'),
    # earlier version with Ackley-53d (7 categorical controls), kept to check the code against it
    'fig_rank_full_penalized_review_v4': (lambda inp, out: ranks.wider_field(
        inp, out, exclude=(), stem='fig_rank_full_penalized_review_v4'), 'superseded'),
    'fig_success_fullfield_20261107': (curves.success_fullfield, 'appendix'),
    'fig_rank_fixed13_connectors_stacked': (ranks.connectors_stacked, 'appendix'),
}
for _stem, _fn in curves.convergence_functions().items():
    REGISTRY[_stem] = (_fn, 'appendix')


def run(data_dir, out_dir, only=None):
    names = list(REGISTRY) if not only else only
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        raise SystemExit(f'unknown figure(s): {unknown}; available: {list(REGISTRY)}')
    inp = Inputs(data_dir, out_dir)
    paths = []
    for name in names:
        path = REGISTRY[name][0](inp, out_dir)
        print(f'figure: {path}', flush=True)
        paths.append(path)
    return paths
