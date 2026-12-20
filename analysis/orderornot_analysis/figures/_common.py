"""Shared plumbing of the figure renderers: backend, input loading, saving."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def require(path, hint):
    path = Path(path)
    if not path.exists():
        sys.exit(f'missing input {path}: {hint}')
    return path


class Inputs:
    """Lazy loader of the tables the figures are drawn from (all inside ``out_dir``/``data_dir``)."""

    def __init__(self, data_dir, out_dir):
        self.data_dir, self.out_dir = Path(data_dir), Path(out_dir)

    def curves(self):
        return read(require(self.out_dir / 'descriptive/curves.csv', 'run the `descriptive` step first'))

    def per_problem_curves(self):
        return read(require(self.out_dir / 'descriptive/per_problem_curves.csv', 'run the `descriptive` step first'))

    def ranks(self):
        return read(require(self.out_dir / 'descriptive/ranks.csv', 'run the `descriptive` step first'))

    def baseline_contrasts(self):
        return read(require(self.out_dir / 'model/default_baseline_contrasts.csv',
                            'run the four baseline fits, then the `fitexports` step'))

    def full_field_values(self):
        import json
        return json.loads(require(self.data_dir / 'fullfield/full_method_values_v4.json',
                                  'the released dataset includes fullfield/').read_text(encoding='utf-8'))


def save(fig, out_dir, stem):
    """Draw and write ``<out_dir>/figures/<stem>.pdf``; returns the path."""
    path = Path(out_dir) / 'figures' / f'{stem}.pdf'
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    fig.savefig(path, facecolor='white')
    plt.close(fig)
    return path
