# order-or-not

Code for **"Order or Not: TabPFN in Mixed-Variable Bayesian Optimization for
Engineering Design"** (Christophe Hatterer, Rosen Ting-Ying Yu, Faez Ahmed, 2026).

> **Status: pre-release.** This repository holds the benchmark suite and the
> Bayesian-optimization harness. The analysis scripts that regenerate the
> paper's tables and figures, the configuration table and the link to the
> archived run records are still being added. The arXiv identifier and the
> dataset DOI will appear here once assigned.

## What is here

- `src/mvbo/benchmarks/`: the benchmark suite (ordinal and categorical
  engineering problems, synthetic mixed-integer and categorical controls) and
  the registry.
- `src/mvbo/surrogates/`: GP and frozen TabPFN surrogates.
- `src/mvbo/acquisitions/`, `src/mvbo/baselines/`, `src/mvbo/optimizers/`:
  acquisition functions, search-side baselines (HEBO, TuRBO, SMAC, TPE, MCBO
  and others) and the BO loop.
- `configs/`: Hydra configuration (`default.yaml`, one file per optimizer
  configuration under `configs/optimizer/`).
- `scripts/run_experiment.py`: the single entry point.
- `scripts/release_check.py`: an import and registry check that needs no GPU
  and no TabPFN weights.
- `tests/`: unit tests.
- `analysis/`: the paper's statistical analysis (targets, the hierarchical
  Binomial fits and their contrasts, paired summaries, attainment curves,
  gaps and ranks), checked against the frozen reference values in
  `analysis/expected/`. See `analysis/README.md`. Figure rendering is not
  included yet.

## Install

Python 3.12. From a fresh virtual environment, at the repository root:

```
pip install -e '.[engineering,baselines]'
```

MCBO installs from git rather than PyPI; see `pyproject.toml`.
`requirements-lock.txt` records the environment the paper's runs used
(`tabpfn==8.0.8`).

The paper's wider-field comparison (its Figure 5) also includes LVGP (Zhang et al., 2020, https://doi.org/10.1080/00401706.2019.1638834) and CoCaBO (Ru et al., 2020, https://arxiv.org/abs/1906.08878). The dataset holds the summary results behind that figure (success curves, per-problem rates and ranks), not their individual runs, and their implementations are not in this repository. They are available from the original authors: LVGP-Bayes at https://github.com/syerramilli/lvgp-bayes (its licence does not allow redistribution) and CoCaBO at https://github.com/rubinxin/CoCaBO_code (MIT licence).

### TabPFN weights are not redistributed

Obtain the TabPFN weights from Prior Labs and accept the Prior Labs License
yourself. Every GP, HEBO, SMAC, TPE, TuRBO and MCBO configuration runs
without them; the TabPFN configurations need them and, in practice, a GPU.

## Run one problem and seed

The budget used in the paper is 20 initial points and 200 iterations.

```
python scripts/run_experiment.py --config-name default optimizer=gp benchmark.name=pressure_vessel bo.seed=0 bo.n_init=20 bo.n_iterations=200
```

Logging to Weights & Biases is off by default. To turn it on, pass
`logging.use_wandb=true logging.wandb_entity=<your-entity>`.

## Check the tree and run the tests

```
python scripts/release_check.py
PYTHONPATH="$PWD/src" python -m pytest -q tests/
```

The `PYTHONPATH` prefix makes sure the tests import this checkout's `mvbo`
rather than another installed copy.

## Vendored third-party code

| Path | What | Licence |
|---|---|---|
| `src/tabpfn/` | Prior Labs TabPFN fork carrying the bar-distribution EI hook | Prior Labs License (Apache-2.0 with an attribution provision), `src/tabpfn/LICENSE` |

This repository's own code is licensed under Apache-2.0 (`LICENSE`). `NOTICE`
carries the Prior Labs attribution.

## Citation

See `CITATION.cff`.
