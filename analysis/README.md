# Statistical analysis

Reproduces the statistics printed in the paper from the derived run data: fixed targets and
success counts, the 37 hierarchical Binomial fits (14 declared contrasts each), the paired
native-response and attainment summaries, and the descriptive curves, gaps and ranks.
The code is a port of the paper's frozen analysis; the frozen reference values it is checked
against are in `analysis/expected/` (extracted from the original outputs by script).

## Inputs

The derived dataset (released separately) is read from `DATA_DIR` (default `../order-or-not-data`):

| file | content |
|---|---|
| `runs/<group>.csv` | per run: `arm, cell, seed, first_score, final_score, logged_rows, complete_200` (13 arms, seeds 0-9) |
| `targets/<group>_six_reference_anchors.csv` | fixed per problem-seed targets `L`, `U` from the six reference configurations |
| `trajectories.parquet` | `group, arm, cell, seed, iteration, score` (incumbent native response per iteration) |
| `problems.csv`, `configurations.csv` | the 33 problems; the 13 arms with display names and optimizer config files |

Groups: `ordinal` (8 problems), `bbob` (15), `cat_plain_eng` (4), `catcontrol6` (6): 33 problems x 10 seeds x 13 arms = 4,290 runs.
Target attainment: a run attains the target when its final response is at most `L + tau (U - L)`, with `tau = 0.01` as primary.

## Install and run

```bash
pip install -e ".[analysis]"            # numpyro, jax[cpu], pandas, pyarrow, scipy, matplotlib (pinned)
make targets      DATA_DIR=../order-or-not-data   # count designs + the 37-job fit plan  -> analysis_out/targets
make fit JOBS=ordinal_thirteen_baseline           # one or more fit jobs (comma separated); ~30-60 s each
make fits                                         # all 37 sampling jobs (SAVE_DRAWS=1 on `make fit` stores the draws)
make paired                                       # paired summaries (50,000 draws per scheme)
make descriptive                                  # curves, per-problem curves, gaps, ranks (50,000 bootstrap draws)
make fitexports                                   # tables from the saved fits (needs the four baseline fits; see Figures)
make figures                                      # the paper's figures -> analysis_out/figures (ONLY=name1,name2 optional)
make figcheck REFERENCE_DIR=path/to/pdfs          # pixel comparison with reference PDFs (not in the repository)
make verify                                       # compare every existing output with analysis/expected
```

Equivalent without make: `PYTHONPATH=analysis python -m orderornot_analysis <command> --data-dir DIR --out-dir DIR [--jobs a,b] [--save-draws]`.

## Modules (`analysis/orderornot_analysis/`)

- `config.py`: groups, arm/problem orders (these fix `arm_idx` and the design fingerprint), the 14 contrasts, taus, prior grid, seeds, retry schedule and convergence gates.
- `targets.py`: `anchors_from`, `successes`, `design` and the job list (baseline, prior grid, tolerance sweep, ordinal reference-omission designs deduplicated by fingerprint).
- `model.py`: NumPyro model, NUTS with the retry schedule and gates, contrasts, diagnostics, posterior predictive check.
- `paired.py`, `descriptive.py`: the resampling summaries.
- `fitexports.py`: tables from the saved fits (`default_baseline_contrasts.csv`, `fitted_rates_13_arms.csv`; with all 37 fits also `all_37_jobs_14_contrasts.csv`, `sampling_diagnostics.csv`, `prior_grid_summary.csv`, `engineering_tolerance_contrasts.csv`, `ordinal_six_reference_omissions.csv`).
- `figures/`: one module per figure family plus `style.py` (roster, names, hues, dashes, rcParams); `figcheck.py`: rasterised comparison.
- `verify.py`: comparison with `analysis/expected`.

## What `verify` checks

- targets: `k, n` of every arm x problem block for the baseline, each tolerance and each omission design, and the design fingerprint of each fit job: exact.
- paired and descriptive: exact equality with the frozen tables (values and, where stored, whole-file SHA-256).
- fits: for every regenerated job, the 14 contrast means and 95% interval ends must be within 0.005 (absolute); the differences are printed. Fits are re-sampled from scratch, so differences reflect only Monte Carlo and library-version effects.

## Settings

Seeds: fits 20260724 (NUTS key and posterior predictive check), paired 20260724 (fresh generator per scheme/scope/contrast), descriptive 20261012 (`SeedSequence.spawn` in group order). Four sequential chains, target acceptance 0.95, retry schedule (warmup, draws) = (1500, 1500), (2500, 2000), (4000, 3000); gates: rank-normalized folded split R-hat < 1.01, no divergences, no tree-depth saturation, energy BFMI > 0.3.

## Figures

Needs the analysis outputs of `descriptive` and `fitexports`. For `fitexports`, run the four baseline fits first
(`make fit JOBS=ordinal_thirteen_baseline,bbob_thirteen_baseline,cat_plain_eng_thirteen_baseline,catcontrol6_thirteen_baseline SAVE_DRAWS=1`;
`SAVE_DRAWS=1` is only needed for `fitted_rates_13_arms.csv`, not for the figures). Output: `<OUT_DIR>/figures/<name>.pdf`.

| paper figure (PDF name) | command | input |
|---|---|---|
| main: `fig_two_regimes_iso` | `make figures ONLY=fig_two_regimes_iso` | none (schematic on synthetic surfaces) |
| main: `fig_plain_comparison_fixed13_20261020`, `fig_search_comparison_fixed13_20261020` | `make figures` | `model/default_baseline_contrasts.csv` |
| main: `fig_success_fixed13_20261020` | `make figures` | `descriptive/curves.csv` |
| main: `fig_rank_full_penalized_v5` | `make figures` | `DATA_DIR/fullfield/full_method_values_v4.json` |
| appendix: `fig_success_fullfield_20261107` | `make figures` | `descriptive/curves.csv` (reconstructed, see below) |
| appendix: `fig_convergence_{ordinal_engineering,ordinal_synthetic_a,ordinal_synthetic_b,categorical_engineering,categorical_synthetic}_fixed13_20261020` | `make figures` | `descriptive/per_problem_curves.csv` |
| appendix: `fig_rank_fixed13_connectors_stacked` | `make figures` | `descriptive/ranks.csv` |

Environment of the figures: matplotlib 3.10.9 (the version in the PDF producer field of the paper's figures), DejaVu Sans, Type 42 fonts.
Check: `make figcheck REFERENCE_DIR=<dir with the paper's PDFs>` rasterises both at 150 dpi and reports page size, maximum and mean absolute
pixel difference and fraction of differing pixels per figure (`figures/figcheck.csv`; `--sidebyside-dir` writes comparison PNGs).

Result of that check against the paper's PDFs: 11 of the 12 figures are pixel-identical (maximum difference 0). `fig_success_fullfield_20261107` is not
(page size equal; 1.2% of pixels differ, all in the legend block; the plotting area is identical).

Notes and limits:

- `fig_success_fullfield_20261107`: the paper's PDF was not produced by any script found among the sources; the copy that the figure script of the
  eight 13-configuration figures left beside them is an earlier palette version and differs from the paper's (41% of pixels). The renderer here is
  reconstructed: it draws all 13 configurations with the attainment-curve code, with page height and axes margins fitted to the paper's PDF and
  legend font size and handle length fitted by search. The legend block does not match exactly.
- `fig_rank_full_penalized_v5` shows an eight-method field from an earlier, wider run corpus with its own targets (not recomputed here). Its categorical-controls panel drops Ackley-53d, as in the rest of the paper, by averaging the stored per-problem ranks over the six remaining problems. `fig_rank_full_penalized_review_v4` renders the earlier seven-problem version and matches it pixel for pixel; it is kept only as a check of this code.
  Its categorical-controls panel lists seven problems (`catcontrol7`); the dataset's categorical synthetic group has six. The figure is drawn from
  the staged summary as it is (`fullfield/README.md` in the dataset lists what was removed from its metadata).
- Tied average ranks in that figure are placed in reverse roster order (an explicit tie-break that reproduces the paper's figure under any numpy version). The fits need the pinned numpy 1.26.4; the figures only need matplotlib, numpy, pandas (and pymupdf for `figcheck`).

## Not included

- `fig_rank_fixed13_20261020` (bar version of the rank figure; not used in the paper) and the review PNG companions of the figures.
- The script that produced the paper's version of `fig_success_fullfield_20261107` (see Figures); the figure is reconstructed.
- `fit_reference_metadata.json` and the leave-one-reference-out anchor-file hashes of the original export (they hold private file paths).
- Cross-checks of the paired outputs against earlier six-configuration analyses and the separate common-count audit (they need data outside this dataset).
- Re-use of any earlier posterior: every fit samples afresh.
