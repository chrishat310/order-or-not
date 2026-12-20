# Statistical analysis of the paper. Requires the `analysis` extra (pip install -e ".[analysis]")
# and the derived dataset (DATA_DIR). Outputs go to OUT_DIR.
PYTHON   ?= python
DATA_DIR ?= ../order-or-not-data
OUT_DIR  ?= analysis_out
RUN = PYTHONPATH=analysis $(PYTHON) -m orderornot_analysis

.PHONY: targets fits fit fitexports paired descriptive figures figcheck verify
targets:
	$(RUN) targets --data-dir $(DATA_DIR) --out-dir $(OUT_DIR)
# all 37 sampling jobs; or: make fit JOBS=ordinal_thirteen_baseline
fits:
	$(RUN) fit --data-dir $(DATA_DIR) --out-dir $(OUT_DIR)
fit:
	$(RUN) fit --data-dir $(DATA_DIR) --out-dir $(OUT_DIR) --jobs $(JOBS) $(if $(SAVE_DRAWS),--save-draws,)
paired:
	$(RUN) paired --data-dir $(DATA_DIR) --out-dir $(OUT_DIR)
descriptive:
	$(RUN) descriptive --data-dir $(DATA_DIR) --out-dir $(OUT_DIR)
fitexports:
	$(RUN) fitexports --data-dir $(DATA_DIR) --out-dir $(OUT_DIR)
# figures: needs `descriptive` and `fitexports` (the four baseline fits; `make fit JOBS=... SAVE_DRAWS=1` is optional)
# e.g. make figures ONLY=fig_two_regimes_iso,fig_success_fixed13_20261020
figures:
	$(RUN) figures --data-dir $(DATA_DIR) --out-dir $(OUT_DIR) $(if $(ONLY),--only $(ONLY),)
# compare rendered figures with reference PDFs (not in the repository): make figcheck REFERENCE_DIR=path/to/pdfs
figcheck:
	$(RUN) figcheck --data-dir $(DATA_DIR) --out-dir $(OUT_DIR) --reference-dir $(REFERENCE_DIR) $(if $(ONLY),--only $(ONLY),)
verify:
	$(RUN) verify --data-dir $(DATA_DIR) --out-dir $(OUT_DIR)
