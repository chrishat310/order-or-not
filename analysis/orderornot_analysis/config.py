"""Fixed settings of the paper's statistical analysis (ported from the paper's frozen analysis).

Orders matter: arm order fixes ``arm_idx`` and the design fingerprint, cell order
fixes ``cell_idx``. They are frozen here exactly as in the original group specifications.
"""

GROUPS = ['ordinal', 'bbob', 'cat_plain_eng', 'catcontrol6']

GROUP_LABELS = {
    'ordinal': 'Ordinal engineering (8)',
    'bbob': 'Ordinal synthetic (15)',
    'cat_plain_eng': 'Categorical engineering (4)',
    'catcontrol6': 'Categorical synthetic (6)',
}

# Arm order used for the likelihood (identical in all four groups).
_ARM_ORDER = [
    'gp', 'gp_tr_mace', 'gp_tr_mace_nsga2', 'hebo_gp', 'hebo_gp_budget', 'hebo_gp_ei',
    'hebo_tabpfn', 'hebo_tabpfn_budget', 'tabpfn', 'tabpfn_int_turbo_mace',
    'tabpfn_nsga2_mace', 'turbo_gp', 'turbo_tabpfn_c2000',
]
GROUP_ARMS = {g: list(_ARM_ORDER) for g in GROUPS}

# Problem (cell) order per group, as in the original group specifications.
GROUP_CELLS = {
    'ordinal': ['cantilever_beam', 'clutch_brake', 'compression_spring', 'euler_bernoulli',
                'pressure_vessel', 'reinforced_concrete_beam', 'speed_reducer_canonical',
                'welded_beam_mixed'],
    'bbob': ['bbob_f10_10d', 'bbob_f12_10d', 'bbob_f13_10d', 'bbob_f15_10d', 'bbob_f16_10d',
             'bbob_f19_10d', 'bbob_f1_10d', 'bbob_f20_10d', 'bbob_f21_10d', 'bbob_f23_10d',
             'bbob_f24_10d', 'bbob_f2_10d', 'bbob_f3_10d', 'bbob_f6_10d', 'bbob_f8_10d'],
    'cat_plain_eng': ['cantilever_section', 'pressure_vessel_headtype', 'spring_material',
                      'welded_beam_categorical'],
    'catcontrol6': ['branin_lvgp', 'goldstein_lvgp', 'cocabo_func2c', 'cocabo_func3c',
                    'hartmann_cat', 'mixed_ackley'],
}

# Descriptive-analysis arm order (the paper's presentation order) and display names.
DESCRIPTIVE_ARMS = [
    'gp', 'tabpfn', 'turbo_gp', 'turbo_tabpfn_c2000', 'hebo_gp', 'hebo_tabpfn',
    'hebo_gp_ei', 'gp_tr_mace', 'gp_tr_mace_nsga2', 'tabpfn_int_turbo_mace',
    'tabpfn_nsga2_mace', 'hebo_gp_budget', 'hebo_tabpfn_budget',
]
DISPLAY_NAMES = [
    'GP', 'TabPFN', 'TR-GP', 'TR-TabPFN (2,000)', 'HEBO-GP', 'HEBO-TabPFN',
    'GP + input warp', 'TR-GP + MACE', 'TR-GP + MACE + NSGA-II',
    'TabPFN int-TR + MACE', 'TabPFN int-TR + MACE + NSGA-II',
    'HEBO-GP budget', 'HEBO-TabPFN budget',
]

# The six principal systems that define the fixed targets (L, U).
REFERENCE_ARMS = ['gp', 'tabpfn', 'turbo_gp', 'turbo_tabpfn_c2000', 'hebo_gp', 'hebo_tabpfn']

# The 14 declared contrasts: name -> (first arm, second arm); effect = first - second.
PAIRS = {
    'plain_PFN_minus_GP': ('tabpfn', 'gp'),
    'confined_PFN_minus_GP': ('turbo_tabpfn_c2000', 'turbo_gp'),
    'PFN_confinement': ('turbo_tabpfn_c2000', 'tabpfn'),
    'GP_confinement': ('turbo_gp', 'gp'),
    'HEBO_PFN_minus_GP': ('hebo_tabpfn', 'hebo_gp'),
    'HEBO_PFN_minus_plain_PFN': ('hebo_tabpfn', 'tabpfn'),
    'HEBO_GP_minus_plain_GP': ('hebo_gp', 'gp'),
    'gp_input_warp': ('hebo_gp_ei', 'gp'),
    'gp_TR_acquisition': ('gp_tr_mace', 'turbo_gp'),
    'gp_TR_candidate_search': ('gp_tr_mace_nsga2', 'gp_tr_mace'),
    'HEBO_GP_budget': ('hebo_gp_budget', 'hebo_gp'),
    'HEBO_PFN_budget': ('hebo_tabpfn_budget', 'hebo_tabpfn'),
    'PFN_candidate_search': ('tabpfn_nsga2_mace', 'tabpfn_int_turbo_mace'),
    'external_HEBO_bundle': ('hebo_gp', 'hebo_gp_ei'),
}
CORE_CONTRASTS = list(PAIRS)[:7]

# Target tolerances (fraction of U - L above L); 0.01 is the primary one.
TAUS = [.001, .005, .01, .02, .05]
PRIMARY_TAU = .01

# Default prior scales and the sensitivity grid.
DEFAULT_ALPHA_SD = 5.
DEFAULT_SIGMA_SCALE = 1.5
PRIOR_GRID_FULL = [(a, s) for a in [2.5, 5., 10.] for s in [.75, 1.5, 3.]]
PRIOR_GRID_CORNERS = [(2.5, .75), (10., 3.)]
FULL_GRID_GROUPS = ['ordinal', 'cat_plain_eng']   # also the groups with a tolerance sweep
TAU_GROUPS = ['ordinal', 'cat_plain_eng']
OMISSION_GROUP = 'ordinal'

# Seeds and resampling sizes.
SEED_FIT = 20260724          # NUTS, posterior predictive check
SEED_PAIRED = 20260724       # paired resampling
SEED_DESCRIPTIVE = 20261012  # curve bootstrap (SeedSequence, spawned in GROUPS order)
PAIRED_DRAWS = 50000
DESCRIPTIVE_DRAWS = 50000
SEEDS_PER_PROBLEM = 10
ITERATIONS = 200

# NUTS configuration and retry schedule: (warmup, retained draws per chain).
CHAINS = 4
TARGET_ACCEPT = .95
RETRY_SCHEDULE = [(1500, 1500), (2500, 2000), (4000, 3000)]
MAX_STEPS_SATURATED = 1023   # num_steps >= this means tree depth 10 was saturated

# Convergence gates.
GATES = {
    'max_rank_folded_split_rhat': 1.01,
    'divergences': 0,
    'tree_depth_saturations': 0,
    'min_energy_bfmi': .3,
    'contrasts_per_fit': 14,
}

# Tolerance of `verify` for fit contrasts (absolute, probability scale).
FIT_VERIFY_TOLERANCE = .005


def tag(x):
    """Number tag used in job names, e.g. 2.5 -> '2p5', 10.0 -> '10p0'."""
    return str(float(x)).replace('.', 'p')
