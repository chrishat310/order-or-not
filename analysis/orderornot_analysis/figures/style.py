"""How a configuration, a problem and a figure are drawn in the paper's figures.

One source of truth for the configuration roster, display names, hues and dash patterns, so a
configuration looks the same in every figure. Hue carries the surrogate family (warm hues for the
TabPFN family, cool hues for GP); the dash pattern carries the search harness and is shared by a
configuration and its opposite-family twin, so two arms that share a hue always differ in pattern.
Thirteen hues cannot all be told apart by colour alone; the dash and, where drawn, direct labels
close the gap.

Figures use DejaVu Sans, embedded as Type 42.
"""
GROUPS = ['ordinal', 'bbob', 'cat_plain_eng', 'catcontrol6']
GROUP_LABELS = ['Ordinal engineering (8)', 'Ordinal synthetic (15)',
                'Categorical engineering (4)', 'Categorical synthetic (6)']

ARMS = ['gp', 'tabpfn', 'turbo_gp', 'turbo_tabpfn_c2000', 'hebo_gp', 'hebo_tabpfn',
        'hebo_gp_ei', 'gp_tr_mace', 'gp_tr_mace_nsga2', 'tabpfn_int_turbo_mace',
        'tabpfn_nsga2_mace', 'hebo_gp_budget', 'hebo_tabpfn_budget']

# Display names: model first, then machinery; "TR" for trust region; the plain pair unqualified.
# `hebo_gp_ei` is the native warped-GP branch, not the external HEBO package, hence "Warped GP".
DISPLAY = {
    'gp': 'GP', 'tabpfn': 'TabPFN',
    'turbo_gp': 'GP-TR', 'turbo_tabpfn_c2000': 'TabPFN-TR',
    'hebo_gp': 'HEBO-GP', 'hebo_tabpfn': 'HEBO-TabPFN',
    'hebo_gp_budget': 'HEBO-GP (25 gen)', 'hebo_tabpfn_budget': 'HEBO-TabPFN (25 gen)',
    'hebo_gp_ei': 'Warped GP',
    'gp_tr_mace': 'GP-TR-MACE (Sobol)', 'gp_tr_mace_nsga2': 'GP-TR-MACE (NSGA-II)',
    'tabpfn_int_turbo_mace': 'TabPFN-TR-MACE (Sobol)',
    'tabpfn_nsga2_mace': 'TabPFN-TR-MACE (NSGA-II)',
}

# Dash pattern by role (the search harness).
ROLE_DASH = {'hebo': '-', 'budget': (0, (5, 2)), 'plain': (0, (4, 1.4)),
             'tr': (0, (6, 1.3, 1, 1.3)), 'mace_sobol': (0, (3, 1.2, 1, 1.2)),
             'mace_nsga2': (0, (1.4, 1.3)), 'warp_ei': (0, (9, 3))}
ARM_ROLE = {
    'hebo_gp': 'hebo', 'hebo_tabpfn': 'hebo',
    'hebo_gp_budget': 'budget', 'hebo_tabpfn_budget': 'budget',
    'gp': 'plain', 'tabpfn': 'plain',
    'turbo_gp': 'tr', 'turbo_tabpfn_c2000': 'tr',
    'hebo_gp_ei': 'warp_ei',
    'gp_tr_mace': 'mace_sobol', 'tabpfn_int_turbo_mace': 'mace_sobol',
    'gp_tr_mace_nsga2': 'mace_nsga2', 'tabpfn_nsga2_mace': 'mace_nsga2',
}
# The four HEBO configurations are drawn solid; the two budget variants and the HEBO pair are the
# heaviest strokes in the attainment curves.
LEAD = {'hebo_gp', 'hebo_gp_budget', 'hebo_tabpfn', 'hebo_tabpfn_budget'}

HUE = {
    'hebo_gp': '#1F4E9C', 'hebo_tabpfn': '#D62728',
    'gp': '#5c951b', 'tabpfn': '#a01214',
    'gp_tr_mace': '#bc80bd', 'tabpfn_int_turbo_mace': '#a55194',
    'hebo_gp_budget': '#1f601a', 'hebo_tabpfn_budget': '#aa8e33',
    'turbo_gp': '#6b6ecf', 'turbo_tabpfn_c2000': '#f0027f',
    'gp_tr_mace_nsga2': '#5f378b', 'tabpfn_nsga2_mace': '#823901',
    'hebo_gp_ei': '#1f78b4',
}
assert sorted(HUE) == sorted(ARMS) == sorted(ARM_ROLE) == sorted(DISPLAY)
assert len(set(HUE.values())) == len(ARMS), 'every configuration needs its own colour'


def colors(arms=None):
    return [HUE[a] for a in (arms or ARMS)]


def styles(arms=None):
    return [ROLE_DASH[ARM_ROLE[a]] for a in (arms or ARMS)]


def names(arms=None):
    return [DISPLAY[a] for a in (arms or ARMS)]


def line_widths(arms=None):
    return [1.95 if a in LEAD else 1.0 for a in (arms or ARMS)]


def check_unique(arms=None):
    arms = arms or ARMS
    pairs = {(c, str(s)) for c, s in zip(colors(arms), styles(arms))}
    assert len(pairs) == len(arms), 'hue + dash must be unique per configuration'


check_unique()

# Problem labels used on the per-problem panels.
PROBLEM_LABELS = {
    'cantilever_beam': 'Stepped cantilever', 'clutch_brake': 'Multiple-disc clutch brake',
    'compression_spring': 'Compression spring', 'euler_bernoulli': 'Euler-Bernoulli beam',
    'pressure_vessel': 'Pressure vessel', 'reinforced_concrete_beam': 'Reinforced concrete beam',
    'speed_reducer_canonical': 'Speed reducer', 'welded_beam_mixed': 'Welded beam (mixed)',
    'welded_beam_categorical': 'Welded material', 'pressure_vessel_headtype': 'Pressure head',
    'cantilever_section': 'Cantilever section', 'spring_material': 'Spring material',
    'branin_lvgp': 'Branin-LVGP', 'goldstein_lvgp': 'Goldstein-LVGP',
    'cocabo_func2c': 'CoCaBO Func2C', 'cocabo_func3c': 'CoCaBO Func3C',
    'mixed_ackley': 'Mixed Ackley', 'hartmann6_categorical': 'Hartmann-6 categorical',
}


def problem_label(cell):
    if cell == 'hartmann_cat':
        return 'Hartmann-6 categorical'
    if cell in PROBLEM_LABELS:
        return PROBLEM_LABELS[cell]
    if cell.startswith('bbob_'):
        return 'BBOB ' + cell.replace('bbob_', '').replace('_10d', ' (D=10)')
    return cell.replace('_', ' ')


# rcParams, one set per figure family (each was a separate script with its own settings).
_FONT = {'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'ps.fonttype': 42}
RC_MAIN = {**_FONT, 'font.size': 8.5, 'axes.labelsize': 8.5, 'axes.titlesize': 9, 'xtick.labelsize': 8,
           'ytick.labelsize': 8, 'axes.linewidth': .6, 'axes.spines.top': False, 'axes.spines.right': False}
RC_CONNECTORS = {**_FONT, 'font.size': 8.5}
RC_WIDER_FIELD = {**_FONT, 'font.size': 9.5, 'axes.titlesize': 9.5, 'axes.labelsize': 9.5,
                  'axes.spines.top': False, 'axes.spines.right': False}
RC_SCHEMATIC = {**_FONT, 'font.size': 8.5}
