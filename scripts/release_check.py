#!/usr/bin/env python3
"""Release gate for the hand-in archive of the mixed-var-bo harness.

Instantiates every benchmark the registry names, resolves every optimizer
config on the tree, and checks that every arm the thesis ledgers and the
coverage table cite reaches a module. Prints PASS/FAIL per item and exits
non-zero if any *required* item fails.

Run from the repository root:

    python scripts/release_check.py

Nothing here fits a model or runs an optimisation; it is an import and
construction check only, so it is CPU-only and takes seconds.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

# The 8 ordinal-parameter-count (OPC) engineering problems and the 4
# constructed parameter-categorical (CPC) ones. These 12 are the
# engineering suite the thesis reports; their registry keys are fixed here
# so a rename cannot silently shrink the suite.
OPC8 = [
    "pressure_vessel",
    "reinforced_concrete_beam",
    "compression_spring",
    "speed_reducer_canonical",
    "cantilever_beam",
    "euler_bernoulli",
    "welded_beam_mixed",
    "clutch_brake",
]
CPC4 = [
    "welded_beam_categorical",
    "spring_material",
    "cantilever_section",
    "pressure_vessel_headtype",
]

# --- Arms, in three kinds ------------------------------------------------
#
# (a) CONFIG_ARMS: an arm whose name IS an optimizer config `type:` or a
#     BASELINE_REGISTRY key. These must resolve; a failure is a release
#     blocker. Sourced from the run ledgers and the paper's arm table.
CONFIG_ARMS = [
    "bo_loop",
    "bodi",
    "casmopolitan",
    "gp_tr_mace",
    "gp_tr_mace_nsga2",
    "hebo",
    "hebo_gp_budget",
    "hebo_pr",
    "hebo_tabpfn",
    "hebo_tabpfn_budget",
    "hebo_tabpfn_decl",
    "hebo_tabpfn_undecl",
    "mat52_hed_ga_tr",
    "optuna_tpe",
    "pr",
    "smac",
    "tabpfn_casmo_tr",
    "tabpfn_ga_tr",
    "tabpfn_int_turbo_mace",
    "tabpfn_nsga2_mace",
    "tabpfn_nsga2_mace_warp",
    "tabpfn_regime_mace",
    "turbo",
    "turbo_tabpfn",
    "turbo_tabpfn_aniso",
    "turbo_tabpfn_cei",
]

# (b) ALIASES: a ledger/table label that names an arm in (a) under another
#     name. Glossed in the ledgers themselves.
ALIASES = {
    "gp_hed": "mat52_hed_ga_tr",
    "bodi_gp": "bodi",
    "casmo_gp": "casmopolitan",
    "tpe": "optuna_tpe",
    "rf": "smac",
}

# (c) RUN_LABELS: a wandb/corpus label that is a config PLUS a surrogate
#     choice, an env var or a sweep flag -- never a config of its own. It is
#     correct that these do not resolve to a file, so the check only records
#     the composition. Naming them here stops a later reader mistaking a
#     missing config for a missing method.
RUN_LABELS = {
    "gp": "bo_loop + surrogate.name=gp",
    "tabpfn": "bo_loop + surrogate.name=tabpfn",
    "turbo_gp": "turbo + a GP surrogate",
    "gp_cpu": "bo_loop + surrogate.name=gp, CPU device stamp",
    "tabpfn_cuda": "bo_loop + surrogate.name=tabpfn, CUDA device stamp",
    "tabpfn_c512": "bo_loop + tabpfn, 512-point candidate pool",
    "tabpfn_c2000": "bo_loop + tabpfn, 2000-point candidate pool",
    "bp_gp_2000": "pool-matched B' label: gp at a 2000-point pool",
    "bp_tabpfn_512": "pool-matched B' label: tabpfn at a 512-point pool",
    "bp_turbo_gp_2000": "pool-matched B' label: turbo_gp at a 2000-point pool",
    "bp_turbo_tabpfn_512": "pool-matched B' label: turbo_tabpfn at a 512-point pool",
    "tabpfn_v3_raw": "tabpfn v3, no recalibration",
    "tabpfn_v3_iso": "tabpfn v3 + isotonic recalibration",
    "tabpfn_v3_aci": "tabpfn v3 + adaptive conformal recalibration",
    "tabpfn_v3_oracle": "tabpfn v3 + oracle recalibration",
    "hebo_gp_ei_raw": "hebo + GP + EI, no recalibration",
    "hebo_gp_ei_iso": "hebo + GP + EI + isotonic recalibration",
    "hebo_gp_ei_aci": "hebo + GP + EI + adaptive conformal recalibration",
    "pi_raw": "PI acquisition rung, no recalibration",
    "pi_iso": "PI acquisition rung + isotonic recalibration",
    "pi_aci": "PI acquisition rung + adaptive conformal recalibration",
    "pi_oracle": "PI acquisition rung + oracle recalibration",
    "gp_mixed": "bo_loop + gp, mixed/declared search space",
    "gp_single": "bo_loop + gp, single/undeclared search space",
    "turbo_gp_mixed": "turbo + gp, mixed/declared search space",
}

# (d) MERGE_ALIASES: a corpus label that is not a config because it was never
#     run under that name. The arm ran under its target's config and was
#     renamed by the corpus builder on the way in, so the label is correct in
#     the parquet and correctly absent from configs/. Each entry names the
#     target, the config that reproduces it, and the relabel that mints it.
MERGE_ALIASES = {
    "turbo_gp_ec": (
        "turbo",
        "merge-time alias of turbo_gp: the companion campaign ran as "
        "turbo_gp (optimizer=turbo, +surrogate.label=turbo_gp) on ETH Euler "
        "under W&B projects mvbo-gpfill-s1..s4, and "
        "the corpus build step relabelled it turbo_gp_ec so the "
        "two copies do not collide on one key. 340 runs over 34 cells at the "
        "2026-09-14 corpus head; the 330/33-cell figure in "
        "the gp-fill run ledger predates the T18 ackley_53d "
        "fill. Resolved configs match turbo_gp apart from seed and project."
    ),
}

# (e) KNOWN_UNRESOLVED: named by a ledger as an arm that RAN, with no config
#     and no module anywhere in this repository. Reported, never invented.
KNOWN_UNRESOLVED = {
    "gp_warp_mace_nsga2": (
        "the gp-fill run ledger describes it as a "
        "composition (HEBO input warp + MACE acquisition + NSGA-II, no "
        "trust region) rather than a named config. Not resolvable here."
    ),
    "gp_tr_mace_nsga2_warp": (
        "the gp-fill run ledger lists it as an OPTIONAL third "
        "arm to run only if there was slack. No evidence it landed; no "
        "config on any branch."
    ),
}

# Configs whose `type` is `bo_loop`: the in-house loop, selected by
# `surrogate.name` rather than by a baseline class.
BO_LOOP_TYPE = "bo_loop"

failures: list[str] = []
warnings: list[str] = []


def _hdr(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def _report(ok: bool, name: str, detail: str = "", required: bool = True) -> None:
    tag = "PASS" if ok else ("FAIL" if required else "WARN")
    print(f"  [{tag}] {name}" + (f"  -- {detail}" if detail else ""))
    if not ok:
        (failures if required else warnings).append(f"{name}: {detail}")


def check_benchmarks() -> None:
    _hdr("1. Benchmarks: instantiate every name the registry resolves")
    import mvbo.benchmarks.benchmark_registry as br
    from mvbo.benchmarks import get_benchmark

    sources = br._SOURCE_FACTORIES
    total = ok_count = 0
    for source in sorted(sources):
        names = sorted(sources[source])
        if not names:
            print(f"\n-- source {source!r}: 0 names (optional extra not installed)")
            continue
        print(f"\n-- source {source!r}: {len(names)} names")
        for name in names:
            total += 1
            try:
                prob = get_benchmark(name, source=source)
                space = getattr(prob, "search_space", None)
                dim = getattr(space, "dim", None) or getattr(prob, "dim", "?")
                _report(True, f"{source}/{name}", f"dim={dim}", required=False)
                ok_count += 1
            except Exception as exc:  # noqa: BLE001
                # An optional third-party source (bocode, engibench, hpobench,
                # mcbo) that is not installed is a WARN, not a FAIL: the 12
                # engineering problems are checked separately and are required.
                _report(
                    False,
                    f"{source}/{name}",
                    f"{type(exc).__name__}: {exc}"[:160],
                    required=False,
                )
    print(f"\n  instantiated {ok_count}/{total} registry names")


def check_engineering_12() -> None:
    _hdr("2. The 12 engineering problems (8 OPC + 4 CPC) -- REQUIRED")
    from mvbo.benchmarks import get_benchmark

    for label, group in (("OPC", OPC8), ("CPC", CPC4)):
        print(f"\n-- {label} ({len(group)})")
        for name in group:
            try:
                prob = get_benchmark(name)
                space = getattr(prob, "search_space", None)
                vt = ""
                if space is not None and hasattr(space, "variables"):
                    kinds = [getattr(v, "var_type", "?") for v in space.variables]
                    vt = ",".join(
                        f"{k}x{kinds.count(k)}" for k in sorted(set(kinds))
                    )
                _report(True, name, vt)
            except Exception as exc:  # noqa: BLE001
                _report(False, name, f"{type(exc).__name__}: {exc}"[:200])


def check_optimizer_configs() -> None:
    _hdr("3. Optimizer configs: every yaml resolves to a method or baseline")
    import yaml

    from mvbo.baselines import BASELINE_REGISTRY
    from mvbo.optimizers import METHOD_REGISTRY

    cfg_dir = REPO / "configs" / "optimizer"
    files = sorted(cfg_dir.glob("*.yaml"))
    print(f"  {len(files)} config files under {cfg_dir.relative_to(REPO)}\n")
    seen_types: set[str] = set()
    for f in files:
        try:
            data = yaml.safe_load(f.read_text()) or {}
        except Exception as exc:  # noqa: BLE001
            _report(False, f.name, f"unparseable: {exc}")
            continue
        t = data.get("type")
        if t is None:
            _report(False, f.name, "no `type:` key")
            continue
        seen_types.add(t)
        if t == BO_LOOP_TYPE:
            _report(True, f.name, "type=bo_loop (in-house loop)")
        elif t in METHOD_REGISTRY or t in BASELINE_REGISTRY:
            where = "METHOD_REGISTRY" if t in METHOD_REGISTRY else "BASELINE_REGISTRY"
            _report(True, f.name, f"type={t} -> {where}")
        else:
            _report(False, f.name, f"type={t} resolves to NOTHING")
    print(f"\n  {len(seen_types)} distinct optimizer types across {len(files)} configs")


def check_ledger_arms() -> None:
    _hdr("4. Ledger- and coverage-table-cited arms reach a module -- REQUIRED")
    import yaml

    from mvbo.baselines import BASELINE_REGISTRY
    from mvbo.optimizers import METHOD_REGISTRY

    cfg_types = set()
    for f in (REPO / "configs" / "optimizer").glob("*.yaml"):
        try:
            d = yaml.safe_load(f.read_text()) or {}
        except Exception:  # noqa: BLE001
            continue
        if d.get("type"):
            cfg_types.add(d["type"])

    def resolve(arm: str) -> str | None:
        if arm in BASELINE_REGISTRY:
            cls = BASELINE_REGISTRY[arm]
            return f"{cls.__module__}.{cls.__name__}"
        if arm in METHOD_REGISTRY:
            return "METHOD_REGISTRY"
        if arm in cfg_types:
            return "optimizer config type"
        return None

    print("\n-- (a) config-level arms (must resolve)")
    for arm in CONFIG_ARMS:
        where = resolve(arm)
        _report(bool(where), arm, where or "no config, no registry key")

    print("\n-- (b) aliases (must resolve via their target)")
    for alias, target in sorted(ALIASES.items()):
        where = resolve(target)
        _report(bool(where), f"{alias} -> {target}", where or "target unresolved")

    print("\n-- (c) run labels: config + a flag, correctly NOT a config")
    for label, comp in sorted(RUN_LABELS.items()):
        base = comp.split(" +")[0].split(",")[0].strip()
        base = base.replace("pool-matched B' label: ", "").split(" ")[0]
        ok = resolve(base) is not None or base in {
            "PI", "tabpfn", "hebo", "turbo", "bo_loop", "gp", "turbo_gp",
        }
        _report(ok, label, comp, required=False)

    print("\n-- (d) merge-time aliases: renamed by the corpus builder, not a config")
    for alias, (base, why) in sorted(MERGE_ALIASES.items()):
        where = resolve(base)
        _report(bool(where), alias, f"{why} [{base} -> {where or 'UNRESOLVED'}]")

    print("\n-- (e) ledger-named, UNRESOLVED (reported, not invented)")
    for arm, why in KNOWN_UNRESOLVED.items():
        if resolve(arm):
            _report(True, arm, "now resolves -- update KNOWN_UNRESOLVED")
        else:
            _report(False, arm, why, required=False)


def check_import_routing() -> None:
    _hdr("5. TabPFN import routing (the vendored fork vs the pip package)")
    import os

    opt_out = (
        os.environ.get("MVBO_TABPFN_MODEL_PATH", "") == "v3-default"
        or os.environ.get("MVBO_TABPFN_USE_PIP", "") == "1"
    )
    import mvbo  # noqa: F401  (this is what rewrites sys.path)

    try:
        import tabpfn

        where = getattr(tabpfn, "__file__", "?")
        vendored = str(REPO / "src" / "tabpfn") in where
        ver = getattr(tabpfn, "__version__", "no __version__ (vendored v2 fork)")
        print(f"  opt-out env set : {opt_out}")
        print(f"  tabpfn resolves : {where}")
        print(f"  version         : {ver}")
        print(f"  vendored fork   : {vendored}")
        if opt_out and vendored:
            _report(False, "routing", "opt-out set but the fork still shadows pip")
        elif not opt_out and not vendored:
            _report(
                False, "routing", "no opt-out but pip won; the fork is being bypassed"
            )
        else:
            _report(True, "routing", "as documented in src/mvbo/__init__.py")
    except ImportError as exc:
        _report(False, "tabpfn import", str(exc), required=False)


def main() -> int:
    print("mixed-var-bo release check")
    print(f"repo: {REPO}")
    for fn in (
        check_benchmarks,
        check_engineering_12,
        check_optimizer_configs,
        check_ledger_arms,
        check_import_routing,
    ):
        try:
            fn()
        except Exception:  # noqa: BLE001
            print(f"\n!! {fn.__name__} crashed:")
            traceback.print_exc()
            failures.append(f"{fn.__name__} crashed")

    _hdr("SUMMARY")
    print(f"  required failures : {len(failures)}")
    print(f"  warnings          : {len(warnings)}")
    for f in failures:
        print(f"   FAIL  {f}")
    for w in warnings[:40]:
        print(f"   WARN  {w}")
    if len(warnings) > 40:
        print(f"   ... and {len(warnings) - 40} more warnings")
    print()
    print("RESULT:", "PASS" if not failures else "FAIL")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
