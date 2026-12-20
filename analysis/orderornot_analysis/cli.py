"""Command line: python -m orderornot_analysis targets|fit|fitexports|paired|descriptive|figures|figcheck|verify."""
import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(prog='orderornot_analysis', description=__doc__)
    p.add_argument('command', choices=['targets', 'fit', 'fitexports', 'paired', 'descriptive', 'figures', 'figcheck', 'verify'])
    p.add_argument('--data-dir', default='../order-or-not-data', help='released derived dataset')
    p.add_argument('--out-dir', default='analysis_out', help='where outputs are written')
    p.add_argument('--jobs', default=None, help='comma-separated fit job names (default: all)')
    p.add_argument('--save-draws', action='store_true', help='also store posterior draws (fit only)')
    p.add_argument('--only', default=None, help='comma-separated figure names (figures / figcheck)')
    p.add_argument('--reference-dir', default=None, help='directory of reference figure PDFs (figcheck)')
    p.add_argument('--sidebyside-dir', default=None, help='write side-by-side PNGs of differing figures here (figcheck)')
    a = p.parse_args(argv)

    if a.command == 'targets':
        from .targets import write_targets
        write_targets(a.data_dir, a.out_dir)
    elif a.command == 'fit':
        from .targets import build_plan
        from .model import run_fit  # imports jax/numpyro lazily
        jobs, designs, _ = build_plan(a.data_dir)
        if a.jobs:
            names = a.jobs.split(',')
            unknown = set(names) - {j['name'] for j in jobs}
            if unknown:
                sys.exit(f'unknown job(s): {sorted(unknown)}')
            jobs = [j for j in jobs if j['name'] in names]
        for j in jobs:
            out = Path(a.out_dir) / 'fits' / j['name']
            out.mkdir(parents=True, exist_ok=True)
            print(json.dumps({'starting': j['name'], 'alpha_sd': j['alpha_sd'], 'sigma_scale': j['sigma_scale'],
                              'tau': j['tau']}), flush=True)
            result = run_fit(j, designs[(j['group'], j['design_id'])], out if a.save_draws else None)
            (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
            print(json.dumps({'finished': j['name'], 'rank_Rhat': result['max_rank_folded_split_Rhat'],
                              'fit_seconds': result['fit_elapsed_seconds']}), flush=True)
    elif a.command == 'fitexports':
        from . import fitexports
        fitexports.run(a.data_dir, a.out_dir)
    elif a.command == 'figures':
        from . import figures
        figures.run(a.data_dir, a.out_dir, a.only.split(',') if a.only else None)
    elif a.command == 'figcheck':
        if not a.reference_dir:
            sys.exit('figcheck needs --reference-dir')
        from . import figcheck
        rows = figcheck.run(a.out_dir, a.reference_dir, a.sidebyside_dir, a.only.split(',') if a.only else None)
        sys.exit(1 if any(r['status'] != 'ok' for r in rows) else 0)
    elif a.command == 'paired':
        from . import paired
        paired.run(a.data_dir, a.out_dir)
    elif a.command == 'descriptive':
        from . import descriptive
        descriptive.run(a.data_dir, a.out_dir)
    elif a.command == 'verify':
        from . import verify
        sys.exit(verify.run(a.out_dir))


if __name__ == '__main__':
    main()
