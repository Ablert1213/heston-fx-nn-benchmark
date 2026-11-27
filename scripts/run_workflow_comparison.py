#!/usr/bin/env python3
"""Run the five calibration methods on the same supplied market-evaluation files.

This uses existing trained models. It never generates data or trains networks.
Use --dry_run to print commands without starting MATLAB or optimisation.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MODES = ['matlab_no', 'iv2_seed_no', 'surrogate_no', 'iv2_seed_surrogate_no', 'direct_iv2param']


def build_commands(args: argparse.Namespace, destination: Path) -> list[list[str]]:
    commands = []
    for mode in MODES:
        command = [sys.executable, str(ROOT/'scripts/calibrate_market_panel.py'), '--mode', mode,
                   '--market_eval_input_csv', str(args.market_eval_input_csv),
                   '--market_eval_output_csv', str(args.market_eval_output_csv),
                   '--matlab_dir', str(ROOT/'matlab'), '--output_root', str(destination),
                   '--rho_upper', str(args.rho_upper), '--v0_lower_factor', str(args.v0_lower_factor),
                   '--parameter_guard_margin', str(args.parameter_guard_margin)]
        if mode in {'surrogate_no', 'iv2_seed_surrogate_no'}:
            command += ['--param2iv_run_dir', str(args.forward_model)]
        if mode in {'iv2_seed_no', 'iv2_seed_surrogate_no', 'direct_iv2param'}:
            command += ['--iv2param_run_dir', str(args.inverse_model)]
        if args.limit is not None:
            command += ['--limit', str(args.limit)]
        commands.append(command)
    return commands


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--market_eval_input_csv', required=True, type=Path)
    parser.add_argument('--market_eval_output_csv', required=True, type=Path)
    parser.add_argument('--forward_model', type=Path, default=ROOT/'artifacts/reference_models/forward_lhs_200k_2x')
    parser.add_argument('--inverse_model', type=Path, default=ROOT/'artifacts/reference_models/inverse_tmvn_200k_2x')
    parser.add_argument('--output_root', type=Path, default=ROOT/'runs')
    parser.add_argument('--rho_upper', type=float, default=0.99)
    parser.add_argument('--v0_lower_factor', type=float, default=0.5)
    parser.add_argument('--parameter_guard_margin', type=float, default=0.0)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive.')
    if not math.isfinite(args.rho_upper) or not -0.99 < args.rho_upper <= 0.99:
        parser.error('--rho_upper must be greater than -0.99 and at most 0.99.')
    if not math.isfinite(args.v0_lower_factor) or not 0 < args.v0_lower_factor < 2:
        parser.error('--v0_lower_factor must be finite and strictly between 0 and 2.')
    if not math.isfinite(args.parameter_guard_margin) or args.parameter_guard_margin < 0:
        parser.error('--parameter_guard_margin must be finite and nonnegative.')
    # Resolve against the caller's directory before subprocesses switch to ROOT.
    for name in ('market_eval_input_csv', 'market_eval_output_csv', 'forward_model', 'inverse_model'):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if not args.dry_run:
        for name in ('market_eval_input_csv', 'market_eval_output_csv'):
            if not getattr(args, name).is_file():
                parser.error(f'--{name} does not name an existing file: {getattr(args, name)}')
        for name in ('forward_model', 'inverse_model'):
            model_dir = getattr(args, name)/'models'
            if not all((model_dir/file).is_file() for file in ('DNN.pth', 'model_meta.json')):
                parser.error(f'--{name} must contain models/DNN.pth and models/model_meta.json.')
    destination = args.output_root.expanduser().resolve()/datetime.now().strftime('comparison_%Y%m%d_%H%M%S_%f')
    commands = build_commands(args, destination)
    if args.dry_run:
        print(json.dumps({'commands': commands}, indent=2))
        return
    destination.mkdir(parents=True, exist_ok=False)
    manifest = destination/'commands.json'
    manifest.write_text(json.dumps({'commands': commands}, indent=2)+'\n')
    for mode, command in zip(MODES, commands):
        print(f'Running {mode}', flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    print(f'Five-workflow results and command manifest: {destination}')


if __name__ == '__main__':
    main()
