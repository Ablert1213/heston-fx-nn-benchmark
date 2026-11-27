#!/usr/bin/env python3
"""Check core source/model/fixture files and documentation links; write no files."""
from __future__ import annotations
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    required = ['README.md','pyproject.toml','LICENSE','CITATION.cff',
                'scripts/train_surrogate.py','scripts/calibrate_market_panel.py',
                'scripts/run_workflow_comparison.py','scripts/data/prepare_synthetic_dataset.py',
                'scripts/data/prepare_market_eval_panel.py','matlab/europeanPricing.m',
                'matlab/generate_synthetic_dataset_Heston_constraints_logfwd_batched_pa.m',
                'matlab/check_constraints_effect_Lorenzo.m',
                'examples/fixtures/synthetic_dataset_tiny/X.npy',
                'examples/fixtures/synthetic_dataset_tiny/Y.npy',
                'examples/fixtures/synthetic_dataset_tiny/meta.json']
    for model, mapping, dims in [('forward_lhs_200k_2x','param2iv',(5,99)),
                                  ('inverse_tmvn_200k_2x','iv2param',(99,5))]:
        base=ROOT/'artifacts/reference_models'/model/'models'
        required += [str((base/'DNN.pth').relative_to(ROOT)),str((base/'model_meta.json').relative_to(ROOT))]
        meta=json.loads((base/'model_meta.json').read_text())
        if meta['mapping'] != mapping or (meta['input_dim'],meta['output_dim']) != dims:
            raise ValueError(f'Incorrect reference-model metadata: {model}')
    missing = [x for x in required if not (ROOT/x).is_file()]
    for file in [ROOT/'README.md',*(ROOT/'docs').glob('*.md')]:
        for target in re.findall(r'\]\(([^)]+)\)',file.read_text()):
            if '://' not in target and not target.startswith('#') and not (file.parent/target.split('#')[0]).exists():
                missing.append(f'{file.relative_to(ROOT)} -> {target}')
    if missing:
        raise FileNotFoundError('\n'.join(missing))
    print(f'PASS: {len(required)} required files, reference-model metadata and documentation links.')


if __name__ == '__main__': main()
