# Package coverage

| Component | Included | Boundary |
| --- | --- | --- |
| Forward/inverse training, normalisers, losses, residual networks | Python training app and support modules | Full accepted datasets and all training seeds are not shipped |
| Five calibration workflows and numerical scoring | Calibration CLI, MATLAB pricer, IV helper, batch calibrator | MATLAB/toolboxes/engine and external market inputs required |
| Uniform/LHS/Sobol/TMVN, historical generation guard, price filter | MATLAB generator and checker | Tiny fixture defaults; supply 2023 files for research domains |
| Synthetic CSV-to-NPY preparation | prepare_synthetic_dataset.py | Strict full-grid policy; not byte-identical historic preprocessing |
| Market CSV preparation | prepare_market_eval_panel.py | Requires already cleaned decimal IV/rate data; no Bloomberg downloader |
| LHS-EC/ES candidate intervals | Named bound overrides and quickstart recipes | Expanded forward weights and all robustness seeds are not shipped |
| Selected LHS-C forward and TMVN-C inverse | State dictionaries, architecture/normalisation metadata and source-run labels | These are selected individual models, not seed averages |
| Historical compact summaries | artifacts/paper_results | Selected original summaries, not all tables; retain original provenance |
| Price fixtures and normalisation regression | matlab/tests | Discrete tests, not a proof for all Heston states |
| Higher/negative-moment audit | check_fourier_moments.py | Diagnostic only; known historical failures documented |
| Bootstrap, annual RR/BF, Jacobian SVD, seed/sampler audits and every manuscript figure | Not automated in this source bundle | Outside scope; core method outputs can be analysed independently |

With the same cleaned market inputs, the two public models can rerun the main
calibration comparisons without the original training folders. Generation and
training recipes are included for users rebuilding the models. Exact values
still depend on data, sample selection, seeds and software; historical runtime
is hardware-dependent. A complete archive of every analysis and figure is not
required to use these methods.
