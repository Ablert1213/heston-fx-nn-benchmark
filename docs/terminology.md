# Terminology

## Synthetic splits

Within this package, `train`, `validation`, and `test` refer to splits of the
synthetic dataset used to train surrogate models.

## Market evaluation

Real-data workflow assessment is described as `market evaluation`, not as a
synthetic test split. These files contain real-style market panels arranged in
the format required by the calibration and evaluation workflows.

## Development-year market panel

When a real or real-style market panel is used to compare candidate surrogates
or workflows during development, this package refers to it as a
`development-year market panel`.

## Out-of-time market evaluation

When a later reserved market period is used for the final workflow comparison,
this package refers to it as `out-of-time market evaluation`.
