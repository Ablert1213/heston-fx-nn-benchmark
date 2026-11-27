# Numerical conventions and unresolved limitations

## Fixed model and quotation coordinates

The forward network maps five Heston parameters to 99 IVs; the inverse maps IVs
to parameters. Neither takes spot, rates or strikes as extra inputs. The model
surface uses 9 maturities and 11 signed quote labels. For market calibration,
strikes are calculated once from the observed IVs and held fixed throughout
parameter optimisation and final numerical scoring. Synthetic generation instead
iterates IV -> strike -> Heston price -> Black IV with damping 0.5, stopping at
relative damped change <1e-4 or 50 iterations. Finishing the routine does not by
itself certify strike/IV consistency: the iteration cap and invalid-IV fallbacks
can stop without a true fixed point.

Non-ATM quotes use non-premium-adjusted spot delta below 1Y and forward delta
from 1Y. ATM uses the delta-neutral-straddle strike K/F=exp(0.5*IV_ATM^2*T), not
K=F. These are implemented conventions, not independently verified metadata for
every Bloomberg export. Standard synthetic generation uses spot=1 and zero rates.
Thus delta labels match market labels, but reconstructed strikes need not match.

Legacy CSV `DomesticInterestRate` and MATLAB first-rate argument contain the
EUR/base yield; `ForeignInterestRate` and the second argument contain USD/terms
yield. For spot in USD per EUR the code uses F=S*exp((USD-EUR)*T). Mathematical
domestic currency is USD and foreign currency is EUR. Do not reverse rates based
on the old column labels. Raw option values are USD per unit EUR notional; no
transaction-level premium settlement or notional amount is recorded.

CSV IVs and rates are decimals and maturity is in years. The historical cleaner
maps month tenors to months/12 and year tenors to years, rather than constructing
actual dated expiry/delivery schedules. It does not establish expiry times,
holiday calendars or fixing sources. Rate columns used by pricing are continuous
yields. Historical preprocessing outside this package combined a daily-compounded
USD discount-factor formula with a simple-to-continuous USD rate conversion.
That inconsistency and the original provider rate definitions remain unresolved;
their effect on the historical results has not been quantified. This release does
not silently modify proprietary rates or regenerate benchmark calibrations.

## Price-space acceptance

With `ConstraintFilter=true`, acceptance uses `all_pass_price` only, with price
tolerance 1e-5: positivity, call/put vertical-spread bounds, butterfly convexity,
moving-grid calendar consistency and a Dupire sign proxy. The builder supplies
separate call/put slices; the checker orders them by strike. Non-finite Dupire
ratios are omitted by the historical checker. Additional IV diagnostics are
non-binding for generator acceptance. Disabling price filtering does not disable
the independent positive-rho generation guard.

## Fourier moment domain

The historical pricer uses a 4096-node Fourier grid, real-space parameter u=80,
and payoff damping exp(alpha*x) with alpha=-3 for calls, +4 for puts. The shifted
characteristic function therefore requires moments p=3 and p=-4. For each order,
maximum maturity must be strictly less than its Heston moment explosion time.
The additional calibration guard kappa>=rho*sigma, historical generation guard
kappa>rho*sigma+1e-6 for positive rho, and finite-grid price checks do not imply
these higher/negative-moment conditions.

A saved-parameter audit found no current-contour failures among the 783 benchmark
fits, but failures among accepted synthetic rows: Uniform-C 18,248/200,000;
LHS-C 17,994/200,000; QMC-C 18,181/200,000; TMVN-C 0/200,000;
LHS-EC 10,028/200,000; LHS-ES 20,847/200,000. These counts do not establish
arbitrage in exact Heston or measure the resulting numerical price error.
Pricing errors from those rows have not been quantified.

`scripts/validation/check_fourier_moments.py` is a read-only implementation of
the Riccati explosion-time check. It exits with status 1 for failing rows and
never edits/filter datasets. Modifying the pricing contour or imposing a moment
gate would change the experimental protocol and requires a separate validated
study. Passing the software smoke tests must not be represented as resolving
this numerical-method limitation.
