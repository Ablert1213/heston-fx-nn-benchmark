"""Read-only moment-domain checks for the historical damped Heston pricer.

The additional kappa >= rho*sigma guard is not this higher-moment condition.
This module does not change or filter any saved training data.
"""
from __future__ import annotations

import numpy as np


def explosion_times(kappa, sigma, rho, order: float) -> np.ndarray:
    """First blow-up time of the Heston Riccati solution for moment order p."""
    kappa, sigma, rho = np.broadcast_arrays(np.asarray(kappa, float),
                                            np.asarray(sigma, float), np.asarray(rho, float))
    if not (np.isfinite(kappa).all() and np.isfinite(sigma).all() and np.isfinite(rho).all()
            and np.isfinite(order)) or np.any(kappa <= 0) or np.any(sigma <= 0) or np.any(np.abs(rho) >= 1):
        raise ValueError("Require finite kappa>0, sigma>0, |rho|<1 and a finite order.")
    b = rho * sigma * order - kappa
    disc = b*b - sigma*sigma*order*(order-1)
    result = np.full(b.shape, np.inf)
    if 0 <= order <= 1:
        return result
    neg = disc < 0
    d = np.sqrt(-disc[neg])
    result[neg] = 2*np.arctan2(d, b[neg])/d
    pos = (disc > 0) & (b > 0)
    d = np.sqrt(disc[pos])
    # Algebraically identical to log((b+d)/(b-d)); avoids cancellation in b-d.
    result[pos] = 2*np.log((b[pos]+d)/(sigma[pos]*np.sqrt(order*(order-1))))/d
    zero = (disc == 0) & (b > 0)
    result[zero] = 2/b[zero]
    return result
