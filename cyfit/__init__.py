"""Least-squares fitting of the Carreau-Yasuda model without starting values by a consistency determinant.

High-level use::

    from cyfit import fit_carreau_yasuda, synthetic_data
    gd, eta = synthetic_data(noise=0.01, seed=1)
    fit = fit_carreau_yasuda(gd, eta)
    print(fit.summary())
    print(fit.profile_intervals())

The lower-level functions of :mod:`cyfit.core` (``fit_cy``, ``determinant``,
``profile_interval``, ...) are re-exported here, so ``import cyfit`` gives the
same names that the scripts of the paper use.
"""
from .core import *  # noqa: F401,F403  (the method; the scripts of the paper use these names)
from .core import (_bounds, _linsolve, _resid_fixed, _th_from_fit, fdist, tdist)  # noqa: F401
from .api import CYFit, Diagnostics, fit_carreau_yasuda, residual_diagnostics
from .data import read_csv, synthetic_data
from .metrics import GoodnessOfFit, ModelComparison, compare_nested_models, goodness_of_fit

__version__ = "1.0.4"
