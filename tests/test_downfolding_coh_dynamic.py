"""The frequency-dependent Coulomb hole of the active lines,
`downfold(..., coh='dynamic')` (spec: design-notes
specs/2026-12-07-coh-dynamic-spec.md).

With Sigma_bar^E (dc='hartree') the CI's v_eff = W^R(0) gives every active
line its screened exchange; the one-body term iG^A vt^eff of the paper's
Appendix A, with the dynamic W^R(omega) put back, is

    B_tu = 1/2 [S_tu(eps_t) + S_tu(eps_u)],
    S_tu(e) = sum_{p in A, n} w^R_ntp w^R_nup / (e - eps_p + sgn_p Omega^R_n)
              + sum_{p in A_occ} vt_(tp|pu),

the pole sum of iG^A (W^R - v) over the residual modes and the active
orbitals, minus the SEX the CI already holds (vt = -2 sum_n w w / Omega_n).
Its fast-mode limit is coh='static', 1/2 sum_{p in A} vt_(tp|pu).
"""
import warnings

import numpy as np
import pytest

from src.EffectiveHamiltonian.Downfolding import run_low_level
from src.EffectiveHamiltonian.Downfolding.methods import rpa
from src.EffectiveHamiltonian.active_space import ActiveSpace
from tests.downfolding_oracle import water


def _quiet(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return f(*args, **kwargs)


def _space(rhf):
    return ActiveSpace.from_indices(len(rhf.mo_energy), 5, [2, 4], [5, 7])


@pytest.mark.parametrize('df', [False, True])
def test_residual_modes_reproduce_vtilde(df):
    """The residual RPA's modes (the active ph pairs deleted from A + B,
    diagonalized) give back the static correction of the w = 0 Cholesky
    route: -2 sum_n w_ntu w_nvw / Omega_n = vt, on the exact integrals and
    on the density-fitted ones. They lie above the full RPA's lowest mode
    (Cauchy interlacing: the residual matrix is a principal submatrix)."""
    rhf = water()
    low = run_low_level(rhf, method='rpa', df=df)
    space = _space(rhf)
    chans = rpa._channels(low, space)
    modes = rpa._residual_modes(low, chans)
    (w,) = modes.residues
    vt = rpa.screening_correction(low, space, 'crpa')
    pole = -2.0 * np.einsum('ntu,nvw,n->tuvw', w, w, 1.0 / modes.omega)
    assert w.shape == (len(modes.omega), 4, 4)
    assert np.all(np.diff(modes.omega) >= 0) and modes.omega[0] > 0
    assert np.abs(pole - vt).max() < 1e-10
    assert modes.omega[0] >= low.omega.min() - 1e-12
