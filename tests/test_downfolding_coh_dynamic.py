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
from tests.data.make_sigma_e_5d5823b import PATH as SIGMA_E_FROZEN
from tests.data.make_sigma_e_5d5823b import sigma_e_snapshot
from tests.downfolding_oracle import water


def _quiet(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return f(*args, **kwargs)


def _space(rhf):
    return ActiveSpace.from_indices(len(rhf.mo_energy), 5, [2, 4], [5, 7])


@pytest.fixture(scope='module')
def wat():
    rhf = water()
    return rhf, run_low_level(rhf, method='rpa', df=False)


def test_sigma_e_unchanged_since_5d5823b():
    """Sigma_bar^E, pole_window, the 'sigma_poles' and 'sigma_continuation'
    records and the text of every warning, on casida and imagfrequency,
    equal to the bit to what 5d5823b gave (tests/data/make_sigma_e_5d5823b.py):
    the generalization of the checks and samples to other internal orbitals
    leaves Sigma^E alone."""
    ref = np.load(SIGMA_E_FROZEN)
    got = sigma_e_snapshot()
    assert sorted(got) == sorted(ref.files)
    for key, value in got.items():
        assert np.array_equal(value, ref[key], equal_nan=value.dtype.kind == 'f'), key


def test_active_window_is_the_active_levels_shifted_by_omega(wat):
    """With the active orbitals as the internal ones (coh='dynamic') the
    pole-free window is (max eps_{A_occ} - Omega_min, min eps_{A_vir} +
    Omega_min), at the Omega_min given."""
    rhf, low = wat
    chans = rpa._channels(low, _space(rhf))
    (lo, hi), = rpa._windows(low, chans, internal='act', omega_min=0.3)
    eps = low.eps
    assert lo == eps[[2, 4]].max() - 0.3 and hi == eps[[5, 7]].min() + 0.3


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
