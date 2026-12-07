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

from src.EffectiveHamiltonian.Downfolding import (build_effective_hamiltonian,
                                                  run_low_level)
from src.EffectiveHamiltonian.Downfolding.methods import rpa
from src.EffectiveHamiltonian.active_space import ActiveSpace
from src.EffectiveHamiltonian.orbital_basis import natural_orbital_basis
from tests.data.make_coh_none_static_5d5823b import PATH as NONE_STATIC_FROZEN
from tests.data.make_coh_none_static_5d5823b import coh_none_static_snapshot
from tests.data.make_sigma_e_5d5823b import PATH as SIGMA_E_FROZEN
from tests.data.make_sigma_e_5d5823b import sigma_e_snapshot
from tests.downfolding_oracle import water
from tests.gw_density_routes import mean_field as nh3_mean_field
from tests.isdf_test_grid import g1_numerics
from tests.no_downfolding import water as water_mf


def _quiet(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return f(*args, **kwargs)


def _space(rhf):
    return ActiveSpace.from_indices(len(rhf.mo_energy), 5, [2, 4], [5, 7])


def _half_trace(v):
    a = 0.5 * np.einsum('tppu->tu', v)
    return 0.5 * (a + a.T)


def _sex(v, k):
    """sum_{p in A_occ} vt_(tp|pu), the k active occupied orbitals first."""
    return np.einsum('tppu->tu', v[:, :k, :k, :])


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


@pytest.mark.parametrize('screening', ['crpa', 'crpa_ph'])
def test_fast_modes_give_the_static_hole(wat, screening):
    """Check 1: with the residual modes pushed to infinity at fixed
    W^R(0) (Omega -> lam Omega, w -> sqrt(lam) w, so vt stays) the pole sum
    plus the SEX removal tends to the static hole 1/2 sum_p vt_(tp|pu), in
    both forms; for crpa_ph with the residues masked to ph pairs, as its vt
    is."""
    rhf, low = wat
    space = _space(rhf)
    chans = rpa._channels(low, space)
    modes = rpa._residual_modes(low, chans)
    (w,), om = modes.residues, modes.omega
    if screening == 'crpa_ph':
        w = w * rpa._ph_pair_mask(chans[0])[None]
    vt = rpa.screening_correction(low, space, screening)
    e, occ = low.eps[space.act], np.array([True, True, False, False])
    lam = 1e6
    for sigma in ('averaged', 'srg'):
        b = rpa._coh_pole_sum(np.sqrt(lam) * w, e, e, occ, lam * om, sigma,
                              500.0) + _sex(vt, 2)
        a = _half_trace(vt)
        assert np.abs(b - a).max() < 1e-5 * np.abs(a).max()


def test_every_orbital_active_gives_zero(wat):
    """Check 2: with every orbital active W^R = v at every frequency, and B
    is zero exactly, nothing built."""
    rhf, low = wat
    n = len(rhf.mo_energy)
    full = ActiveSpace.from_indices(n, 5, list(range(5)), list(range(5, n)))
    terms = _quiet(rpa.downfold, low, full, sigma='averaged', coh='dynamic')
    assert np.array_equal(terms.coh[0], np.zeros((n, n)))


def test_bare_screening_gives_zero(wat):
    rhf, low = wat
    terms = _quiet(rpa.downfold, low, _space(rhf), screening='bare',
                   sigma='averaged', coh='dynamic')
    assert np.array_equal(terms.coh[0], np.zeros((4, 4)))


@pytest.mark.parametrize('screening', ['crpa', 'crpa_ph'])
def test_dynamic_is_symmetric_and_its_parts_add_up(wat, screening):
    """Check 7: B is symmetric, the dynamic part plus the SEX removed, and
    the static hole A of the same vt is recorded next to it."""
    rhf, low = wat
    space = _space(rhf)
    t = _quiet(rpa.downfold, low, space, screening=screening,
               sigma='averaged', coh='dynamic',
               diagnostics=('coh', 'coh_static', 'coh_parts'))
    (b,) = t.coh
    assert np.allclose(b, b.T, atol=1e-14)
    assert np.array_equal(t.diagnostics['coh'], b)
    parts = t.diagnostics['coh_parts']
    assert np.allclose(parts['dynamic'] + parts['sex'], b, atol=1e-14)
    (vt,) = t.vtilde
    assert np.allclose(parts['sex'], _sex(vt, 2), atol=1e-14)
    assert np.allclose(t.diagnostics['coh_static'], _half_trace(vt),
                       atol=1e-14)


def test_refusals(wat):
    """Check 8: no sigma (ValueError, as for 'static'); mRPA, which has no
    W^R(omega); a rotated basis on casida, which has no residual modes
    there; space-time, not built."""
    rhf, low = wat
    with pytest.raises(ValueError, match='sigma'):
        rpa.downfold(low, _space(rhf), coh='dynamic')
    with pytest.raises(NotImplementedError, match='mRPA'):
        _quiet(rpa.downfold, low, _space(rhf), screening='mrpa',
               sigma='averaged', coh='dynamic')
    no = run_low_level(water_mf('hf', df=True), method='rpa',
                       natural_orbitals=True)
    nocc, norb = no.nocc, len(no.eps)
    rotated = ActiveSpace.from_indices(norb, nocc, [nocc - 1], [nocc, nocc + 1],
                                       basis=natural_orbital_basis(no))
    with pytest.raises(NotImplementedError, match="mode='imagfrequency'"):
        _quiet(rpa.downfold, no, rotated, sigma='averaged', coh='dynamic')
    nh3 = nh3_mean_field('HF')
    st = _quiet(run_low_level, nh3, method='rpa', mode='space-time',
                numerics=g1_numerics(nh3))
    with pytest.raises(NotImplementedError, match='space-time'):
        _quiet(rpa.downfold, st, ActiveSpace.from_indices(29, 5, [4], [5]),
               sigma='averaged', coh='dynamic')


def test_none_and_static_unchanged():
    """Check 9: the builds with coh=None and coh='static' (casida crpa,
    crpa_ph, mrpa; imagfrequency crpa; srg and averaged) equal to the bit
    what they were before coh='dynamic'
    (tests/data/make_coh_none_static_5d5823b.py)."""
    ref = np.load(NONE_STATIC_FROZEN)
    got = coh_none_static_snapshot()
    assert sorted(got) == sorted(ref.files)
    for key, value in got.items():
        assert np.array_equal(value, ref[key]), key


def test_e0_keeps_the_reference_energy(wat):
    """Check 10: h_eff gains B, v_eff is unchanged, E_0 subtracts
    Tr[B gamma^A,0], so the reference determinant keeps its energy."""
    rhf, low = wat
    space = _space(rhf)
    h0 = _quiet(build_effective_hamiltonian, low, space, sigma='averaged')
    h1 = _quiet(build_effective_hamiltonian, low, space, sigma='averaged',
                coh='dynamic')
    b = h1.diagnostics['coh']
    assert np.allclose(h1.g_eff[1] - h0.g_eff[1], b, atol=1e-13)
    assert np.array_equal(h1.g_eff[2], h0.g_eff[2])
    n = space.n_act_occ
    trace = 2 * np.trace(b[:n, :n])
    assert abs(h1.energies.e_coh_trace - trace) < 1e-13

    def reference(g):
        c = g[2].transpose(0, 2, 1, 3)[:n, :n, :n, :n]
        return (g[0] + 2 * np.trace(g[1][:n, :n])
                + 2 * np.einsum('kkll->', c) - np.einsum('kllk->', c))
    assert abs(reference(h1.g_eff) - reference(h0.g_eff)) < 1e-10


def test_deep_active_occupied_warns(wat):
    """Check 11: an active occupied orbital far below the HOMO lies outside
    B's pole-free window (max eps_{A_occ} - Omega^R_min, ...): the 2h1p
    satellite of the active space. Warned, computed all the same, and
    recorded with the residual modes' Omega_min."""
    rhf, low = wat
    deep = ActiveSpace.from_indices(len(rhf.mo_energy), 5, [1, 4], [5, 7])
    with pytest.warns(rpa.SigmaNearPoleWarning,
                      match='Coulomb hole of the active lines'):
        t = rpa.downfold(low, deep, sigma='averaged', coh='dynamic',
                         diagnostics=('coh_poles',))
    rec = t.diagnostics['coh_poles']
    modes = rpa._residual_modes(low, rpa._channels(low, deep))
    assert rec['omega_min'] == modes.omega[0]
    assert rec['omega_min_source'] == 'residual modes'
    assert rec['wr'] is None
    assert rec['pole_distance'][0] < 0


def test_occupied_only_space_is_finite(wat):
    """Review focus 1: no active ph pair (an IP-type space): W^R = W, and B
    is defined, finite and non-zero."""
    rhf, low = wat
    ip = ActiveSpace.from_indices(len(rhf.mo_energy), 5, [3, 4], [])
    t = _quiet(rpa.downfold, low, ip, sigma='averaged', coh='dynamic')
    assert np.all(np.isfinite(t.coh[0])) and np.abs(t.coh[0]).max() > 0


def test_qp_energies_are_used():
    """Review focus 3: sigma_energies='qp' evaluates B at the active
    orbitals' QP energies; the intermediate states keep the mean-field
    energies (G^A is the mean-field one)."""
    rhf = water()
    low = run_low_level(rhf, method='rpa', df=False, qp=True)
    space = _space(rhf)
    t = _quiet(rpa.downfold, low, space, sigma='averaged', coh='dynamic',
               sigma_energies='qp')
    mf = _quiet(rpa.downfold, low, space, sigma='averaged', coh='dynamic')
    chans = rpa._channels(low, space)
    (w,), om = (lambda m: (m.residues, m.omega))(rpa._residual_modes(low, chans))
    occ = np.array([True, True, False, False])
    e_qp = np.asarray(low.qp.energies[0])[space.act]
    (vt,) = t.vtilde
    want = rpa._coh_pole_sum(w, e_qp, low.eps[space.act], occ, om,
                             'averaged', None) + _sex(vt, 2)
    assert np.abs(t.coh[0] - 0.5 * (want + want.T)).max() < 1e-12
    assert np.abs(t.coh[0] - mf.coh[0]).max() > 1e-6
