"""The static Coulomb hole of the active lines, `downfold(..., coh='static')`.

With Sigma_bar^E (dc='hartree') the CI's instantaneous v_eff gives every
active line its screened exchange but not its Coulomb hole: the third term
of the downfolded self-energy, iG^A(W - W^A[v_eff]), is dropped. W =
W^A[W_r(omega)] at every frequency, W^A[v_eff] = W^A[W_r(0)] only at
omega = 0; the static (COHSEX, fast-environment) limit of the dropped term is

    COH_tu = 1/2 sum_{p in A} vt_(tp|pu),

per spin channel with p of the same spin (G is diagonal in spin): the
polaron shift of a particle in its own induced polarization. It comes with
Sigma_bar only (its screened exchange is what makes it a pair; dc='full'
has neither). h_eff gains it; E_0 subtracts Tr[COH gamma^A,0], as for
Sigma_bar, so the reference determinant keeps its energy.
"""
import warnings

import numpy as np
import pytest

from src.EffectiveHamiltonian.Downfolding import (build_effective_hamiltonian,
                                                  run_low_level)
from src.EffectiveHamiltonian.Downfolding.double_counting import \
    double_counting
from src.EffectiveHamiltonian.Downfolding.low_level import DownfoldingTerms
from src.EffectiveHamiltonian.Downfolding.methods import rpa
from src.EffectiveHamiltonian.Downfolding.one_body import effective_one_body
from src.EffectiveHamiltonian.active_space import ActiveSpace
from tests.downfolding_oracle import water


def _quiet(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return f(*args, **kwargs)


def _half_trace(v):
    a = 0.5 * np.einsum('tppu->tu', v)
    return 0.5 * (a + a.T)


@pytest.fixture(scope='module')
def wat():
    rhf = water()
    return rhf, run_low_level(rhf, method='rpa', df=False)


def _space(rhf):
    return ActiveSpace.from_indices(len(rhf.mo_energy), 5, [2, 4], [5, 7])


@pytest.mark.parametrize('screening', ['crpa', 'mrpa'])
def test_coh_is_half_the_trace_of_vtilde(wat, screening):
    rhf, low = wat
    terms = _quiet(rpa.downfold, low, _space(rhf), screening=screening,
                   sigma='averaged', coh='static')
    (vt,), (coh,) = terms.vtilde, terms.coh
    assert np.allclose(coh, _half_trace(vt), atol=1e-14)
    assert np.allclose(coh, coh.T, atol=1e-14)
    # the residual screening lowers every level: W_r(0) - v is negative
    assert np.all(np.diag(coh) < 0)


def test_bare_screening_has_no_coh(wat):
    rhf, low = wat
    terms = _quiet(rpa.downfold, low, _space(rhf), screening='bare',
                   sigma='averaged', coh='static')
    assert np.max(np.abs(terms.coh[0])) == 0.0


def test_default_is_none_and_sigma_unchanged(wat):
    rhf, low = wat
    plain = _quiet(rpa.downfold, low, _space(rhf), sigma='averaged')
    with_coh = _quiet(rpa.downfold, low, _space(rhf), sigma='averaged',
                      coh='static')
    assert plain.coh is None
    assert np.array_equal(plain.sigma_bar[0], with_coh.sigma_bar[0])
    assert np.array_equal(plain.vtilde[0], with_coh.vtilde[0])


def test_coh_needs_sigma_and_a_known_name(wat):
    rhf, low = wat
    with pytest.raises(ValueError, match='Sigma_bar'):
        rpa.downfold(low, _space(rhf), coh='static')
    with pytest.raises(ValueError, match='coh'):
        _quiet(rpa.downfold, low, _space(rhf), sigma='averaged',
               coh='frequency')


def test_h_eff_gains_coh_and_e0_keeps_the_reference(wat):
    """h_eff = f - hartree + Sigma_bar + COH; v_eff unchanged; E_0 subtracts
    Tr[COH gamma^A,0] = 2 sum_k COH_kk, so the reference determinant's
    energy is that of the build without COH."""
    rhf, low = wat
    space = _space(rhf)
    h0 = _quiet(build_effective_hamiltonian, low, space, sigma='averaged')
    h1 = _quiet(build_effective_hamiltonian, low, space, sigma='averaged',
                coh='static')
    coh = h1.diagnostics['coh']
    assert np.allclose(h1.g_eff[1] - h0.g_eff[1], coh, atol=1e-13)
    assert np.array_equal(h1.g_eff[2], h0.g_eff[2])
    n = space.n_act_occ
    trace = 2 * np.trace(coh[:n, :n])
    assert abs(h1.energies.e_coh_trace - trace) < 1e-13
    assert h0.energies.e_coh_trace == 0.0
    assert abs((h1.g_eff[0] - h0.g_eff[0]) + trace) < 1e-12
    assert abs((h1.energies.e0 - h0.energies.e0) + trace) < 1e-12

    def reference(g):
        """The energy of the reference determinant of g_eff (v_eff
        physicist <tu|vw>, so (tu|vw) = v.transpose(0, 2, 1, 3))."""
        c = g[2].transpose(0, 2, 1, 3)[:n, :n, :n, :n]
        return (g[0] + 2 * np.trace(g[1][:n, :n])
                + 2 * np.einsum('kkll->', c) - np.einsum('kllk->', c))
    assert abs(reference(h1.g_eff) - reference(h0.g_eff)) < 1e-12


def test_double_counting_refuses_coh_with_full():
    z = np.zeros((2, 2, 2, 2))
    terms = DownfoldingTerms(vtilde=(z,), sigma_bar=None, e_c_full=0.0,
                             e_c_active=0.0, dc='full',
                             coh=(np.eye(2),))
    with pytest.raises(ValueError, match='Coulomb hole'):
        double_counting(terms, (1,))


def test_effective_one_body_adds_coh():
    f = (np.eye(2),)
    zero = (np.zeros((2, 2)),)
    coh = (np.array([[-0.1, 0.02], [0.02, -0.3]]),)
    h = effective_one_body(f, zero, zero, 'hartree', sigma_bar=zero, coh=coh)
    assert np.array_equal(h[0], f[0] + coh[0])


def test_closed_shell_through_two_channels(wat):
    rhf, low_r = wat
    low_u = run_low_level(rhf.to_uhf(), method='rpa', df=False)
    one = _space(rhf)
    r = _quiet(build_effective_hamiltonian, low_r, one, sigma='averaged',
               coh='static')
    u = _quiet(build_effective_hamiltonian, low_u, (one, one),
               sigma='averaged', coh='static')
    ca, cb = u.diagnostics['coh']
    assert np.max(np.abs(ca - r.diagnostics['coh'])) < 1e-10
    assert np.max(np.abs(cb - r.diagnostics['coh'])) < 1e-10
    for h in u.g_eff[1]:
        assert np.max(np.abs(h - r.g_eff[1])) < 1e-10
    assert abs(u.energies.e_coh_trace - r.energies.e_coh_trace) < 1e-10
    assert abs(u.energies.e0 - r.energies.e0) < 1e-10


def test_open_shell_uses_the_same_spin_blocks():
    """OH: COH^s from vt^{ss} alone (G is diagonal in spin), never from the
    opposite-spin block."""
    from pyscf import gto, scf
    mol = gto.M(atom='O 0 0 0; H 0 0 0.97', basis='6-31g', spin=1, verbose=0)
    uhf = scf.UHF(mol)
    uhf.conv_tol = 1e-11
    uhf.run()
    low = run_low_level(uhf, method='rpa', df=False)
    nmo = uhf.mo_energy[0].size
    spaces = (ActiveSpace.from_indices(nmo, 5, [3, 4], [5, 6]),
              ActiveSpace.from_indices(nmo, 4, [2, 3], [4, 5]))
    terms = _quiet(rpa.downfold, low, spaces, sigma='averaged', coh='static')
    aa, ab, bb = terms.vtilde
    ca, cb = terms.coh
    assert np.allclose(ca, _half_trace(aa), atol=1e-14)
    assert np.allclose(cb, _half_trace(bb), atol=1e-14)
    assert np.max(np.abs(ca - cb)) > 1e-4
