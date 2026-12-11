"""The bare coupling, delta_coupling='bare' (`fock_coupling`,
Downfolding/hybridization.py): Delta folds the blocks of the bare Fock
operator F = h0 + J[D] - K[D]/2 between active and environment orbitals, the
operator its levels and the core Fock operator of h_eff come from, instead of
the reference's own operator F_s = T^T diag(eps) T. On HF with exact
integrals the two are the same; on PBE the bare coupling holds X =
Sigma_x - v_xc as well, also between canonical orbitals (given as the
identity basis), its folded blocks leave nothing out, and the option is
refused for a value it does not know. Water/6-31G, as
tests/test_downfolding_no_coupling.py."""
from dataclasses import replace

import numpy as np
import pytest
from pyscf.scf.hf import get_jk

from src.EffectiveHamiltonian.Downfolding import (build_effective_hamiltonian,
                                                  run_low_level)
from src.EffectiveHamiltonian.Downfolding.hybridization import (
    COUPLING_BLOCKS, COUPLINGS, DRESSED, SAME_KIND_BLOCKS, fock_coupling)
from src.EffectiveHamiltonian.active_space import ActiveSpace
from src.EffectiveHamiltonian.orbital_basis import (OrbitalBasis,
                                                    orbitals_source,
                                                    semicanonical_rotation)
from tests.no_downfolding import no_space, water

#: the two Fock couplings without a self-energy, those tested here (the
#: dressed one, which needs the samples of Sigma_c, is
#: tests/test_downfolding_no_dressed_coupling.py)
FOCK = tuple(c for c in COUPLINGS if c != DRESSED)


@pytest.fixture(scope='module')
def mfs():
    return {xc: water(xc) for xc in ('hf', 'pbe')}


@pytest.fixture(scope='module')
def lows(mfs):
    return {xc: run_low_level(mf, method='rpa', mode='casida',
                              natural_orbitals=True)
            for xc, mf in mfs.items()}


def _both(mf, space, blocks=COUPLING_BLOCKS):
    """The rotation and the bare `fock_coupling` of `space`, called as the
    build calls it, and the bare Fock operator in its rotated orbitals."""
    T, _ = semicanonical_rotation(space.basis, space, mf.mo_energy)
    mo = mf.mo_coeff @ T
    out = {c: fock_coupling(mf, mo, T, mf.mo_energy, space, blocks=blocks,
                            coupling=c) for c in FOCK}
    j, k = get_jk(mf.mol, mf.make_rdm1())
    return out, mo.T @ (mf.get_hcore() + j - 0.5 * k) @ mo


def _identity_space(mf, occ, vir):
    """A canonical space with the identity rotation as its basis."""
    norb, nocc = len(mf.mo_energy), int(mf.mo_occ.sum()) // 2
    occupations = np.where(np.arange(norb) < nocc, 2.0, 0.0)
    basis = OrbitalBasis(np.eye(norb), occupations, nocc,
                         orbitals_source(mf.mo_coeff))
    return replace(ActiveSpace.from_indices(norb, nocc, occ, vir),
                   basis=basis)


def test_bare_blocks_are_the_bare_fock_operator(mfs, lows):
    """The two same-kind blocks (the cross-kind ones, folded by default
    since the complete coupling, are tests/test_downfolding_fock_coupling.py)."""
    mf = mfs['pbe']
    space = no_space(lows['pbe'], 2, 3, rotate_occupied=True)
    c, F = _both(mf, space, blocks=SAME_KIND_BLOCKS)
    rot, bare = c['rotation'], c['bare']
    k = space.n_act_occ
    sides = ((bare.b_particle[k:], space.virt_active, space.env_virt),
             (bare.b_hole[:k], space.occ_active, space.env_occ))
    for b, act, env in sides:
        want = F[np.ix_(act, env)] @ F[np.ix_(env, act)]
        assert np.abs(b @ b.T - want).max() < 1e-9
    assert np.all(bare.b_particle[:k] == 0.0) and np.all(bare.b_hole[k:] == 0.0)
    # the levels and the active diagonal do not depend on the choice
    for name in ('lam_virtual', 'lam_occupied', 'eps_active'):
        assert np.array_equal(getattr(rot, name), getattr(bare, name))
    # the folded blocks leave nothing out; the occupied-virtual ones remain
    assert bare.left_out['av_ev'] == 0.0 and bare.left_out['ao_i'] == 0.0
    for name in ('ao_ev', 'i_av', 'i_ev'):
        assert bare.left_out[name] == rot.left_out[name] > 1e-3
    assert rot.left_out['av_ev'] > 1e-3 and rot.left_out['ao_i'] > 1e-3
    assert bare.norms['av_ev'] == pytest.approx(
        np.linalg.norm(bare.b_particle), abs=1e-12)
    assert rot.coupling == 'rotation' and bare.coupling == 'bare'
    print('PBE norms rotation', rot.norms, 'bare', bare.norms)
    # a block not asked for is not folded, so its X stays left out
    only = _both(mf, space, blocks=('av_ev',))[0]['bare']
    assert np.all(only.b_hole == 0.0)
    assert only.left_out['av_ev'] == 0.0
    assert only.left_out['ao_i'] == rot.left_out['ao_i']


def test_bare_is_the_rotation_on_exact_hf(mfs, lows):
    mf = mfs['hf']
    space = no_space(lows['hf'], 2, 3, rotate_occupied=True)
    c, _ = _both(mf, space)
    for side in ('b_particle', 'b_hole'):
        err = np.abs(getattr(c['bare'], side)
                     - getattr(c['rotation'], side)).max()
        print(f'HF exact, {side}: max |bare - rotation| {err:.1e}')
        assert err < 1e-7


@pytest.mark.parametrize('xc', ['hf', 'pbe'])
def test_canonical_orbitals_couple_through_x_only(mfs, xc):
    # the identity basis: the rotation gives nothing, the bare coupling X,
    # which is zero on HF (exact integrals) and not on PBE
    mf = mfs[xc]
    space = _identity_space(mf, [2, 3, 4], [5, 6])
    c, F = _both(mf, space)
    assert np.all(c['rotation'].b_particle == 0.0)
    assert np.all(c['rotation'].b_hole == 0.0)
    av, ev = space.virt_active, space.env_virt
    want = F[np.ix_(av, ev)] @ F[np.ix_(ev, av)]
    b = c['bare'].b_particle[space.n_act_occ:]
    assert np.abs(b @ b.T - want).max() < 1e-9
    size = c['bare'].norms['av_ev'] + c['bare'].norms['ao_i']
    print(f'{xc} canonical, bare norms {c["bare"].norms}')
    if xc == 'hf':
        assert size < 1e-7
    else:
        assert c['bare'].norms['av_ev'] > 1e-3
        assert c['bare'].norms['ao_i'] > 1e-3


def test_build_option(lows):
    low = lows['pbe']
    space = no_space(low, 2, 2)
    h = {c: build_effective_hamiltonian(low, space, screening='bare',
                                        delta_coupling=c) for c in FOCK}
    for c in FOCK:
        assert h[c].hybridization.coupling == c
        assert h[c].diagnostics['fock_coupling']['coupling'] == c
    # the static Hamiltonian and E_0 do not depend on the coupling, but for
    # the environment's singles energy, which the bare coupling adds to e0
    for k in (1, 2):
        assert np.array_equal(h['rotation'].g_eff[k], h['bare'].g_eff[k])
    assert h['rotation'].energies.e_singles == 0.0
    assert h['bare'].energies.e_singles < 0.0
    assert h['rotation'].energies == replace(h['bare'].energies, e_singles=0.0)
    assert not np.allclose(h['rotation'].hybridization.b_particle,
                           h['bare'].hybridization.b_particle)
    # either spelling; anything else refused
    upper = build_effective_hamiltonian(low, space, screening='bare',
                                        delta_coupling='BARE')
    assert upper.hybridization.coupling == 'bare'
    with pytest.raises(ValueError, match='delta_coupling'):
        build_effective_hamiltonian(low, space, screening='bare',
                                    delta_coupling='ks')
    # a canonical space without a basis builds no coupling either way; with
    # the identity basis the bare coupling is there
    canonical = ActiveSpace.from_indices(space.norb, space.nocc, [3, 4], [5, 6])
    plain = build_effective_hamiltonian(low, canonical, screening='bare',
                                        delta_coupling='bare')
    assert plain.hybridization is None
    ident = build_effective_hamiltonian(
        low, _identity_space(low.mf, [3, 4], [5, 6]), screening='bare',
        delta_coupling='bare')
    assert ident.hybridization.norms['av_ev'] > 1e-3
