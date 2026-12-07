"""The complete Fock coupling with a non-HF reference (spec
2026-12-07-fock-coupling): with delta_coupling='bare' Delta folds every
active-environment block of the bare Fock operator, the cross-kind blocks
'ao_ev' F(A_o, E_v) and 'i_av' F(I, A_v) beside 'av_ev' and 'ao_i'
(`delta_blocks='all'`, the default; 'same_kind' the old two), D_SA follows
over all active orbitals, and E_0 gains the environment's singles energy
`e_singles`.

The guards compare with a snapshot of e08c37a (the head of coh-dynamic, this
branch's base) computed from a `git archive` of it in a separate process on
this machine (tests/fock_coupling_snapshots.py, tests/archived_tree.py):
RHF with 'rotation' to the bit, RHF with 'bare' within the SCF residual
(its cross-kind blocks are not exact zeros), PBE with the same-kind blocks to
the bit.
"""
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
from pyscf import dft
from pyscf.scf.hf import get_jk

from src.Base.numerics.constants import DOWNFOLDING_DELTA_CONV
from src.EffectiveHamiltonian.Downfolding import run_low_level
from src.EffectiveHamiltonian.Downfolding.hybridization import (
    COUPLING_BLOCKS, SAME_KIND_BLOCKS, fock_coupling)
from src.EffectiveHamiltonian.orbital_basis import semicanonical_rotation
from tests.archived_tree import require_commit, unpack_commit
from tests.fock_coupling_snapshots import case_snapshot
from tests.no_downfolding import no_space, water

REPO = pathlib.Path(__file__).resolve().parents[1]
BASE_COMMIT = 'e08c37a7946827a0e89edd96a2c0b6173675d5b7'


@pytest.fixture(scope='module')
def base_snapshots(tmp_path_factory):
    """tests/fock_coupling_snapshots.py run on a `git archive` of
    BASE_COMMIT, in a separate process on this machine, as a dict keyed
    '<case>/<name>'. Skipped where the tree has no history."""
    require_commit(REPO, BASE_COMMIT)
    out = tmp_path_factory.mktemp('fock_coupling_base')
    unpack_commit(REPO, BASE_COMMIT, out.parent / f'{BASE_COMMIT}.tar', out)
    script = out / 'fock_coupling_snapshots.py'
    script.write_text((REPO / 'tests' / 'fock_coupling_snapshots.py').read_text())
    npz = out / 'snapshots.npz'
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    proc = subprocess.run([sys.executable, str(script), str(npz)],
                          cwd=str(out), capture_output=True, text=True,
                          env=env)
    assert proc.returncode == 0, proc.stderr
    return dict(np.load(npz))


def _equal_to_base(got, base, prefix, skip=()):
    keys = sorted(k[len(prefix):] for k in base if k.startswith(prefix))
    assert sorted(got) == keys
    for key, value in got.items():
        if key not in skip:
            assert np.array_equal(value, base[prefix + key]), key


# ------------------------------------------------------------ the guards

def test_hf_rotation_unchanged(base_snapshots):
    """'rotation' takes the coupling from F_s = T^T diag(eps) T, whose
    cross-kind blocks are zero by construction: everything to the bit."""
    _equal_to_base(case_snapshot('hf_rotation'), base_snapshots, 'hf_rotation/')


def test_pbe_same_kind_unchanged(base_snapshots):
    """The two same-kind blocks on PBE: everything to the bit."""
    _equal_to_base(case_snapshot('pbe_bare_same'), base_snapshots,
                   'pbe_bare_same/')


def test_rhf_bare_changes_only_at_the_residual(base_snapshots):
    """'bare' on RHF: the cross-kind blocks of F are the SCF residual
    (Brillouin holds to convergence; water's rows ~1e-8 Eh, its orbital
    gradient 2e-8), so nothing but them changes: with the same-kind blocks
    alone every array is the base's to the bit, and with all four the
    static Hamiltonian is too, D_SA moves within 1e-10 Eh, exact Loewdin
    within its convergence (it stops when a step moves E by less than
    DOWNFOLDING_DELTA_CONV, 1e-8 Eh: the tiny rows change its iteration
    path, not its fixed point), and the remainder within its Lanczos
    truncation: its block Lanczos starts from a_u|K> and a+_u|K> of every
    active orbital with rows on a side, full-norm vectors whatever the size
    of the rows, so the residual rows reshape the depth-limited Krylov space
    (DOWNFOLDING_DELTA_LANCZOS_DEPTH blocks): measured 3.7e-8 Eh on water's
    excited states, against a second-order effect of the rows of ~1e-16."""
    _equal_to_base(case_snapshot('hf_bare', _blocks=('av_ev', 'ao_i')),
                   base_snapshots, 'hf_bare/')
    got = case_snapshot('hf_bare')
    for key, tol in (('e_active_lowdin', DOWNFOLDING_DELTA_CONV),
                     ('e_active_remainder', 1e-7), ('e0', 1e-10),
                     ('dsa_d', 1e-10), ('dsa_c', 1e-10)):
        diff = np.abs(got[key] - base_snapshots['hf_bare/' + key]).max()
        print(f'RHF bare, all blocks against the base: {key} {diff:.1e}')
        assert diff < tol, key
    for key in ('g_eff_0', 'g_eff_1', 'g_eff_2'):
        assert np.array_equal(got[key], base_snapshots['hf_bare/' + key]), key


# ------------------------------------------------- the cross-kind rows (T2)

@pytest.fixture(scope='module')
def lows():
    return {xc: run_low_level(water(xc), method='rpa', mode='casida',
                              natural_orbitals=True) for xc in ('hf', 'pbe')}


def _coupling(mf, space, coupling='bare', blocks=COUPLING_BLOCKS, ref=None,
              spin=None):
    """`fock_coupling` of `space` as the build calls it (orbitals and energies
    of `ref`, default `mf`), and the restricted bare Fock operator in the
    rotated orbitals."""
    ref = mf if ref is None else ref
    T, _ = semicanonical_rotation(space.basis, space, ref.mo_energy)
    mo = ref.mo_coeff @ T
    c = fock_coupling(mf, mo, T, ref.mo_energy, space, blocks=blocks,
                      spin=spin, coupling=coupling)
    j, k = get_jk(ref.mol, ref.make_rdm1())
    return c, mo.T @ (ref.get_hcore() + j - 0.5 * k) @ mo


def _sets(space):
    return space.occ_active, space.virt_active, space.env_virt, space.env_occ


def test_cross_rows_are_the_bare_fock_blocks(lows):
    """With all blocks, b_particle's active occupied rows are F(A_o, E_v)
    and b_hole's active virtual rows F(A_v, I), in the eigenbases of the
    environment blocks (compared through b b^T, free of their signs);
    'rotation' and the same-kind blocks leave those rows zero."""
    low = lows['pbe']
    space = no_space(low, 2, 3, rotate_occupied=True)
    bare, F = _coupling(low.mf, space)
    rot, _ = _coupling(low.mf, space, coupling='rotation')
    same, _ = _coupling(low.mf, space, blocks=SAME_KIND_BLOCKS)
    k = space.n_act_occ
    ao, av, ev, i = _sets(space)
    bp, bh = bare.b_particle, bare.b_hole
    for got, want in ((bp[:k] @ bp[:k].T, F[np.ix_(ao, ev)] @ F[np.ix_(ev, ao)]),
                      (bp[:k] @ bp[k:].T, F[np.ix_(ao, ev)] @ F[np.ix_(ev, av)]),
                      (bh[k:] @ bh[k:].T, F[np.ix_(av, i)] @ F[np.ix_(i, av)]),
                      (bh[k:] @ bh[:k].T, F[np.ix_(av, i)] @ F[np.ix_(i, ao)])):
        assert np.abs(got - want).max() < 1e-9
    assert np.abs(bp[:k]).max() > 1e-3 and np.abs(bh[k:]).max() > 1e-3
    assert bare.left_out['ao_ev'] == bare.left_out['i_av'] == 0.0
    assert bare.left_out['i_ev'] > 1e-3
    assert set(bare.norms) == set(COUPLING_BLOCKS)
    assert bare.blocks == COUPLING_BLOCKS
    assert np.all(rot.b_particle[:k] == 0.0) and np.all(rot.b_hole[k:] == 0.0)
    assert np.all(same.b_particle[:k] == 0.0) and np.all(same.b_hole[k:] == 0.0)
    assert same.left_out['ao_ev'] > 1e-3 and same.left_out['i_av'] > 1e-3
    assert same.norms['ao_ev'] == pytest.approx(bare.norms['ao_ev'], abs=1e-12)


def test_sides_follow_the_blocks(lows):
    """Canonical occupied orbitals on PBE: with every block the hole side
    exists through 'ao_i' (X between canonical orbitals) and 'i_av'; a
    coupling folding only 'av_ev' has the particle side alone."""
    low = lows['pbe']
    space = no_space(low, 2, 3)
    every, _ = _coupling(low.mf, space)
    only, _ = _coupling(low.mf, space, blocks=('av_ev',))
    assert [s[0] for s in every.sides()] == ['particle', 'hole']
    assert [s[0] for s in only.sides()] == ['particle']
    assert np.all(only.b_particle[:space.n_act_occ] == 0.0)


def test_e_singles_is_its_formula(lows):
    """e_singles = -2 sum_{i, e} |F~_ie|^2 / (lam_e - lam_i), F~ = U_I^T
    F(I, E_v) U_E, with the bare coupling; 0.0 with 'rotation'; on RHF
    only the SCF residual."""
    low = lows['pbe']
    space = no_space(low, 2, 3, rotate_occupied=True)
    bare, F = _coupling(low.mf, space)
    _, _, ev, i = _sets(space)
    lam_i, u_i = np.linalg.eigh(F[np.ix_(i, i)])
    lam_e, u_e = np.linalg.eigh(F[np.ix_(ev, ev)])
    ft = u_i.T @ F[np.ix_(i, ev)] @ u_e
    want = -2.0 * np.sum(ft ** 2 / (lam_e[None, :] - lam_i[:, None]))
    print(f'PBE water e_singles {bare.e_singles:.6e} (formula {want:.6e})')
    assert bare.e_singles < 0.0 and abs(bare.e_singles - want) < 1e-12
    assert _coupling(low.mf, space, coupling='rotation')[0].e_singles == 0.0
    hf = lows['hf']
    hf_bare, _ = _coupling(hf.mf, no_space(hf, 2, 3, rotate_occupied=True))
    assert abs(hf_bare.e_singles) < 1e-9


def test_unrestricted_rows_per_spin(lows):
    """A closed-shell UKS of the same molecule: per spin channel the
    coupling's rows equal the restricted ones (through b b^T) and the two
    channels' e_singles (weight 1 each) add up to the restricted one
    (weight 2)."""
    low = lows['pbe']
    space = no_space(low, 2, 3, rotate_occupied=True)
    ref, _ = _coupling(low.mf, space)
    mfu = dft.UKS(low.mf.mol, xc='pbe')
    mfu.conv_tol = 1e-11
    mfu.verbose = 0
    mfu.run()
    per_spin = [_coupling(mfu, space, ref=low.mf, spin=s)[0] for s in (0, 1)]
    for c in per_spin:
        for name in ('b_particle', 'b_hole'):
            got, want = getattr(c, name), getattr(ref, name)
            assert np.abs(got @ got.T - want @ want.T).max() < 1e-6, name
    total = sum(c.e_singles for c in per_spin)
    assert abs(total - ref.e_singles) < 1e-8
