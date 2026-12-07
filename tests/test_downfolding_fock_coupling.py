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
import warnings
from dataclasses import replace

import numpy as np
import pytest
from pyscf import dft
from pyscf.scf.hf import get_jk

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import DOWNFOLDING_DELTA_CONV
from src.EffectiveHamiltonian.Downfolding import (build_effective_hamiltonian,
                                                  run_low_level)
from src.EffectiveHamiltonian.Downfolding.hybridization import (
    COUPLING_BLOCKS, SAME_KIND_BLOCKS, attachment_moment, fock_coupling,
    removal_moment, state_averaged_delta, static_mf_delta)
from src.EffectiveHamiltonian.active_space import ActiveSpace
from src.EffectiveHamiltonian.orbital_basis import (OrbitalBasis,
                                                    orbitals_source,
                                                    semicanonical_rotation)
from src.EffectiveHamiltonian.solvers.backends import PyscfFCISolver
from src.EffectiveHamiltonian.solvers.dynamic_backends import LowdinSolver
from src.EffectiveHamiltonian.solvers.solve import SolveRequest, static_states
from tests.archived_tree import require_commit, unpack_commit
from tests.fock_coupling_snapshots import case_snapshot
from tests.downfolding_oracle import OH, unrestricted
from tests.no_downfolding import no_space, pq_spectrum, random_basis, water
from tests.test_downfolding_no_hole import _integrals, _state
from tests.test_downfolding_no_two_channels import _spaces as two_channel_spaces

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
    """The two same-kind blocks on PBE (delta_blocks='same_kind'):
    everything to the bit but e0, which gains the environment's singles
    energy; e0 - e_singles is the base's e0, and e0_without_delta (g_eff[0])
    is the base's to the bit."""
    got = case_snapshot('pbe_bare_same', extras=True, _blocks=None,
                        delta_blocks='same_kind')
    e_singles = float(got.pop('e_singles'))
    _equal_to_base(got, base_snapshots, 'pbe_bare_same/', skip=('e0',))
    assert e_singles < 0.0
    assert abs(float(got['e0']) - e_singles
               - float(base_snapshots['pbe_bare_same/e0'])) < 1e-12


def test_rhf_bare_changes_only_at_the_residual(base_snapshots):
    """'bare' on RHF: the cross-kind blocks of F are the SCF residual
    (Brillouin holds to convergence; water's rows ~1e-8 Eh, its orbital
    gradient 2e-8), so nothing but them changes: with the same-kind blocks
    alone every array is the base's to the bit, and with all four the
    static Hamiltonian is too, D_SA moves first order in the residual rows
    (its new occupied-virtual elements, b_o b_v / dE: 2.4e-9 Eh, below
    1e-7; continuous because each kind keeps its own evaluation energies),
    its constant within 1e-10 Eh, exact Loewdin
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
                     ('dsa_d', 1e-7), ('dsa_c', 1e-10)):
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


def _identity_space(mf, occ, vir):
    """A canonical space given the identity rotation as its basis."""
    norb, nocc = len(mf.mo_energy), int(mf.mo_occ.sum()) // 2
    occupations = np.where(np.arange(norb) < nocc, 2.0, 0.0)
    basis = OrbitalBasis(np.eye(norb), occupations, nocc,
                         orbitals_source(mf.mo_coeff))
    return replace(ActiveSpace.from_indices(norb, nocc, occ, vir),
                   basis=basis)


def test_e_singles_with_nothing_active_is_the_whole_singles_energy(lows):
    """With nothing active the environment is the whole molecule, and
    e_singles is the second-order singles energy of the whole bare Fock
    operator f = h + J[D] - K[D]/2 of the reference density, with the levels
    of f diagonalized in the occupied and in the virtual block (the
    semicanonical form, the leading term of the renormalized singles; not
    RPA+SE's KS eigenvalues, which give a larger energy). Computed here from
    the SCF alone, independently of `fock_coupling` (review, 2026-12-07)."""
    mf = lows['pbe'].mf
    norb, nocc = len(mf.mo_energy), int(mf.mo_occ.sum()) // 2
    c = fock_coupling(mf, mf.mo_coeff, np.eye(norb), mf.mo_energy,
                      _identity_space(mf, [], []), coupling='bare')
    j, k = get_jk(mf.mol, mf.make_rdm1())
    f = mf.mo_coeff.T @ (mf.get_hcore() + j - 0.5 * k) @ mf.mo_coeff
    o, v = slice(0, nocc), slice(nocc, norb)
    lo, uo = np.linalg.eigh(f[o, o])
    lv, uv = np.linalg.eigh(f[v, v])
    ft = uo.T @ f[o, v] @ uv
    want = 2.0 * np.sum(ft ** 2 / (lo[:, None] - lv[None, :]))
    eps = mf.mo_energy
    ks = 2.0 * np.sum(f[o, v] ** 2 / (eps[o][:, None] - eps[v][None, :]))
    print(f'PBE water: e_singles {c.e_singles:.6e}, whole semicanonical '
          f'{want:.6e}, at KS eigenvalues {ks:.6e} Eh')
    assert want < 0.0 and abs(c.e_singles - want) < 1e-12
    assert abs(ks - want) > 1e-5


def test_e_singles_refuses_levels_that_are_not_aufbau(lows):
    """An environment whose occupied block holds an orbital above a level of
    its virtual block (here the HOMO and the LUMO swapped in the rotation)
    has no second-order singles energy: refused, naming the gap."""
    mf = lows['pbe'].mf
    norb, nocc = len(mf.mo_energy), int(mf.mo_occ.sum()) // 2
    T = np.eye(norb)[:, list(range(nocc - 1)) + [nocc, nocc - 1]
                     + list(range(nocc + 1, norb))]
    space = _identity_space(mf, [0], [norb - 1])
    with pytest.raises(ValueError, match='not aufbau'):
        fock_coupling(mf, mf.mo_coeff @ T, T, mf.mo_energy, space,
                      coupling='bare')
    # the rotation coupling computes no singles energy and is not refused
    fock_coupling(mf, mf.mo_coeff @ T, T, mf.mo_energy, space,
                  coupling='rotation')


def test_static_mf_delta_with_all_blocks_is_its_formula(lows):
    """Spec check 4: with the cross-kind rows, static_mf_delta is
    D_tu = 1/2 sum_e b_te b_ue [1/(eps_t - lam_e) + 1/(eps_u - lam_e)]
    (+ the hole side), evaluated directly, and c = -2 tr(D_hole); the
    cross-kind rows change D."""
    low = lows['pbe']
    space = no_space(low, 2, 3, rotate_occupied=True)
    bare, _ = _coupling(low.mf, space)
    eps = bare.eps_active

    def direct(b, lam):
        n = len(eps)
        out = np.zeros((n, n))
        for t in range(n):
            for u in range(n):
                out[t, u] = 0.5 * sum(
                    b[t, e] * b[u, e] * (1.0 / (eps[t] - lam[e])
                                         + 1.0 / (eps[u] - lam[e]))
                    for e in range(len(lam)))
        return out

    d, c = static_mf_delta(bare)
    hole = direct(bare.b_hole, bare.lam_occupied)
    want = direct(bare.b_particle, bare.lam_virtual) + hole
    assert np.abs(d - want).max() < 1e-12
    assert abs(c + 2.0 * np.trace(hole)) < 1e-12
    same, _ = _coupling(low.mf, space, blocks=SAME_KIND_BLOCKS)
    assert np.abs(static_mf_delta(same)[0] - d).max() > 1e-6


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


# ------------------------------------------------ D_SA over all of A (T3)

EV = 27.211386245988


@pytest.fixture(scope='module')
def h_all(lows):
    """PBE water NO CAS(4,4), both blocks rotated, the bare coupling with
    all four blocks (the default since the cross-kind blocks)."""
    low = lows['pbe']
    return build_effective_hamiltonian(
        low, no_space(low, 2, 2, rotate_occupied=True), screening='crpa',
        delta_coupling='bare')


def _states(h, nroots):
    """(static states, their spin-summed (dm1, dm2)) of the record."""
    st = static_states('pyscf_fci', SolveRequest(
        h.g_eff, h.space['n_orbs'], h.space['n_elec_active'],
        spin_free=True, nroots=nroots, spin=None))
    rdms = [st.engine.rdms(v, st.norb, st.sector, spin=None)
            for v in st.vectors]
    return st, rdms


def _side(gamma, m1, b, lam, k):
    """One widened side of D_SA by its formula (`state_averaged_delta`),
    every direction kept: the occupied (first k) and the virtual orbitals
    each diagonalized on their own, Omega = n^-1/2 V^T M1 V n^-1/2 =
    U w U^T per kind, then D' = 1/2 [Delta'(w_k) + Delta'(w_l)] over the
    orbitals of both kinds."""
    cols, ws = [], []
    for grp in (np.arange(k), np.arange(k, len(gamma))):
        g, m = gamma[np.ix_(grp, grp)], m1[np.ix_(grp, grp)]
        n, v = np.linalg.eigh(0.5 * (g + g.T))
        assert np.all(n > 1e-3)
        s = v / np.sqrt(n)
        w, u = np.linalg.eigh(0.5 * (s.T @ m @ s + (s.T @ m @ s).T))
        full = np.zeros((len(gamma), len(grp)))
        full[grp] = v @ u
        cols.append(full)
        ws.append(w)
    orbitals, w = np.hstack(cols), np.concatenate(ws)
    bp = orbitals.T @ b

    def delta(x):
        return (bp / (x - lam)) @ bp.T

    d = 0.5 * np.array([[delta(w[k])[k, l] + delta(w[l])[k, l]
                         for l in range(len(w))] for k in range(len(w))])
    return orbitals @ d @ orbitals.T


def test_widened_dsa_has_occupied_virtual_elements(h_all):
    """With the cross-kind rows each side covers all of A, so D_SA has
    elements between the active occupied and virtual orbitals; the
    constant is the hole part's alone, -g tr(D_hole)."""
    cp = h_all.hybridization
    st, rdms = _states(h_all, 3)
    d, c = state_averaged_delta(st.h1, st.eri, cp, rdms, h_all.numerics)
    d_h, c_h = state_averaged_delta(
        st.h1, st.eri, replace(cp, b_particle=np.zeros_like(cp.b_particle)),
        rdms, h_all.numerics)
    k = cp.n_act_occ
    print(f'D_SA occupied-virtual block, all blocks: {np.abs(d[:k, k:]).max():.2e}')
    assert np.abs(d[:k, k:]).max() > 1e-6
    assert np.abs(d - d.T).max() < 1e-15
    assert c_h == c != 0.0
    assert c == pytest.approx(-2.0 * np.trace(d_h), abs=1e-14)


def test_widened_dsa_matches_its_formula(h_all):
    """Both sides on all of A: the particle side from the averaged dm1 and
    removal moment, the hole side from 2 - dm1 and the attachment moment,
    summed."""
    cp = h_all.hybridization
    st, rdms = _states(h_all, 3)
    d, c = state_averaged_delta(st.h1, st.eri, cp, rdms, h_all.numerics)
    n = len(cp.eps_active)
    dm1s = [dm1 for dm1, _ in rdms]
    part = _side(np.mean(dm1s, axis=0),
                 np.mean([removal_moment(st.h1, st.eri, *r) for r in rdms], axis=0),
                 cp.b_particle, cp.lam_virtual, cp.n_act_occ)
    hole = _side(np.mean([2.0 * np.eye(n) - x for x in dm1s], axis=0),
                 np.mean([attachment_moment(st.h1, st.eri, *r) for r in rdms],
                         axis=0),
                 cp.b_hole, cp.lam_occupied, cp.n_act_occ)
    print(f'D_SA against its formula, all of A: {np.abs(d - part - hole).max():.1e}')
    assert np.abs(d - part - hole).max() < 1e-12
    assert c == pytest.approx(-2.0 * np.trace(hole), abs=1e-14)


def test_lowdin_with_all_blocks_is_the_pq_spectrum(h_all):
    """Exact Loewdin with every block is the explicit P + Q spectrum of the
    same sides, and differs from it with the same-kind rows only: the
    cross-kind blocks are in the dynamic backends' sectors."""
    h1, eri = _integrals(h_all)
    engine = PyscfFCISolver()
    E, V = engine.roots(h1, eri, 4, (2, 2), nroots=3, spin=None)
    sides = h_all.hybridization.sides()
    assert [kind for kind, _, _, _ in sides] == ['particle', 'hole']
    res = LowdinSolver(engine, sides).refine(h1, eri, 4, (2, 2), E, V)
    e, w = pq_spectrum(h1, eri, 4, (2, 2), sides)
    for x in res.energies:
        j = np.argmin(abs(e - x))
        assert abs(e[j] - x) < 1e-8 and w[j] > 0.5
    k = h_all.hybridization.n_act_occ
    same = [(kind, s, lam, np.where(np.arange(len(b))[:, None] < k,
                                    b if kind == 'hole' else 0.0,
                                    b if kind == 'particle' else 0.0))
            for kind, s, lam, b in sides]
    old = LowdinSolver(engine, same).refine(h1, eri, 4, (2, 2), E, V)
    print(f'Loewdin, all blocks minus same-kind: '
          f'{np.round((res.energies - old.energies) * EV, 5)} eV')
    assert np.abs(res.energies - old.energies).max() > 1e-6


def _remainder_error(h):
    """{static state: sa_remainder minus exact Loewdin (eV)} of the lowest
    three states, and the states flagged 'delta_remainder_large'."""
    prepared = h.prepare_delta(((3, None),))
    out, flags = {}, []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        er = prepared.solve('pyscf_fci', delta_method='sa_remainder',
                            nroots=3, out=out)
        el = h.solve('pyscf_fci', delta_method='lowdin', nroots=3)
    flagged = {_state(f['message']) for f in flags
               if f['flag'] == 'delta_remainder_large'}
    return ({int(s): (er[i] - el[i]) * EV
             for i, s in enumerate(out['static_index'])}, flagged)


def test_sa_remainder_keeps_its_accuracy_with_all_blocks(lows):
    """The widened D_SA does not degrade the remainder method: on every
    root unflagged with either coupling, its error against exact Loewdin
    moves by less than 0.01 eV between the same-kind and all four blocks
    (water/6-31G PBE, canonical occupied NO CAS(4,4): measured 0.042 ->
    0.047 eV on the ground state, whose own error, 0.04 eV with a 0.1 eV
    correction, already misses the 0.01 eV bar unflagged on the old
    coupling; both-rotated spaces have every root flagged)."""
    low = lows['pbe']
    space = no_space(low, 2, 2)
    err = {}
    for blocks in (SAME_KIND_BLOCKS, COUPLING_BLOCKS):
        err[blocks] = _remainder_error(build_effective_hamiltonian(
            low, space, screening='crpa', delta_coupling='bare',
            _blocks=blocks))
    (same, f_same), (every, f_every) = err[SAME_KIND_BLOCKS], err[COUPLING_BLOCKS]
    print(f'sa_remainder minus Loewdin (eV), same-kind {same}, all {every}; '
          f'flagged {sorted(f_same)}, {sorted(f_every)}')
    compared = [s for s in every if s in same and s not in f_same | f_every]
    assert compared
    for s in compared:
        assert abs(every[s] - same[s]) < 0.01, s


def test_widened_sides_without_active_occupied(lows):
    """No active occupied orbital (a (0e, 2o) space) with the bare coupling:
    the hole side exists through 'i_av' alone (an electron enters the
    active virtuals from I), so D_SA is its hole block with its constant;
    with the same-kind blocks there is no hole side and D_SA is zero (no
    electron to remove for the particle side)."""
    low = lows['pbe']
    space = no_space(low, 0, 2, rotate_occupied=True)
    h = {b: build_effective_hamiltonian(low, space, screening='crpa',
                                        delta_coupling='bare', _blocks=b)
         for b in (COUPLING_BLOCKS, SAME_KIND_BLOCKS)}
    every, same = h[COUPLING_BLOCKS], h[SAME_KIND_BLOCKS]
    assert [s[0] for s in every.hybridization.sides()] == ['particle', 'hole']
    assert [s[0] for s in same.hybridization.sides()] == ['particle']
    st, rdms = _states(every, 1)
    d, c = state_averaged_delta(st.h1, st.eri, every.hybridization, rdms,
                                every.numerics)
    assert np.abs(d).max() > 1e-6 and c == pytest.approx(-2.0 * np.trace(d), abs=1e-14)
    d0, c0 = state_averaged_delta(st.h1, st.eri, same.hybridization, rdms,
                                  same.numerics)
    assert c0 == 0.0 and np.array_equal(d0, np.zeros((2, 2)))


# ------------------------------------- delta_blocks and e_singles (T4)

def _pbe_space(lows):
    low = lows['pbe']
    return low, no_space(low, 2, 2, rotate_occupied=True)


def test_delta_blocks_option(lows):
    """delta_blocks='all' (default) | 'same_kind' chooses the blocks the bare
    coupling folds; anything else is refused; with 'rotation' the two are
    the same; _blocks (tests only) overrides it."""
    low, space = _pbe_space(lows)
    h = {b: build_effective_hamiltonian(low, space, screening='crpa',
                                        delta_coupling='bare', delta_blocks=b)
         for b in ('all', 'same_kind')}
    default = build_effective_hamiltonian(low, space, screening='crpa',
                                          delta_coupling='bare')
    assert default.hybridization.blocks == COUPLING_BLOCKS
    assert h['all'].hybridization.blocks == COUPLING_BLOCKS
    assert h['same_kind'].hybridization.blocks == SAME_KIND_BLOCKS
    assert h['all'].diagnostics['fock_coupling']['blocks'] == COUPLING_BLOCKS
    assert (h['same_kind'].diagnostics['fock_coupling']['blocks']
            == SAME_KIND_BLOCKS)
    upper = build_effective_hamiltonian(low, space, screening='crpa',
                                        delta_coupling='bare',
                                        delta_blocks='SAME_KIND')
    assert upper.hybridization.blocks == SAME_KIND_BLOCKS
    with pytest.raises(ValueError, match='delta_blocks'):
        build_effective_hamiltonian(low, space, screening='crpa',
                                    delta_blocks='cross')
    r = {b: build_effective_hamiltonian(low, space, screening='crpa',
                                        delta_blocks=b)
         for b in ('all', 'same_kind')}
    assert np.array_equal(r['all'].hybridization.b_particle,
                          r['same_kind'].hybridization.b_particle)
    assert np.array_equal(r['all'].hybridization.b_hole,
                          r['same_kind'].hybridization.b_hole)
    only = build_effective_hamiltonian(low, space, screening='crpa',
                                       delta_coupling='bare',
                                       delta_blocks='all', _blocks=('av_ev',))
    assert only.hybridization.blocks == ('av_ev',)


def test_e_singles_in_e0_only(lows):
    """The bare coupling's e_singles is in E_0 with Delta (e0), not in the
    decoupled model's constant (e0_without_delta = g_eff[0]), and is the
    diagnostics' and the coupling's."""
    low, space = _pbe_space(lows)
    h = build_effective_hamiltonian(low, space, screening='crpa',
                                    delta_coupling='bare')
    e = h.energies
    print(f'PBE water e_singles {e.e_singles:.6e}')
    assert e.e_singles == h.hybridization.e_singles < 0.0
    assert h.diagnostics['fock_coupling']['e_singles'] == e.e_singles
    assert abs((e.e0 - e.e0_without_delta)
               - (e.e_singles - e.e_c_hybridization)) < 1e-12
    assert h.g_eff[0] == e.e0_without_delta
    out = {}
    h.solve('pyscf_fci', delta_method='lowdin', nroots=1, out=out)
    assert out['e0'] == e.e0


def test_e_singles_only_with_the_bare_coupling(lows):
    """e_singles is 0.0 wherever the bare coupling is not folded: with
    'rotation', with delta=False on a rotated space, on a canonical space
    without a basis; with 'same_kind' it is there."""
    low, space = _pbe_space(lows)
    rotation = build_effective_hamiltonian(low, space, screening='crpa')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        off = build_effective_hamiltonian(low, space, screening='crpa',
                                          delta_coupling='bare', delta=False)
    canonical = build_effective_hamiltonian(
        low, ActiveSpace.from_indices(space.norb, space.nocc, [3, 4], [5, 6]),
        screening='crpa', delta_coupling='bare')
    same = build_effective_hamiltonian(low, space, screening='crpa',
                                       delta_coupling='bare',
                                       delta_blocks='same_kind')
    for h in (rotation, off, canonical):
        assert h.energies.e_singles == 0.0
    assert same.energies.e_singles < 0.0


def test_e_c_hybridization_does_not_depend_on_delta_blocks(lows):
    """e_c_hybridization is the rotation's double counting against e_c_full,
    not a term of the bare F: the same with either block set."""
    low, space = _pbe_space(lows)
    h = {b: build_effective_hamiltonian(low, space, screening='crpa',
                                        delta_coupling='bare', delta_blocks=b)
         for b in ('all', 'same_kind')}
    assert (h['all'].energies.e_c_hybridization
            == h['same_kind'].energies.e_c_hybridization != 0.0)


def test_unrestricted_delta_still_refused(low_u, pair_u):
    """An unrestricted reference on a rotated basis with Delta on stays
    refused, with every block and the bare coupling too."""
    with pytest.raises(NotImplementedError, match='unrestricted.*delta=False'):
        build_effective_hamiltonian(low_u, pair_u, delta_coupling='bare',
                                    delta_blocks='all')


@pytest.fixture(scope='module')
def low_u():
    return run_low_level(unrestricted(OH, 1), method='rpa', mode='casida')


@pytest.fixture(scope='module')
def pair_u(low_u):
    return two_channel_spaces(low_u.mf, random_basis(low_u))
