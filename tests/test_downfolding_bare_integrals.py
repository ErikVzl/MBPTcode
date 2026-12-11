"""The bare integrals of the downfolded Hamiltonian on the mean field's own
density fit, `numerics.downfolding.bare_integrals` ('df', the default, or
'exact').

The bare v on the active orbitals (`two_body.active_eri`), the J and K of
the frozen core (`core.core_jk`) and those of the bare Fock operator of the
coupling (`hybridization.fock_coupling`) are taken from `mf.with_df` under
'df' when the mean field is density fitted, and from the exact four-centre
integrals under 'exact' and for a mean field without a fit.

- The setting: 'df' by default (DOWNFOLDING_BARE_INTEGRALS), 'exact' the
  other choice, anything else refused when the section is built.
- The pieces: `active_eri` with the fit is `with_df.ao2mo` of the active
  orbitals (one block, and the three of two spin channels); `core_jk` with
  the fit is `df_jk.get_jk` of the core densities; `fock_coupling` with the
  fit builds F from `df_jk.get_jk` of the reference density (restricted,
  and one spin of an unrestricted reference). Each is within the fit error
  of the exact one (the bounds below, measured on water/cc-pVDZ and
  OH/cc-pVDZ with cc-pvdz-jkfit).
- The build (`build_effective_hamiltonian`), on the cases of
  tests/bare_integrals_snapshots.py: 'df' against 'exact' within the fit
  error in g_eff, E_0 and the FCI excitation energies; 'exact' identical to
  the code before the setting existed (4ece4f0, from a `git archive` of it
  run in a separate process, tests/archived_tree.py); a mean field without
  a fit gives under 'df' the exact result to the bit; on a density-fitted
  RHF the bare Fock operator on the fit is the SCF's own, so what the
  coupling leaves out is the SCF residual; diagnostics['bare_integrals']
  records what was asked and what was used; and method='hf' takes the
  build's downfolding section, so that its CASCI can be pinned to 'exact'.
"""
import os
import pathlib
import subprocess
import sys
import types

import numpy as np
import pytest
from pyscf import ao2mo, gto, scf
from pyscf.df import df_jk
from pyscf.scf.hf import get_jk

from src.Base.numerics.constants import DOWNFOLDING_BARE_INTEGRALS
from src.Base.numerics.numerics import DownfoldingNumerics, Numerics
from src.EffectiveHamiltonian.Downfolding import (build_effective_hamiltonian,
                                                  run_low_level)
from src.EffectiveHamiltonian.Downfolding.core import core_jk, core_terms
from src.EffectiveHamiltonian.Downfolding.hybridization import (
    COUPLING_BLOCKS, fock_coupling)
from src.EffectiveHamiltonian.Downfolding.two_body import active_eri
from src.EffectiveHamiltonian.active_space import ActiveSpace
from src.EffectiveHamiltonian.orbital_basis import semicanonical_rotation
from tests.archived_tree import require_commit, unpack_commit
from tests.bare_integrals_snapshots import (CASES, WATER, active_space, build,
                                            case_snapshot, low_level,
                                            mean_field, roots)
from tests.no_downfolding import no_space, random_basis

REPO = pathlib.Path(__file__).resolve().parents[1]
BASE_COMMIT = '4ece4f03639f83c6eb29f0d54178b6277dab95c9'
EXACT = Numerics(downfolding={'bare_integrals': 'exact'})
HARTREE_EV = 27.211386245988

#: the fit error of each piece against the exact integrals, Hartree (the
#: largest element), about 1.3 times the largest measured (each test's
#: docstring; cc-pvdz-jkfit, a fit made for J and K, whose MO integrals
#: carry larger errors than an RI basis would leave)
ERI_FIT = 2e-3
JK_FIT = 4e-4
FOCK_FIT = 2e-3
#: the build: the largest element of g_eff[1] and g_eff[2] and of E_0,
#: Hartree, and the largest change of an FCI excitation energy, eV
G_EFF_FIT = 2e-3
E0_FIT = 1e-5
EXCITATION_FIT_EV = 2e-3


# ------------------------------------------------------------ the setting

def test_the_setting():
    """bare_integrals is 'df' by default, from the constants module; 'exact'
    is the other choice; anything else, another spelling included, is
    refused when the section is built (ValueError naming the field)."""
    assert DOWNFOLDING_BARE_INTEGRALS == 'df'
    assert DownfoldingNumerics().bare_integrals == 'df'
    assert Numerics().downfolding.bare_integrals == 'df'
    assert DownfoldingNumerics(bare_integrals='exact').bare_integrals == 'exact'
    for wrong in ('DF', 'Exact', 'cholesky', 'isdf', None, True):
        with pytest.raises(ValueError, match='bare_integrals'):
            DownfoldingNumerics(bare_integrals=wrong)


# ------------------------------------------------------------ the pieces

def _active(mf, idx):
    return mf.mo_coeff[:, idx]


def test_active_eri_on_the_fit():
    """With the mean field's fit, the active integrals are its
    `ao2mo` of the active orbitals (the same numbers), and within the fit
    error of the exact ones; without it they are the exact ones of
    `ao2mo.general`, unchanged. Water/cc-pVDZ RHF on cc-pvdz-jkfit, six
    orbitals around the gap (2-7): measured max |(tu|vw)_df - (tu|vw)| =
    1.6e-3 Eh, on elements up to 0.76 Eh."""
    mf = mean_field('rhf')
    c = _active(mf, [2, 3, 4, 5, 6, 7])
    n = c.shape[1]
    (got,) = active_eri(mf.mol, (c,), with_df=mf.with_df)
    want = mf.with_df.ao2mo((c, c, c, c), compact=False).reshape((n,) * 4)
    assert np.array_equal(got, want)
    (exact,) = active_eri(mf.mol, (c,))
    reference = ao2mo.general(mf.mol, (c, c, c, c),
                              compact=False).reshape((n,) * 4)
    assert np.array_equal(exact, reference)
    err = np.abs(got - exact).max()
    print(f'active_eri, RHF: max |df - exact| = {err:.2e} Eh '
          f'(largest element {np.abs(exact).max():.2f})')
    assert 0.0 < err < ERI_FIT


def test_active_eri_two_channels_on_the_fit():
    """The three blocks (aa, ab, bb) of two spin channels from the fit, each
    `with_df.ao2mo` of its orbitals, within the fit error of the exact ones.
    OH/cc-pVDZ UHF on cc-pvdz-jkfit, four orbitals per spin (2-5): measured
    8.6e-5, 9.0e-5 and 9.4e-5 Eh."""
    mf = mean_field('uhf')
    ca, cb = (c[:, [2, 3, 4, 5]] for c in mf.mo_coeff)
    got = active_eri(mf.mol, (ca, cb), with_df=mf.with_df)
    exact = active_eri(mf.mol, (ca, cb))
    for name, block, ex, (c1, c2) in zip(
            ('aa', 'ab', 'bb'), got, exact, ((ca, ca), (ca, cb), (cb, cb))):
        want = mf.with_df.ao2mo((c1, c1, c2, c2),
                                compact=False).reshape((4,) * 4)
        assert np.array_equal(block, want), name
        err = np.abs(block - ex).max()
        print(f'active_eri, UHF {name}: max |df - exact| = {err:.2e} Eh')
        assert 0.0 < err < ERI_FIT, name


def test_core_on_the_fit():
    """`core_jk` with the fit is `df_jk.get_jk` of the core densities (the
    same numbers), its J and K within the fit error of the exact ones, and
    the `Core` built on them (`core_terms`) within it too: the core Fock
    operator on the active orbitals, and the Hartree and exchange energies
    (e_core has no two-electron integral and is the same number).
    Water/cc-pVDZ RHF, (2, 2) active, three core orbitals: measured J 2.4e-4,
    K 3.0e-4, core Fock 1.9e-5, energies 1.3e-5 Eh; and OH/cc-pVDZ UHF, two
    channels: J 1.6e-4, K 2.6e-4, core Fock 5.7e-6, energies 5.9e-6 Eh."""
    for kind in ('rhf', 'uhf'):
        mf = mean_field(kind)
        if kind == 'rhf':
            mo = (mf.mo_coeff,)
            spaces = (ActiveSpace.from_counts(mf.mo_energy, 5, 2, 2),)
        else:
            mo = tuple(mf.mo_coeff)
            spaces = active_space('uhf')
        dms, j, k = core_jk(mf.mol, mo, spaces, with_df=mf.with_df)
        vj, vk = df_jk.get_jk(mf.with_df, dms, hermi=1)
        weight = 2.0 if kind == 'rhf' else 1.0
        assert np.array_equal(j, weight * sum(vj))
        assert all(np.array_equal(a, b) for a, b in zip(k, vk))
        _, j_ex, k_ex = core_jk(mf.mol, mo, spaces)
        err_j = np.abs(j - j_ex).max()
        err_k = max(np.abs(a - b).max() for a, b in zip(k, k_ex))
        hcore = mf.get_hcore()
        fit = core_terms(mf.mol, hcore, mo, spaces, with_df=mf.with_df)
        exact = core_terms(mf.mol, hcore, mo, spaces)
        err_f = max(np.abs(a - b).max() for a, b in zip(fit.fock, exact.fock))
        err_e = max(abs(fit.e_hartree - exact.e_hartree),
                    abs(fit.e_exchange - exact.e_exchange))
        print(f'core, {kind}: max |J_df - J| = {err_j:.2e}, |K_df - K| = '
              f'{err_k:.2e}, core Fock {err_f:.2e}, energies {err_e:.2e} Eh')
        assert fit.e_core == exact.e_core
        assert 0.0 < err_j < JK_FIT and 0.0 < err_k < JK_FIT
        assert 0.0 < err_f < JK_FIT and err_e < JK_FIT


def _coupling_pair(mf, mo, T, eps, space, spin=None):
    """fock_coupling with the fit and without (exact), coupling='bare'."""
    kw = dict(blocks=COUPLING_BLOCKS, spin=spin, coupling='bare')
    return (fock_coupling(mf, mo, T, eps, space, with_df=mf.with_df, **kw),
            fock_coupling(mf, mo, T, eps, space, **kw))


def _invariants(c):
    """What a `Coupling` means, free of the signs of the eigenvectors U of
    the levels (each column of b is fixed up to its sign): the levels, the
    active diagonal, e_singles, and b b^T and b diag(lam) b^T of each side,
    the zeroth and first moments of Delta's numerator."""
    out = {'lam_virtual': c.lam_virtual, 'lam_occupied': c.lam_occupied,
           'eps_active': c.eps_active, 'e_singles': c.e_singles}
    for side, lam in (('b_particle', c.lam_virtual),
                      ('b_hole', c.lam_occupied)):
        b = np.asarray(getattr(c, side))
        out[side + ' b b^T'] = b @ b.T
        out[side + ' b lam b^T'] = (b * lam) @ b.T
    return out


def _coupling_error(fit, exact):
    """{name: max |fit - exact|} over `_invariants`."""
    a, b = _invariants(fit), _invariants(exact)
    return {k: float(np.abs(np.asarray(a[k]) - np.asarray(b[k])).max())
            for k in a}


def test_fock_coupling_on_the_fit():
    """The bare Fock operator of the coupling with J and K from the fit:
    its levels, active diagonal, e_singles and rows (`_invariants`, the rows
    being fixed up to the sign of each level's eigenvector) within the fit
    error of the exact ones, and without the keyword (positional callers)
    the exact coupling, unchanged. Water/cc-pVDZ PBE0 with the NO CAS(4,4)
    of tests/bare_integrals_snapshots.py, coupling='bare' (every block of
    F): measured at most 6.4e-4 Eh (lam_virtual, its highest levels; b lam
    b^T 2.9e-4, eps_active 5.5e-5, e_singles 1.2e-6)."""
    mf = mean_field('pbe0')
    space = no_space(low_level('pbe0', 'rpa'), 2, 2, rotate_occupied=True)
    T, _ = semicanonical_rotation(space.basis, space, mf.mo_energy)
    fit, exact = _coupling_pair(mf, mf.mo_coeff @ T, T, mf.mo_energy, space)
    plain = fock_coupling(mf, mf.mo_coeff @ T, T, mf.mo_energy, space,
                          COUPLING_BLOCKS, None, 'bare')
    for name in ('b_particle', 'b_hole', 'lam_virtual', 'lam_occupied',
                 'eps_active'):
        assert np.array_equal(getattr(plain, name), getattr(exact, name))
    assert plain.e_singles == exact.e_singles
    err = _coupling_error(fit, exact)
    print(f'fock_coupling, PBE0: max |df - exact| = {err} Eh')
    assert 0.0 < max(err.values()) < FOCK_FIT


def test_fock_coupling_one_spin_on_the_fit():
    """The same for each spin of an unrestricted reference, F^s = h0 +
    J[D_a + D_b] - K[D_s] from the fit: OH/cc-pVDZ UHF, a random rotation
    per spin (tests/no_downfolding.py), (2 | 2) active per spin: measured at
    most 1.05e-3 Eh (b_particle lam b_particle^T of alpha; lam_virtual
    5.9e-4, eps_active 2.8e-4)."""
    mf = mean_field('uhf')
    bases = random_basis(types.SimpleNamespace(mf=mf))
    norb = mf.mo_coeff[0].shape[1]
    for s, (occ, basis) in enumerate(zip(mf.mo_occ, bases)):
        n = int(np.count_nonzero(occ))
        space = ActiveSpace.from_indices(norb, n, [n - 2, n - 1],
                                         [n, n + 1], basis=basis)
        eps = mf.mo_energy[s]
        T, _ = semicanonical_rotation(space.basis, space, eps)
        fit, exact = _coupling_pair(mf, mf.mo_coeff[s] @ T, T, eps, space,
                                    spin=s)
        err = _coupling_error(fit, exact)
        print(f'fock_coupling, UHF spin {s}: max |df - exact| = {err} Eh')
        assert 0.0 < max(err.values()) < FOCK_FIT


# ------------------------------------------------------------ the build

def _excitations_ev(r):
    return (np.asarray(r[1:]) - r[0]) * HARTREE_EV


@pytest.mark.parametrize('case', list(CASES))
def test_df_against_exact(case):
    """The default build ('df') against bare_integrals='exact' on a
    density-fitted mean field: g_eff's one- and two-body parts, E_0 (with
    and without Delta) and the excitation energies of the lowest three FCI
    roots of the default solve within the fit error, and the diagnostic
    says which integrals each used. Measured (g_eff Eh, E_0 Eh, excitation
    energies eV): rhf_no 8.8e-5, 3.2e-6, 1.3e-3; pbe0_bare 6.8e-5, 4.4e-6,
    1.1e-4; uhf 9.4e-5, 1.6e-6, 8.4e-5; hf_casci 1.6e-3, 4.1e-6, 2.9e-4.
    vtilde is the RPA's either way, so the difference of v_eff is that of
    the bare v alone (hf_casci's canonical (tu|vw) carry the error of
    `test_active_eri_on_the_fit`; the NO spaces' elements less)."""
    fit, exact = build(case), build(case, numerics=EXACT)
    assert fit.diagnostics['bare_integrals'] == {
        'requested': 'df', 'used': 'df', 'auxbasis': 'cc-pvdz-jkfit'}
    assert exact.diagnostics['bare_integrals'] == {
        'requested': 'exact', 'used': 'exact', 'auxbasis': None}
    pairs = [(fit.g_eff[1], exact.g_eff[1]), (fit.g_eff[2], exact.g_eff[2])]
    err_g = max(np.abs(np.asarray(a) - np.asarray(b)).max()
                for one, other in pairs
                for a, b in (zip(one, other) if isinstance(one, tuple)
                             else ((one, other),)))
    err_e0 = max(abs(fit.energies.e0 - exact.energies.e0),
                 abs(fit.energies.e0_without_delta
                     - exact.energies.e0_without_delta))
    err_x = np.abs(_excitations_ev(roots(fit))
                   - _excitations_ev(roots(exact))).max()
    print(f'{case}: max |g_eff df - exact| = {err_g:.2e} Eh, E_0 '
          f'{err_e0:.2e} Eh, excitation energies {err_x:.2e} eV')
    assert 0.0 < err_g < G_EFF_FIT
    assert 0.0 < err_e0 < E0_FIT
    assert err_x < EXCITATION_FIT_EV


def test_hf_fock_operator_on_its_own_fit():
    """On a density-fitted RHF the bare Fock operator built on the fit
    ('df') is the SCF's own operator: what the rotation-only coupling leaves
    out, X = F - F_s, is the SCF residual (measured at most 5.2e-9), where
    on exact integrals it is the fit error (1.6e-4, 'av_ev'). The rhf_no
    case, delta_coupling='rotation'."""
    fit = build('rhf_no').diagnostics['fock_coupling']['left_out']
    exact = build('rhf_no', numerics=EXACT).diagnostics['fock_coupling'][
        'left_out']
    print(f'left_out, df: {fit}\nleft_out, exact: {exact}')
    assert max(fit.values()) < 1e-7
    assert max(exact.values()) > 1e-5


@pytest.fixture(scope='module')
def base_snapshots(tmp_path_factory):
    """tests/bare_integrals_snapshots.py run on a `git archive` of
    BASE_COMMIT, in a separate process on this machine, as a dict keyed
    '<case>/<name>'. Skipped where the tree has no history."""
    require_commit(REPO, BASE_COMMIT)
    out = tmp_path_factory.mktemp('bare_integrals_base')
    unpack_commit(REPO, BASE_COMMIT, out.parent / f'{BASE_COMMIT}.tar', out)
    script = out / 'bare_integrals_snapshots.py'
    script.write_text(
        (REPO / 'tests' / 'bare_integrals_snapshots.py').read_text())
    npz = out / 'snapshots.npz'
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    proc = subprocess.run([sys.executable, str(script), str(npz)],
                          cwd=str(out), capture_output=True, text=True,
                          env=env)
    assert proc.returncode == 0, proc.stderr
    return dict(np.load(npz))


@pytest.mark.parametrize('case', list(CASES))
def test_exact_is_the_code_before_the_setting(base_snapshots, case):
    """bare_integrals='exact' is the code of 4ece4f0, whose bare integrals
    were always exact: every array of the case (g_eff, E_0, the coupling,
    the FCI roots) the same to 1e-12 Eh; measured to the bit (0.0), one
    code path on one machine."""
    got = case_snapshot(case, numerics=EXACT)
    prefix = f'{case}/'
    keys = sorted(k[len(prefix):] for k in base_snapshots
                  if k.startswith(prefix))
    assert sorted(got) == keys
    worst = max(float(np.abs(got[k] - base_snapshots[prefix + k]).max())
                if np.size(got[k]) else 0.0 for k in keys)
    print(f'{case}: max |exact - {BASE_COMMIT[:7]}| = {worst:.1e}')
    assert worst <= 1e-12


def test_no_fit_is_exact():
    """A mean field without a density fit keeps the exact integrals under
    'df', the default: the build is the one with 'exact' to the bit, and the
    diagnostic says 'exact' was used. Water/cc-pVDZ RHF without a fit,
    casida RPA (its df=True takes the exact eigendecomposition there), the
    NO CAS(4,4) with both blocks rotated, so the core, the active integrals
    and the coupling are all built."""
    mol = gto.M(atom=WATER, basis='cc-pvdz', cart=False, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol, mf.verbose = 1e-11, 0
    mf.kernel()
    assert getattr(mf, 'with_df', None) is None
    low = run_low_level(mf, method='rpa', mode='casida',
                        natural_orbitals=True)
    space = no_space(low, 2, 2, rotate_occupied=True)
    default = build_effective_hamiltonian(low, space, screening='crpa')
    exact = build_effective_hamiltonian(low, space, screening='crpa',
                                        numerics=EXACT)
    assert default.diagnostics['bare_integrals'] == {
        'requested': 'df', 'used': 'exact', 'auxbasis': None}
    assert default.energies == exact.energies
    for part in (0, 1, 2):
        assert np.array_equal(default.g_eff[part], exact.g_eff[part])
    for name in ('b_particle', 'b_hole', 'lam_virtual', 'lam_occupied',
                 'eps_active'):
        assert np.array_equal(getattr(default.hybridization, name),
                              getattr(exact.hybridization, name)), name


def test_hf_takes_the_build_settings():
    """method='hf' takes a Numerics that differs from the defaults in the
    downfolding and layout sections, the settings the general layer and the
    Delta solvers read (bare_integrals among them): its CASCI on a
    density-fitted mean field is the fitted one by default and the exact one
    with bare_integrals='exact'. Any other section is refused, as on the
    RPA record (NumericsMismatch, naming the field)."""
    low = low_level('rhf', 'hf')
    assert low.settings(EXACT) is EXACT
    h = build('hf_casci', numerics=EXACT)
    assert h.numerics is EXACT
    assert h.diagnostics['bare_integrals']['used'] == 'exact'
    with pytest.raises(ValueError, match='quadrature.npade'):
        low.settings(Numerics(quadrature={'npade': 12}))


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v', '-s']))
