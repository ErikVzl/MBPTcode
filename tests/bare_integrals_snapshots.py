"""What `numerics.downfolding.bare_integrals='exact'` must leave alone, as
arrays to compare with the same snapshot of the code before the setting
existed (4ece4f0, the head of downfolding, whose bare integrals were always
the exact four-centre ones).

    python bare_integrals_snapshots.py OUT.npz

writes every case of the code it imports into OUT.npz.
tests/test_downfolding_bare_integrals.py copies this file into a `git
archive` of 4ece4f0 (tests/archived_tree.py), runs it there, and compares
with the snapshots of the current code built with bare_integrals='exact', on
the same machine, so no platform's rounding is frozen into a file.
Everything it calls exists at 4ece4f0.

Every mean field is density fitted (pyscf's default auxiliary basis for
cc-pVDZ, cc-pvdz-jkfit), the case where 'df', the default, differs:

- 'rhf_no': water/cc-pVDZ RHF, casida RPA with natural orbitals, the NO
  CAS(4,4) with both blocks rotated (a coupling with a particle and a hole
  side), screening 'crpa';
- 'pbe0_bare': the same on PBE0, delta_coupling='bare' (the coupling, the
  levels and e_singles from the bare Fock operator);
- 'uhf': OH/cc-pVDZ UHF, casida RPA, a canonical pair of active spaces,
  screening 'crpa' (the three two-body blocks and both core Fock operators);
- 'hf_casci': water/cc-pVDZ RHF, method='hf' (CASCI), canonical CAS(4,4).

Per case: g_eff, E_0 with and without Delta, the coupling's rows, levels,
active diagonal and e_singles where there is one, and the lowest three
roots of the default solve.
"""
import sys
import warnings

import numpy as np
from pyscf import dft, gto, scf

from src.EffectiveHamiltonian.Downfolding import (build_effective_hamiltonian,
                                                  run_low_level)
from src.EffectiveHamiltonian.active_space import ActiveSpace
from tests.no_downfolding import no_space

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
OH = 'O 0 0 0; H 0 0 0.97'

#: case -> (mean field, method, active space, build options)
CASES = {'rhf_no': ('rhf', 'rpa', 'no', {'screening': 'crpa'}),
         'pbe0_bare': ('pbe0', 'rpa', 'no', {'screening': 'crpa',
                                             'delta_coupling': 'bare'}),
         'uhf': ('uhf', 'rpa', 'canonical', {'screening': 'crpa'}),
         'hf_casci': ('rhf', 'hf', 'canonical', {})}
_MFS, _LOWS = {}, {}


def mean_field(kind):
    """The density-fitted mean field `kind` ('rhf', 'pbe0': water/cc-pVDZ;
    'uhf': OH/cc-pVDZ, one unpaired electron), converged once per process."""
    if kind not in _MFS:
        if kind == 'uhf':
            mol = gto.M(atom=OH, basis='cc-pvdz', spin=1, cart=False,
                        verbose=0)
            mf = scf.UHF(mol).density_fit()
            mf.conv_tol = 1e-10
        else:
            mol = gto.M(atom=WATER, basis='cc-pvdz', cart=False, verbose=0)
            mf = (scf.RHF(mol) if kind == 'rhf'
                  else dft.RKS(mol, xc='pbe0')).density_fit()
            mf.conv_tol = 1e-11
        mf.verbose = 0
        mf.kernel()
        assert mf.converged, kind
        _MFS[kind] = mf
    return _MFS[kind]


def low_level(kind, method):
    """The low-level result of `method` on mean_field(kind): casida RPA,
    with natural orbitals on a restricted reference."""
    key = (kind, method)
    if key not in _LOWS:
        mf = mean_field(kind)
        if method == 'hf':
            _LOWS[key] = run_low_level(mf, method='hf')
        else:
            _LOWS[key] = run_low_level(mf, method='rpa', mode='casida',
                                       natural_orbitals=kind != 'uhf')
    return _LOWS[key]


def active_space(case):
    """The active space of `case`: the NO CAS(4,4) with both blocks rotated,
    or the canonical CAS(4,4) (a pair, (3 + 2 | 2) per spin, for UHF)."""
    kind, method, space, _ = CASES[case]
    low = low_level(kind, method)
    mf = low.mf
    if space == 'no':
        return no_space(low, 2, 2, rotate_occupied=True)
    if kind == 'uhf':
        norb = mf.mo_coeff[0].shape[1]
        n_a, n_b = (int(np.count_nonzero(o)) for o in mf.mo_occ)
        return (ActiveSpace.from_indices(norb, n_a, [n_a - 2, n_a - 1],
                                         [n_a, n_a + 1]),
                ActiveSpace.from_indices(norb, n_b, [n_b - 2, n_b - 1],
                                         [n_b, n_b + 1]))
    return ActiveSpace.from_counts(mf.mo_energy, int(mf.mol.nelectron // 2),
                                   2, 2)


def build(case, **options):
    """build_effective_hamiltonian of `case` with its build options and
    `options` (e.g. numerics=...), warnings silenced."""
    kind, method, _, base = CASES[case]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return build_effective_hamiltonian(low_level(kind, method),
                                           active_space(case),
                                           **{**base, **options})


def roots(h, nroots=3):
    """The lowest `nroots` totals of h's default solve (pyscf FCI)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.asarray(h.solve('pyscf_fci', nroots=nroots), dtype=float)


def _blocks(name, value):
    """{name_i: block} of a tuple of spin blocks, {name: array} otherwise."""
    if isinstance(value, tuple):
        return {f'{name}_{i}': np.asarray(b) for i, b in enumerate(value)}
    return {name: np.asarray(value)}


def case_snapshot(case, **options):
    """The arrays of one case; `options` go to the build (the current code
    passes numerics with bare_integrals='exact')."""
    h = build(case, **options)
    e = h.energies
    out = {'g_eff_0': np.asarray(h.g_eff[0], dtype=float),
           **_blocks('g_eff_1', h.g_eff[1]), **_blocks('g_eff_2', h.g_eff[2]),
           'e0': np.asarray(e.e0, dtype=float),
           'e0_without_delta': np.asarray(e.e0_without_delta, dtype=float),
           'roots': roots(h)}
    c = h.hybridization
    if c is not None:
        out.update({'b_particle': np.asarray(c.b_particle),
                    'b_hole': np.asarray(c.b_hole),
                    'lam_virtual': np.asarray(c.lam_virtual),
                    'lam_occupied': np.asarray(c.lam_occupied),
                    'eps_active': np.asarray(c.eps_active),
                    'e_singles': np.asarray(c.e_singles, dtype=float)})
    return out


def snapshots():
    """Every case at its base options, keyed '<case>/<name>'."""
    return {f'{case}/{k}': v for case in CASES
            for k, v in case_snapshot(case).items()}


if __name__ == '__main__':
    np.savez(sys.argv[1], **snapshots())
