"""What the complete Fock coupling (delta_blocks) must leave alone, as arrays
to compare with the same snapshot of the code before it (e08c37a, the head of
coh-dynamic).

    python fock_coupling_snapshots.py OUT.npz

writes every case of the code it imports into OUT.npz.
tests/test_downfolding_fock_coupling.py copies this file into a `git archive`
of e08c37a (tests/archived_tree.py), runs it there, and compares with the
snapshots of the current code on the same machine, so no platform's rounding
is frozen into a file. Everything it calls exists at e08c37a.

Water/6-31G (tests.no_downfolding.water, exact integrals), casida RPA with
natural orbitals, the NO CAS(4,4) with both blocks rotated (a coupling with a
particle and a hole side), screening 'crpa':

- 'hf_rotation': RHF, delta_coupling='rotation' (the cross-kind blocks of
  F_s are zero by construction: bit-identical with all blocks folded);
- 'hf_bare': RHF, 'bare' (the cross-kind blocks are the SCF residual: equal
  within it, not to the bit);
- 'pbe_bare_same': PBE, 'bare', the two same-kind blocks only (`_blocks`,
  at the base the default; delta_blocks='same_kind' once it exists).

Per case: g_eff, the coupling's rows, levels and active diagonal, D_SA of
the lowest three states, the active energies of exact Loewdin and of the
remainder method (nroots 3), and E_0 with and without Delta.
"""
import sys
import warnings

import numpy as np

from src.EffectiveHamiltonian.Downfolding import (build_effective_hamiltonian,
                                                  run_low_level)
from tests.no_downfolding import no_space, water

#: case -> (reference, build options at the base)
CASES = {'hf_rotation': ('hf', {'delta_coupling': 'rotation'}),
         'hf_bare': ('hf', {'delta_coupling': 'bare'}),
         'pbe_bare_same': ('pbe', {'delta_coupling': 'bare',
                                   '_blocks': ('av_ev', 'ao_i')})}
STATES = ((3, None),)
_LOWS = {}


def _low(xc):
    if xc not in _LOWS:
        _LOWS[xc] = run_low_level(water(xc), method='rpa', mode='casida',
                                  natural_orbitals=True)
    return _LOWS[xc]


def case_snapshot(case, extras=False, **override):
    """The arrays of one case; `override` replaces build options (None drops
    one), e.g. _blocks=None, delta_blocks='same_kind'. extras (the current
    code only): also 'e_singles', which the base has not."""
    xc, options = CASES[case]
    options = {k: v for k, v in {**options, **override}.items()
               if v is not None}
    low = _low(xc)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        h = build_effective_hamiltonian(
            low, no_space(low, 2, 2, rotate_occupied=True), screening='crpa',
            **options)
        prepared = h.prepare_delta(STATES)
        lowdin, remainder = {}, {}
        h.solve('pyscf_fci', delta_method='lowdin', nroots=3, out=lowdin)
        prepared.solve('pyscf_fci', delta_method='sa_remainder', nroots=3,
                       out=remainder)
    c = h.hybridization
    d, const = prepared.hybridization.d_sa
    e = h.energies
    more = {'e_singles': np.asarray(e.e_singles, dtype=float)} if extras else {}
    return {**more,
            'g_eff_0': np.asarray(h.g_eff[0], dtype=float),
            'g_eff_1': np.asarray(h.g_eff[1]),
            'g_eff_2': np.asarray(h.g_eff[2]),
            'b_particle': np.asarray(c.b_particle),
            'b_hole': np.asarray(c.b_hole),
            'lam_virtual': np.asarray(c.lam_virtual),
            'lam_occupied': np.asarray(c.lam_occupied),
            'eps_active': np.asarray(c.eps_active),
            'dsa_d': np.asarray(d), 'dsa_c': np.asarray(const, dtype=float),
            'e_active_lowdin': np.asarray(lowdin['e_active']),
            'e_active_remainder': np.asarray(remainder['e_active']),
            'e0': np.asarray(e.e0, dtype=float),
            'e0_without_delta': np.asarray(e.e0_without_delta, dtype=float),
            'e_c_hybridization': np.asarray(e.e_c_hybridization, dtype=float)}


def snapshots():
    """Every case at its base options, keyed '<case>/<name>'."""
    return {f'{case}/{k}': v for case in CASES
            for k, v in case_snapshot(case).items()}


if __name__ == '__main__':
    np.savez(sys.argv[1], **snapshots())
