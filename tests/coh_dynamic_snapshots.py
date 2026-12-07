"""What coh='dynamic' must leave alone, as arrays to compare to the bit with
the same snapshot of the code before it (5d5823b).

    python coh_dynamic_snapshots.py OUT.npz

writes both snapshots of the code it imports into OUT.npz.
tests/test_downfolding_coh_dynamic.py copies this file into a `git archive`
of 5d5823b (tests/archived_tree.py), runs it there, and compares with the
snapshots of the current code on the same machine, so no platform's
rounding is frozen into a file. Everything it calls exists at 5d5823b.

- `sigma_e_snapshot`: Sigma_bar^E, pole_window, the 'sigma_poles' and
  'sigma_continuation' records and the text of every warning, for
  water/6-31G (tests.downfolding_oracle.water) on casida (exact integrals)
  and imagfrequency, the space of test_downfolding_coh.py and the `near`
  space of test_downfolding_sigma.py, sigma 'srg' and 'averaged'.
  coh='dynamic' generalizes these checks and samples to other internal
  orbitals.
- `coh_none_static_snapshot`: the effective Hamiltonian with coh=None and
  coh='static' (g_eff, E_0, e_coh_trace, the COH), casida crpa, crpa_ph
  and mrpa, imagfrequency crpa, both sigma forms.
"""
import sys
import warnings

import numpy as np

from src.EffectiveHamiltonian.Downfolding import (build_effective_hamiltonian,
                                                  run_low_level)
from src.EffectiveHamiltonian.Downfolding.methods import rpa
from src.EffectiveHamiltonian.active_space import ActiveSpace
from tests.downfolding_oracle import water

SPACES = {'space': ([2, 4], [5, 7]), 'near': ([3, 4], [5, 6, 12])}


def _floats(value):
    """A record entry as a float array: None -> nan, tuples flattened."""
    if value is None:
        return np.array([np.nan])
    return np.asarray(value, dtype=float).ravel()


def _lows(mf):
    return {'casida': run_low_level(mf, method='rpa', df=False),
            'imagfrequency': run_low_level(mf, method='rpa',
                                           mode='imagfrequency')}


def sigma_e_snapshot():
    """{key: array} of Sigma^E and its checks on the cases above."""
    mf = water()
    norb = len(mf.mo_energy)
    out = {}
    for mode, low in _lows(mf).items():
        for name, (occ, vir) in SPACES.items():
            space = ActiveSpace.from_indices(norb, 5, occ, vir)
            out[f'{mode}/{name}/window'] = _floats(rpa.pole_window(low, space))
            for sigma in ('srg', 'averaged'):
                key = f'{mode}/{name}/{sigma}'
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    sigmas, checks = rpa._environment_self_energy(
                        low, space, sigma)
                out[f'{key}/sigma_bar'] = sigmas[0].sigma_bar
                for field, value in checks['sigma_poles'].items():
                    out[f'{key}/sigma_poles/{field}'] = _floats(value)
                if 'sigma_continuation' in checks:
                    out[f'{key}/sigma_continuation'] = _floats(
                        checks['sigma_continuation'])
                out[f'{key}/warnings'] = np.array(
                    [f'{w.category.__name__}: {w.message}' for w in caught]
                    or [''])
    return out


def coh_none_static_snapshot():
    """{key: array} of the builds with coh=None and coh='static'."""
    mf = water()
    space = ActiveSpace.from_indices(len(mf.mo_energy), 5, [2, 4], [5, 7])
    lows = _lows(mf)
    cases = {'casida': ('crpa', 'crpa_ph', 'mrpa'),
             'imagfrequency': ('crpa',)}
    out = {}
    for mode, screenings in cases.items():
        for screening in screenings:
            for sigma in ('averaged', 'srg'):
                for coh in (None, 'static'):
                    key = f'{mode}/{screening}/{sigma}/{coh}'
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        ham = build_effective_hamiltonian(
                            lows[mode], space, screening=screening,
                            sigma=sigma, coh=coh, diagnostics=('coh',))
                    g = ham.g_eff
                    out[f'{key}/e0'] = np.array([g[0]])
                    out[f'{key}/h_eff'] = np.asarray(g[1])
                    out[f'{key}/v_eff'] = np.asarray(g[2])
                    out[f'{key}/energies'] = np.array(
                        [ham.energies.e0, ham.energies.e_coh_trace])
                    out[f'{key}/coh'] = np.asarray(
                        ham.diagnostics.get('coh', np.zeros(0)))
    return out


def snapshots():
    """Both snapshots, keyed 'sigma_e/...' and 'none_static/...'."""
    out = {f'sigma_e/{k}': v for k, v in sigma_e_snapshot().items()}
    out.update({f'none_static/{k}': v
                for k, v in coh_none_static_snapshot().items()})
    return out


if __name__ == '__main__':
    np.savez(sys.argv[1], **snapshots())
