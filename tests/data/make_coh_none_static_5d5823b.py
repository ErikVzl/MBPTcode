"""The effective Hamiltonian with coh=None and coh='static', frozen at
5d5823b.

    ~/miniconda3/envs/mbpt-ci/bin/python -m tests.data.make_coh_none_static_5d5823b

writes tests/data/coh_none_static_5d5823b.npz from the code as it is; run it
only on code whose None and 'static' builds equal 5d5823b's.
tests/test_downfolding_coh_dynamic.py compares `coh_none_static_snapshot()`
of the current code with it, to the bit: coh='dynamic' adds a branch and
changes nothing of the other two.

Water/6-31G (tests.downfolding_oracle.water), the space of
test_downfolding_coh.py; casida on the exact integrals with crpa, crpa_ph
and mrpa, imagfrequency with crpa; sigma 'averaged' and 'srg'; coh None and
'static': g_eff (E_0, h_eff, v_eff), the energies, vtilde and the COH.
"""
import pathlib
import warnings

import numpy as np

from src.EffectiveHamiltonian.Downfolding import (build_effective_hamiltonian,
                                                  run_low_level)
from src.EffectiveHamiltonian.active_space import ActiveSpace
from tests.downfolding_oracle import water

PATH = pathlib.Path(__file__).with_name('coh_none_static_5d5823b.npz')


def coh_none_static_snapshot():
    """{key: array} of the builds above."""
    mf = water()
    space = ActiveSpace.from_indices(len(mf.mo_energy), 5, [2, 4], [5, 7])
    cases = {'casida': (run_low_level(mf, method='rpa', df=False),
                        ('crpa', 'crpa_ph', 'mrpa')),
             'imagfrequency': (run_low_level(mf, method='rpa',
                                             mode='imagfrequency'),
                               ('crpa',))}
    out = {}
    for mode, (low, screenings) in cases.items():
        for screening in screenings:
            for sigma in ('averaged', 'srg'):
                for coh in (None, 'static'):
                    key = f'{mode}/{screening}/{sigma}/{coh}'
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        ham = build_effective_hamiltonian(
                            low, space, screening=screening, sigma=sigma,
                            coh=coh, diagnostics=('coh',))
                    g = ham.g_eff
                    out[f'{key}/e0'] = np.array([g[0]])
                    out[f'{key}/h_eff'] = np.asarray(g[1])
                    out[f'{key}/v_eff'] = np.asarray(g[2])
                    out[f'{key}/energies'] = np.array(
                        [ham.energies.e0, ham.energies.e_coh_trace])
                    out[f'{key}/coh'] = np.asarray(
                        ham.diagnostics.get('coh', np.zeros(0)))
    return out


if __name__ == '__main__':
    snapshot = coh_none_static_snapshot()
    np.savez(PATH, **snapshot)
    print(f'{PATH}: {len(snapshot)} arrays')
