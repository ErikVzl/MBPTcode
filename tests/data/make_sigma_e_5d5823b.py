"""Sigma_bar^E, its checks and their warnings, frozen at 5d5823b.

    ~/miniconda3/envs/mbpt-ci/bin/python -m tests.data.make_sigma_e_5d5823b

writes tests/data/sigma_e_5d5823b.npz from the code as it is; run it only on
the code of 5d5823b (or a commit that does not touch Sigma^E). coh='dynamic'
generalizes the pole checks and the imaginary-axis samples of Sigma^E to
other internal orbitals; tests/test_downfolding_coh_dynamic.py compares
`sigma_e_snapshot()` of the current code with this file, to the bit.

Water/6-31G (tests.downfolding_oracle.water) on casida (exact integrals)
and imagfrequency; the space of test_downfolding_coh.py and the `near`
space of test_downfolding_sigma.py (orbital 12 near the window's edge);
sigma 'srg' and 'averaged': Sigma_bar^E, pole_window, the 'sigma_poles'
and 'sigma_continuation' records, and the text of every warning raised.
"""
import pathlib
import warnings

import numpy as np

from src.EffectiveHamiltonian.Downfolding import run_low_level
from src.EffectiveHamiltonian.Downfolding.methods import rpa
from src.EffectiveHamiltonian.active_space import ActiveSpace
from tests.downfolding_oracle import water

PATH = pathlib.Path(__file__).with_name('sigma_e_5d5823b.npz')

SPACES = {'space': ([2, 4], [5, 7]), 'near': ([3, 4], [5, 6, 12])}


def _floats(value):
    """A record entry as a float array: None -> nan, tuples flattened."""
    if value is None:
        return np.array([np.nan])
    return np.asarray(value, dtype=float).ravel()


def sigma_e_snapshot():
    """{key: array} of everything Sigma^E gives on the cases above."""
    mf = water()
    lows = {'casida': run_low_level(mf, method='rpa', df=False),
            'imagfrequency': run_low_level(mf, method='rpa',
                                           mode='imagfrequency')}
    norb = len(mf.mo_energy)
    out = {}
    for mode, low in lows.items():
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


if __name__ == '__main__':
    snapshot = sigma_e_snapshot()
    np.savez(PATH, **snapshot)
    print(f'{PATH}: {len(snapshot)} arrays')
    for key, value in snapshot.items():
        if key.endswith('/warnings'):
            print(key, [w[:70] for w in value])
