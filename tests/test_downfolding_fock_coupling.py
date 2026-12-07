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

from tests.archived_tree import require_commit, unpack_commit
from tests.fock_coupling_snapshots import case_snapshot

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
    (Brillouin holds to convergence), so the energies move within it and
    the static Hamiltonian not at all."""
    got = case_snapshot('hf_bare')
    for key in ('e_active_lowdin', 'e_active_remainder', 'e0', 'dsa_c'):
        assert np.abs(got[key] - base_snapshots['hf_bare/' + key]).max() < 1e-10, key
    assert np.array_equal(got['g_eff_1'], base_snapshots['hf_bare/g_eff_1'])
