"""The frequency-dependent Coulomb hole of the active lines,
`downfold(..., coh='dynamic')` (spec: design-notes
specs/2026-12-07-coh-dynamic-spec.md).

With Sigma_bar^E (dc='hartree') the CI's v_eff = W^R(0) gives every active
line its screened exchange; the one-body term iG^A vt^eff of the paper's
Appendix A, with the dynamic W^R(omega) put back, is

    B_tu = 1/2 [S_tu(eps_t) + S_tu(eps_u)],
    S_tu(e) = sum_{p in A, n} w^R_ntp w^R_nup / (e - eps_p + sgn_p Omega^R_n)
              + sum_{p in A_occ} vt_(tp|pu),

the pole sum of iG^A (W^R - v) over the residual modes and the active
orbitals, minus the SEX the CI already holds (vt = -2 sum_n w w / Omega_n).
Its fast-mode limit is coh='static', 1/2 sum_{p in A} vt_(tp|pu).
"""
import os
import pathlib
import subprocess
import sys
import warnings

import numpy as np
import pytest

from src.Base.numerics.constants import DOWNFOLDING_CONTINUATION_MARGIN
from src.Base.numerics.numerics import DownfoldingNumerics, Numerics
from src.EffectiveHamiltonian.Downfolding import (build_effective_hamiltonian,
                                                  run_low_level)
from src.EffectiveHamiltonian.Downfolding.methods import rpa
from src.EffectiveHamiltonian.active_space import ActiveSpace
from src.EffectiveHamiltonian.orbital_basis import (OrbitalBasis,
                                                    natural_orbital_basis,
                                                    orbitals_source,
                                                    semicanonical_rotation)
from tests.archived_tree import require_commit, unpack_commit
from tests.coh_dynamic_snapshots import (coh_none_static_snapshot,
                                         sigma_e_snapshot)
from tests.downfolding_oracle import water
from tests.gw_density_routes import mean_field as nh3_mean_field
from tests.isdf_test_grid import g1_numerics
from tests.no_downfolding import water as water_mf


def _quiet(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return f(*args, **kwargs)


def _space(rhf):
    return ActiveSpace.from_indices(len(rhf.mo_energy), 5, [2, 4], [5, 7])


def _half_trace(v):
    a = 0.5 * np.einsum('tppu->tu', v)
    return 0.5 * (a + a.T)


def _sex(v, k):
    """sum_{p in A_occ} vt_(tp|pu), the k active occupied orbitals first."""
    return np.einsum('tppu->tu', v[:, :k, :k, :])


@pytest.fixture(scope='module')
def wat():
    rhf = water()
    return rhf, run_low_level(rhf, method='rpa', df=False)


REPO = pathlib.Path(__file__).resolve().parents[1]
# the commit before coh='dynamic': what Sigma^E, coh=None and coh='static'
# gave there is what they must still give
BASE_COMMIT = '5d5823b71ab0fc43e8e3e708e0f42f482f68b63b'


@pytest.fixture(scope='module')
def base_snapshots(tmp_path_factory):
    """tests/coh_dynamic_snapshots.py run on a `git archive` of
    BASE_COMMIT, in a separate process on this machine (the same BLAS and
    threads as the current code's snapshot it is compared with), as a dict
    keyed 'sigma_e/...' and 'none_static/...'. Skipped where the tree has
    no history (tests/archived_tree.py)."""
    require_commit(REPO, BASE_COMMIT)
    out = tmp_path_factory.mktemp('coh_dynamic_base')
    unpack_commit(REPO, BASE_COMMIT, out.parent / f'{BASE_COMMIT}.tar', out)
    script = out / 'coh_dynamic_snapshots.py'
    script.write_text((REPO / 'tests' / 'coh_dynamic_snapshots.py').read_text())
    npz = out / 'snapshots.npz'
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    proc = subprocess.run([sys.executable, str(script), str(npz)],
                          cwd=str(out), capture_output=True, text=True,
                          env=env)
    assert proc.returncode == 0, proc.stderr
    return dict(np.load(npz))


def _equal_to_base(got, base, prefix):
    keys = sorted(k[len(prefix):] for k in base if k.startswith(prefix))
    assert sorted(got) == keys
    for key, value in got.items():
        assert np.array_equal(value, base[prefix + key],
                              equal_nan=value.dtype.kind == 'f'), key


def test_sigma_e_unchanged_since_5d5823b(base_snapshots):
    """Sigma_bar^E, pole_window, the 'sigma_poles' and 'sigma_continuation'
    records and the text of every warning, on casida and imagfrequency,
    equal to the bit to what the same code gives at 5d5823b
    (tests/coh_dynamic_snapshots.py): the generalization of the checks and
    samples to other internal orbitals leaves Sigma^E alone."""
    _equal_to_base(sigma_e_snapshot(), base_snapshots, 'sigma_e/')


def test_active_window_is_the_active_levels_shifted_by_omega(wat):
    """With the active orbitals as the internal ones (coh='dynamic') the
    pole-free window is (max eps_{A_occ} - Omega_min, min eps_{A_vir} +
    Omega_min), at the Omega_min given."""
    rhf, low = wat
    chans = rpa._channels(low, _space(rhf))
    (lo, hi), = rpa._windows(low, chans, internal='act', omega_min=0.3)
    eps = low.eps
    assert lo == eps[[2, 4]].max() - 0.3 and hi == eps[[5, 7]].min() + 0.3


@pytest.mark.parametrize('df', [False, True])
def test_residual_modes_reproduce_vtilde(df):
    """The residual RPA's modes (the active ph pairs deleted from A + B,
    diagonalized) give back the static correction of the w = 0 Cholesky
    route: -2 sum_n w_ntu w_nvw / Omega_n = vt, on the exact integrals and
    on the density-fitted ones. They lie above the full RPA's lowest mode
    (Cauchy interlacing: the residual matrix is a principal submatrix)."""
    rhf = water()
    low = run_low_level(rhf, method='rpa', df=df)
    space = _space(rhf)
    chans = rpa._channels(low, space)
    modes = rpa._residual_modes(low, chans)
    (w,) = modes.residues
    vt = rpa.screening_correction(low, space, 'crpa')
    pole = -2.0 * np.einsum('ntu,nvw,n->tuvw', w, w, 1.0 / modes.omega)
    assert w.shape == (len(modes.omega), 4, 4)
    assert np.all(np.diff(modes.omega) >= 0) and modes.omega[0] > 0
    assert np.abs(pole - vt).max() < 1e-10
    assert modes.omega[0] >= low.omega.min() - 1e-12


@pytest.mark.parametrize('screening', ['crpa', 'crpa_ph'])
def test_fast_modes_give_the_static_hole(wat, screening):
    """Check 1: with the residual modes pushed to infinity at fixed
    W^R(0) (Omega -> lam Omega, w -> sqrt(lam) w, so vt stays) the pole sum
    plus the SEX removal tends to the static hole 1/2 sum_p vt_(tp|pu), in
    both forms; for crpa_ph with the residues masked to ph pairs, as its vt
    is."""
    rhf, low = wat
    space = _space(rhf)
    chans = rpa._channels(low, space)
    modes = rpa._residual_modes(low, chans)
    (w,), om = modes.residues, modes.omega
    if screening == 'crpa_ph':
        w = w * rpa._ph_pair_mask(chans[0])[None]
    vt = rpa.screening_correction(low, space, screening)
    e, occ = low.eps[space.act], np.array([True, True, False, False])
    lam = 1e6
    for sigma in ('averaged', 'srg'):
        b = rpa._coh_pole_sum(np.sqrt(lam) * w, e, e, occ, lam * om, sigma,
                              500.0) + _sex(vt, 2)
        a = _half_trace(vt)
        assert np.abs(b - a).max() < 1e-5 * np.abs(a).max()


def test_every_orbital_active_gives_zero(wat):
    """Check 2: with every orbital active W^R = v at every frequency, and B
    is zero exactly, nothing built."""
    rhf, low = wat
    n = len(rhf.mo_energy)
    full = ActiveSpace.from_indices(n, 5, list(range(5)), list(range(5, n)))
    terms = _quiet(rpa.downfold, low, full, sigma='averaged', coh='dynamic')
    assert np.array_equal(terms.coh[0], np.zeros((n, n)))


def test_bare_screening_gives_zero(wat):
    rhf, low = wat
    terms = _quiet(rpa.downfold, low, _space(rhf), screening='bare',
                   sigma='averaged', coh='dynamic')
    assert np.array_equal(terms.coh[0], np.zeros((4, 4)))


@pytest.mark.parametrize('screening', ['crpa', 'crpa_ph'])
def test_dynamic_is_symmetric_and_its_parts_add_up(wat, screening):
    """Check 7: B is symmetric, the dynamic part plus the SEX removed, and
    the static hole A of the same vt is recorded next to it."""
    rhf, low = wat
    space = _space(rhf)
    t = _quiet(rpa.downfold, low, space, screening=screening,
               sigma='averaged', coh='dynamic',
               diagnostics=('coh', 'coh_static', 'coh_parts'))
    (b,) = t.coh
    assert np.allclose(b, b.T, atol=1e-14)
    assert np.array_equal(t.diagnostics['coh'], b)
    parts = t.diagnostics['coh_parts']
    assert np.allclose(parts['dynamic'] + parts['sex'], b, atol=1e-14)
    (vt,) = t.vtilde
    assert np.allclose(parts['sex'], _sex(vt, 2), atol=1e-14)
    assert np.allclose(t.diagnostics['coh_static'], _half_trace(vt),
                       atol=1e-14)


def test_refusals(wat):
    """Check 8: no sigma (ValueError, as for 'static'); mRPA, which has no
    W^R(omega); a rotated basis on casida, which has no residual modes
    there; space-time, not built."""
    rhf, low = wat
    with pytest.raises(ValueError, match='sigma'):
        rpa.downfold(low, _space(rhf), coh='dynamic')
    with pytest.raises(NotImplementedError, match='mRPA'):
        _quiet(rpa.downfold, low, _space(rhf), screening='mrpa',
               sigma='averaged', coh='dynamic')
    no = run_low_level(water_mf('hf', df=True), method='rpa',
                       natural_orbitals=True)
    nocc, norb = no.nocc, len(no.eps)
    rotated = ActiveSpace.from_indices(norb, nocc, [nocc - 1], [nocc, nocc + 1],
                                       basis=natural_orbital_basis(no))
    with pytest.raises(NotImplementedError, match="mode='imagfrequency'"):
        _quiet(rpa.downfold, no, rotated, sigma='averaged', coh='dynamic')
    # the public function refuses too, not only downfold
    vt = rpa._two_body_blocks(rpa.screening_correction(no, rotated, 'crpa'),
                              rpa._channels(no, rotated))
    with pytest.raises(NotImplementedError, match="mode='imagfrequency'"):
        _quiet(rpa.dynamic_coulomb_hole, no, rotated, 'crpa', 'averaged', vt)
    with pytest.raises(NotImplementedError, match='mRPA'):
        _quiet(rpa.dynamic_coulomb_hole, low, _space(rhf), 'mrpa',
               'averaged', (np.zeros((4,) * 4),))
    nh3 = nh3_mean_field('HF')
    st = _quiet(run_low_level, nh3, method='rpa', mode='space-time',
                numerics=g1_numerics(nh3))
    with pytest.raises(NotImplementedError, match='space-time'):
        _quiet(rpa.downfold, st, ActiveSpace.from_indices(29, 5, [4], [5]),
               sigma='averaged', coh='dynamic')


def test_none_and_static_unchanged(base_snapshots):
    """Check 9: the builds with coh=None and coh='static' (casida crpa,
    crpa_ph, mrpa; imagfrequency crpa; srg and averaged) equal to the bit
    what the same code gives at 5d5823b, before coh='dynamic'
    (tests/coh_dynamic_snapshots.py)."""
    _equal_to_base(coh_none_static_snapshot(), base_snapshots,
                   'none_static/')


def test_e0_keeps_the_reference_energy(wat):
    """Check 10: h_eff gains B, v_eff is unchanged, E_0 subtracts
    Tr[B gamma^A,0], so the reference determinant keeps its energy."""
    rhf, low = wat
    space = _space(rhf)
    h0 = _quiet(build_effective_hamiltonian, low, space, sigma='averaged')
    h1 = _quiet(build_effective_hamiltonian, low, space, sigma='averaged',
                coh='dynamic')
    b = h1.diagnostics['coh']
    assert np.allclose(h1.g_eff[1] - h0.g_eff[1], b, atol=1e-13)
    assert np.array_equal(h1.g_eff[2], h0.g_eff[2])
    n = space.n_act_occ
    trace = 2 * np.trace(b[:n, :n])
    assert abs(h1.energies.e_coh_trace - trace) < 1e-13

    def reference(g):
        c = g[2].transpose(0, 2, 1, 3)[:n, :n, :n, :n]
        return (g[0] + 2 * np.trace(g[1][:n, :n])
                + 2 * np.einsum('kkll->', c) - np.einsum('kllk->', c))
    assert abs(reference(h1.g_eff) - reference(h0.g_eff)) < 1e-10


def test_deep_active_occupied_warns(wat):
    """Check 11: an active occupied orbital far below the HOMO lies outside
    B's pole-free window (max eps_{A_occ} - Omega^R_min, ...): the 2h1p
    satellite of the active space. Warned, computed all the same, and
    recorded with the residual modes' Omega_min."""
    rhf, low = wat
    deep = ActiveSpace.from_indices(len(rhf.mo_energy), 5, [1, 4], [5, 7])
    with pytest.warns(rpa.SigmaNearPoleWarning,
                      match='Coulomb hole of the active lines'):
        t = rpa.downfold(low, deep, sigma='averaged', coh='dynamic',
                         diagnostics=('coh_poles',))
    rec = t.diagnostics['coh_poles']
    modes = rpa._residual_modes(low, rpa._channels(low, deep))
    assert rec['omega_min'] == modes.omega[0]
    assert rec['omega_min_source'] == 'residual modes'
    assert rec['wr'] is None
    assert rec['pole_distance'][0] < 0


def test_crpa_ph_has_no_pole_near_an_active_orbital(wat):
    """With crpa_ph the residues vanish unless (t, p) is a ph pair, so an
    occupied t sees only the poles eps_a + Omega_n of the active virtuals
    above it and a virtual t only eps_i - Omega_n below it: the distance of
    each orbital is to its own side of the window, and no active orbital
    is near a pole. Water (4 | 5..12), where crpa's B is outside its window
    for most virtuals: crpa warns, crpa_ph does not, its distances are all
    positive, and its B is finite."""
    rhf, low = wat
    wide = ActiveSpace.from_indices(len(rhf.mo_energy), 5, [4],
                                    list(range(5, 13)))
    with pytest.warns(rpa.SigmaNearPoleWarning,
                      match='Coulomb hole of the active lines'):
        rpa.downfold(low, wide, sigma='averaged', coh='dynamic')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        t = rpa.downfold(low, wide, screening='crpa_ph', sigma='averaged',
                         coh='dynamic', diagnostics=('coh_poles',))
    assert _texts(caught, 'Coulomb hole of the active lines') == []
    rec = t.diagnostics['coh_poles']
    om, (lo, hi) = rec['omega_min'], rec['window']
    eps = low.eps[wide.act]
    assert np.allclose(rec['pole_distance'],
                       np.concatenate([[hi - eps[0]], eps[1:] - lo]))
    assert np.all(rec['pole_distance'] > om)
    assert np.all(np.isfinite(t.coh[0]))


def test_occupied_only_space_is_finite(wat):
    """Review focus 1: no active ph pair (an IP-type space): W^R = W, and B
    is defined, finite and non-zero."""
    rhf, low = wat
    ip = ActiveSpace.from_indices(len(rhf.mo_energy), 5, [3, 4], [])
    t = _quiet(rpa.downfold, low, ip, sigma='averaged', coh='dynamic')
    assert np.all(np.isfinite(t.coh[0])) and np.abs(t.coh[0]).max() > 0


def test_qp_energies_are_used_on_imagfrequency():
    """Review focus 3 off casida: sigma_energies='qp' evaluates the
    continued B at the active orbitals' QP energies, as casida does (each
    route's own G0W0 energies; within 1e-4 Eh), and that moves B."""
    rhf = water()
    cas = run_low_level(rhf, method='rpa', qp=True)
    imf = run_low_level(rhf, method='rpa', mode='imagfrequency', qp=True)
    qp_if = _b(imf, _inside(), sigma='averaged', sigma_energies='qp')
    mf_if = _b(imf, _inside(), sigma='averaged')
    qp_cas = _b(cas, _inside(), sigma='averaged', sigma_energies='qp')
    assert np.abs(qp_if - qp_cas).max() < 1e-4
    assert np.abs(qp_if - mf_if).max() > 10 * np.abs(qp_if - qp_cas).max()


def test_qp_energies_are_used():
    """Review focus 3: sigma_energies='qp' evaluates B at the active
    orbitals' QP energies; the intermediate states keep the mean-field
    energies (G^A is the mean-field one)."""
    rhf = water()
    low = run_low_level(rhf, method='rpa', df=False, qp=True)
    space = _space(rhf)
    t = _quiet(rpa.downfold, low, space, sigma='averaged', coh='dynamic',
               sigma_energies='qp')
    mf = _quiet(rpa.downfold, low, space, sigma='averaged', coh='dynamic')
    chans = rpa._channels(low, space)
    (w,), om = (lambda m: (m.residues, m.omega))(rpa._residual_modes(low, chans))
    occ = np.array([True, True, False, False])
    e_qp = np.asarray(low.qp.energies[0])[space.act]
    (vt,) = t.vtilde
    want = rpa._coh_pole_sum(w, e_qp, low.eps[space.act], occ, om,
                             'averaged', None) + _sex(vt, 2)
    assert np.abs(t.coh[0] - 0.5 * (want + want.T)).max() < 1e-12
    assert np.abs(t.coh[0] - mf.coh[0]).max() > 1e-6


# ------------------------------------------------ imagfrequency (Task 5)

@pytest.fixture(scope='module')
def wat_df():
    """Water/6-31G on casida and imagfrequency, density fitted alike."""
    mf = water()
    return (mf, run_low_level(mf, method='rpa', mode='casida'),
            run_low_level(mf, method='rpa', mode='imagfrequency'))


def _b(low, space, **kw):
    return _quiet(rpa.downfold, low, space, coh='dynamic', **kw).coh[0]


def _inside():
    """Water/6-31G (3, 4 | 5, 6): every active orbital inside B's
    pole-free window by 0.86 Ha or more (the residual Omega_min 0.96 Ha),
    far beyond the continuation margin."""
    return ActiveSpace.from_indices(13, 5, [3, 4], [5, 6])


@pytest.mark.parametrize('screening', ['crpa', 'crpa_ph'])
@pytest.mark.parametrize('sigma', ['averaged', 'srg'])
def test_imagfrequency_matches_casida(wat_df, sigma, screening):
    """Check 3: on the same three-index object, B from W^R(i w) sampled and
    continued (imagfrequency) equals B from the residual modes (casida), at
    s = inf, to the Sigma^E route's target 1e-4 Eh per element, on the
    orbitals inside B's pole-free window by more than the continuation
    margin; also for a space without an active ph pair (W^R = W) and one
    whose environment has no virtual orbital left. Outside the window
    (water's orbital 7 in (2, 4 | 5, 7), 0.056 Ha beyond its edge; most
    virtuals of the third space, for crpa) the continuation cannot follow
    B, which the near-pole warning says. crpa_ph runs the factor mask of
    the imaginary-axis samples; without an active ph pair its B is zero."""
    mf, cas, imf = wat_df
    inf = Numerics(downfolding={'srg_s': None})
    for space in (_inside(), _space(mf),
                  ActiveSpace.from_indices(13, 5, [3, 4], []),
                  ActiveSpace.from_indices(13, 5, [4], list(range(5, 13)))):
        ref = _quiet(rpa.downfold, cas, space, screening=screening,
                     sigma=sigma, coh='dynamic', numerics=inf,
                     diagnostics=('coh_poles',))
        got = _b(imf, space, screening=screening, sigma=sigma, numerics=inf)
        if screening == 'crpa_ph' and space.n_act_occ == space.n_act:
            assert not ref.coh[0].any() and not got.any()
            continue
        inner = (ref.diagnostics['coh_poles']['pole_distance']
                 > DOWNFOLDING_CONTINUATION_MARGIN)
        assert inner.sum() >= 2
        want = ref.coh[0][np.ix_(inner, inner)]
        assert np.abs(want).max() > 1e-3
        assert np.abs(got[np.ix_(inner, inner)] - want).max() < 1e-4


def test_woodbury_equals_dyson_canonical(wat_df):
    """Check 4: W^R by the Woodbury update of the cached W and by a Dyson
    step on the residual pairs' chi0 agree to rounding on every grid point,
    and give the same B (the continuation amplifies their rounding
    difference to below 1e-10 on an inside space)."""
    mf, _, imf = wat_df
    dyson = Numerics(downfolding={'coh_wr': 'dyson'})
    for space in (_space(mf), _inside()):
        chans = rpa._channels(imf, space)
        _, a = rpa._residual_screening_grid(imf, chans)
        _, b = rpa._residual_screening_grid(rpa._with_settings(imf, dyson),
                                            chans)
        assert np.abs(a - b).max() < 1e-12
    a = _b(imf, _inside(), sigma='averaged')
    b = _b(imf, _inside(), sigma='averaged', numerics=dyson)
    assert np.abs(a - b).max() < 1e-10


def test_active_bubble_factors_at_zero_are_the_static_bubble(wat_df):
    mf, _, imf = wat_df
    chans = rpa._channels(imf, _space(mf))
    l, s = rpa._active_bubble_factors(imf, chans, 0.0)
    want = rpa.active_polarizability_static(imf, _space(mf))
    assert np.abs(l @ s @ l.T - want).max() < 1e-12


def test_coh_numerics_settings():
    """numerics.downfolding.coh_wr ('woodbury' by default, or 'dyson') and
    coh_continuation_margin (Sigma^E's continuation margin until B's own is
    measured; non-negative)."""
    assert DownfoldingNumerics().coh_wr == 'woodbury'
    with pytest.raises(ValueError, match="'woodbury' or 'dyson'"):
        DownfoldingNumerics(coh_wr='exact')
    assert (DownfoldingNumerics().coh_continuation_margin
            == DOWNFOLDING_CONTINUATION_MARGIN)
    with pytest.raises(ValueError, match='coh_continuation_margin'):
        DownfoldingNumerics(coh_continuation_margin=-0.1)


def test_residual_lowest_excitation_matches_casida(wat_df):
    """The residual RPA's lowest root on imagfrequency, by the Lanczos of
    `lowest_excitation` on the residual pairs, equals the residual modes'
    lowest on casida, and lies above the full RPA's."""
    mf, cas, imf = wat_df
    want = rpa._residual_modes(cas, rpa._channels(cas, _space(mf))).omega[0]
    got = rpa.residual_lowest_excitation(imf, rpa._channels(imf, _space(mf)))
    assert abs(got - want) < 1e-10
    assert got >= rpa.lowest_excitation(imf)


def _texts(caught, what):
    return sorted(str(w.message) for w in caught if what in str(w.message))


def test_b_has_its_own_continuation_margin(wat_df):
    """On imagfrequency the near-pole check of B takes
    coh_continuation_margin, not Sigma^E's continuation_margin: on a space
    inside B's window (0.86 Ha or more from its edge) no Coulomb-hole
    warning comes at the default; at coh_continuation_margin = 1 Ha it does,
    and Sigma^E's warnings are the same in both runs. The record names the
    residual Omega_min found by iteration and the W^R path."""
    mf, _, imf = wat_df
    runs = {}
    for margin in (None, 1.0):
        numerics = (None if margin is None else
                    Numerics(downfolding={'coh_continuation_margin': margin}))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            t = rpa.downfold(imf, _inside(), sigma='averaged', coh='dynamic',
                             numerics=numerics, diagnostics=('coh_poles',))
        runs[margin] = (t, caught)
    assert _texts(runs[None][1], 'Coulomb hole of the active lines') == []
    assert _texts(runs[1.0][1], 'Coulomb hole of the active lines')
    assert (_texts(runs[None][1], 'environment self-energy')
            == _texts(runs[1.0][1], 'environment self-energy'))
    rec = runs[None][0].diagnostics['coh_poles']
    assert rec['omega_min_source'] == 'residual modes (iterative)'
    assert rec['wr'] == 'woodbury'
    assert np.all(rec['pole_distance'] > 0.8)


def test_degenerate_orbitals_keep_their_degeneracy():
    """Review focus 4: NH3's degenerate e pairs (orbitals 2, 3 and 6, 7,
    degenerate to 4e-8 Eh) active on imagfrequency, both components of
    each: B keeps the degeneracy (one Pade fit per element) and equals
    casida's."""
    mf = nh3_mean_field('HF')
    low = run_low_level(mf, method='rpa', mode='imagfrequency')
    cas = run_low_level(mf, method='rpa', mode='casida')
    eps = mf.mo_energy
    assert abs(eps[2] - eps[3]) < 1e-6 and abs(eps[6] - eps[7]) < 1e-6
    space = ActiveSpace.from_indices(len(eps), 5, [2, 3, 4], [5, 6, 7])
    b = _b(low, space, sigma='averaged')
    assert abs(b[0, 0] - b[1, 1]) < 1e-6 and abs(b[4, 4] - b[5, 5]) < 1e-6
    assert np.abs(b - _b(cas, space, sigma='averaged')).max() < 1e-4


# ------------------------------------------- rotated basis (Task 6)

def _brute_active_bubble(b, delta, to, tv, n_act, g, w):
    """P(i w) - P^r(i w) by its definition: P^r the bubble of the residual
    pairs in the rotated pair basis, -2g Re[B_r (Lambda_rr - i w)^-1
    B_r^T], with Lambda_rot = T^T diag(delta) T, T = kron(to, tv) (column
    (j', b') the rotated pair on the canonical ones) and the active rotated
    pairs (the last n_act[0] occupied x the first n_act[1] virtual
    orbitals) deleted."""
    nocc, nvir = delta.shape
    t = np.kron(to, tv)
    lam = t.T @ np.diag(delta.ravel()) @ t
    b_rot = b.reshape(len(b), -1) @ t
    act = np.zeros((nocc, nvir), dtype=bool)
    act[nocc - n_act[0]:, :n_act[1]] = True
    r = ~act.ravel()
    eye = np.eye(nocc * nvir)
    full = -2 * g * (b_rot @ np.linalg.solve(lam - 1j * w * eye,
                                              b_rot.T)).real
    resid = -2 * g * (b_rot[:, r] @ np.linalg.solve(
        lam[np.ix_(r, r)] - 1j * w * eye[np.ix_(r, r)], b_rot[:, r].T)).real
    return full - resid


def test_rotated_bubble_at_frequency_against_brute_force():
    """The active bubble of a rotated basis at i w (the complex block
    inverse of the natural-orbital design, 6a "Frequency") against the
    residual pairs deleted from the rotated pair basis and the resolvent
    taken directly, at w = 0, 0.7 and 3.0 on a random model; at w = 0 the
    static code path, to the bit."""
    rng = np.random.default_rng(3)
    nocc, nvir, naux, g = 4, 6, 9, 2.0
    b = rng.normal(size=(naux, nocc, nvir))
    eo = np.sort(rng.uniform(-1.5, -0.4, nocc))
    ev = np.sort(rng.uniform(0.1, 2.0, nvir))
    delta = ev[None, :] - eo[:, None]
    to = np.linalg.qr(rng.normal(size=(nocc, nocc)))[0]
    tv = np.linalg.qr(rng.normal(size=(nvir, nvir)))[0]
    o, u = to[:, -2:].T, tv[:, :3].T
    for w in (0.0, 0.7, 3.0):
        got = rpa.rotated_active_bubble(b, delta, o, u, g, w=w)
        want = _brute_active_bubble(b, delta, to, tv, (2, 3), g, w)
        assert np.abs(got - want).max() < 1e-12 * max(1.0, np.abs(want).max())
        l, s = rpa.rotated_active_bubble_factors(b, delta, o, u, g, w)
        assert l.shape == (naux, 12) and np.array_equal(s, s.T)
        assert np.abs(l @ s @ l.T - want).max() < 1e-12 * max(
            1.0, np.abs(want).max())
    assert np.array_equal(rpa.rotated_active_bubble(b, delta, o, u, g),
                          rpa.rotated_active_bubble(b, delta, o, u, g, w=0.0))


@pytest.fixture(scope='module')
def no_imf():
    """Water/6-31G (density-fitted mean field) on imagfrequency with natural
    orbitals, and an active space on that basis."""
    low = run_low_level(water_mf('hf', df=True), method='rpa',
                        mode='imagfrequency', natural_orbitals=True)
    nocc, norb = low.nocc, len(low.eps)
    space = ActiveSpace.from_indices(norb, nocc, [nocc - 2, nocc - 1],
                                     [nocc, nocc + 1, nocc + 2],
                                     basis=natural_orbital_basis(low))
    return low, space


def test_woodbury_equals_dyson_rotated(no_imf):
    """Check 4 on a rotated (natural-orbital) basis: W^R by the Woodbury
    update with the rotated bubble's L S L^T and by a Dyson step on P(i w)
    - P^A(i w) agree to rounding on every grid point, and so do the B."""
    low, space = no_imf
    dyson = Numerics(downfolding={'coh_wr': 'dyson'})
    chans = rpa._channels(low, space)
    _, a = rpa._residual_screening_grid(low, chans)
    _, b = rpa._residual_screening_grid(rpa._with_settings(low, dyson), chans)
    assert np.abs(a - b).max() < 1e-12
    ba = _b(low, space, sigma='averaged')
    bd = _b(low, space, sigma='averaged', numerics=dyson)
    assert np.abs(ba).max() > 1e-3 and np.abs(ba - bd).max() < 1e-8


def test_identity_rotation_gives_the_canonical_b(wat_df):
    """Check 5: an orbital basis that is the identity runs the rotated code
    path (the bubble by the block inverse, the rotated factors, the
    semicanonical energies) and gives the canonical B, up to the sign of
    each semicanonical orbital."""
    mf, _, imf = wat_df
    nocc, norb = 5, len(mf.mo_energy)
    occupations = np.concatenate([np.linspace(1.99, 1.95, nocc),
                                  np.linspace(0.05, 0.001, norb - nocc)])
    basis = OrbitalBasis(np.eye(norb), occupations, nocc,
                         orbitals_source(mf.mo_coeff))
    occ, vir = [3, 4], [5, 6]
    rotated = ActiveSpace.from_indices(norb, nocc, occ, vir, basis=basis)
    t, _ = semicanonical_rotation(basis, rotated, imf.eps)
    sign = np.sign(np.diag(t)[rotated.act])
    got = _b(imf, rotated, sigma='averaged')
    want = _b(imf, _inside(), sigma='averaged')
    assert np.abs(got - sign[:, None] * want * sign[None, :]).max() < 1e-10


def _brute_rotated_b(low, space, ph_only):
    """B of a rotated (natural-orbital) restricted space by brute force:
    the residual RPA built and diagonalized densely in the rotated pair
    basis (the pairs of the semicanonical orbitals, A - B = Lambda_rot not
    diagonal there, the active pairs deleted), its residues between the
    active orbitals, the pole sum reduced by 'averaged' at the semicanonical
    energies, plus the SEX of its own v~. Returns (B, v~, the distance of
    each active orbital from the window edge of its true Omega_min)."""
    (chan,) = rpa._channels(low, space)
    can, t, g = chan.canonical, chan.rotation, 2.0
    nocc, nvir = can.nocc, len(can.eps) - can.nocc
    tp = np.kron(t[:nocc, :nocc], t[nocc:, nocc:])
    delta = (can.eps[nocc:][None, :] - can.eps[:nocc][:, None]).ravel()
    lam = tp.T @ (delta[:, None] * tp)
    b_rot = can.factors[:, :nocc, nocc:].reshape(len(can.factors), -1) @ tp
    active = np.zeros((nocc, nvir), dtype=bool)
    active[np.ix_(space.occ_active, np.asarray(space.virt_active) - nocc)] = True
    r = ~active.ravel()
    lam_rr, b_r = lam[np.ix_(r, r)], b_rot[:, r]
    chol = np.linalg.cholesky(lam_rr)
    om2, z = np.linalg.eigh(chol.T @ (lam_rr + 2 * g * b_r.T @ b_r) @ chol)
    om = np.sqrt(om2)
    xpy = chol @ z / np.sqrt(om)[None, :]
    w = np.sqrt(g) * np.einsum('Qtp,Qn->ntp',
                               chan.rotated_factors[:, :, space.act],
                               b_r @ xpy)
    n, k = space.n_act, space.n_act_occ
    occ = np.arange(n) < k
    if ph_only:
        w = w * (occ[:, None] != occ[None, :])[None]
    vt = -2.0 * np.einsum('ntp,nuq,n->tpuq', w, w, 1.0 / om)
    e = chan.eps[space.act]
    d = (e[None, :, None] - e[None, None, :]
         + np.where(occ, 1.0, -1.0)[None, None, :] * om[:, None, None])
    half = np.einsum('ntp,nup,ntp->tu', w, w, 1.0 / d)
    b = 0.5 * (half + half.T) + _sex(vt, k)
    lo = e[occ].max() - om[0] if k else -np.inf
    hi = e[~occ].min() + om[0] if k < n else np.inf
    dist = (np.where(occ, hi - e, e - lo) if ph_only
            else np.minimum(e - lo, hi - e))
    return 0.5 * (b + b.T), vt, dist


@pytest.mark.parametrize('screening', ['crpa', 'crpa_ph'])
def test_rotated_b_against_brute_force(no_imf, screening):
    """Check 5 against an independent reference: on natural-orbital spaces
    of water/6-31G B on imagfrequency (the rotated bubble at i w, the
    Woodbury update, the samples on the rotated factors, the continuation)
    equals the brute force of `_brute_rotated_b` to 1e-4 Eh per element on
    the orbitals inside its window by more than the continuation margin,
    and the code's v~ equals the brute force's to 1e-10."""
    low, _ = no_imf
    nocc, norb = low.nocc, len(low.eps)
    basis = natural_orbital_basis(low)
    inf = Numerics(downfolding={'srg_s': None})
    cases = (([nocc - 2, nocc - 1], [nocc, nocc + 1, nocc + 2]),
             ([nocc - 2, nocc - 1], [nocc, nocc + 1]),
             ([nocc - 4, nocc - 2, nocc - 1], [nocc, nocc + 3]))
    for occ, vir in cases:
        space = ActiveSpace.from_indices(norb, nocc, occ, vir, basis=basis)
        want, vt, dist = _brute_rotated_b(low, space, screening == 'crpa_ph')
        t = _quiet(rpa.downfold, low, space, screening=screening,
                   sigma='averaged', coh='dynamic', numerics=inf)
        assert np.abs(t.vtilde[0] - vt).max() < 1e-10
        inner = dist > DOWNFOLDING_CONTINUATION_MARGIN
        assert inner.sum() >= 2 and np.abs(want).max() > 1e-3
        got = t.coh[0][np.ix_(inner, inner)]
        assert np.abs(got - want[np.ix_(inner, inner)]).max() < 1e-4


def test_b_does_not_depend_on_hybridization(no_imf):
    """Review focus 5: on a rotated space B is the same with Delta's
    hybridization energy built (hybridization=True) and without."""
    low, space = no_imf
    off = _quiet(rpa.downfold, low, space, sigma='averaged', coh='dynamic')
    on = _quiet(rpa.downfold, low, space, sigma='averaged', coh='dynamic',
                hybridization=True)
    assert np.array_equal(on.coh[0], off.coh[0])


def test_grid_convergence(wat_df):
    """Check 12: B on imagfrequency against the number of minimax points
    (imagfreq.nfreq 16, 24, 30, 34; 32 is one of GreenX's broken rows and
    36, 40 are not tabulated): from 24 points on it lies within 1e-6 Eh of
    casida's (measured 1.1e-7, the floor of the fit and the continuation)
    and moves by less than 1e-6 Eh from 30 to 34 points (measured 2.4e-8);
    at 16 points it is off by 1.9e-6."""
    mf, cas, _ = wat_df
    want = _b(cas, _inside(), sigma='averaged')
    got = {}
    for n in (16, 24, 30, 34):
        low = run_low_level(mf, method='rpa', mode='imagfrequency',
                            numerics=Numerics(imagfreq={'nfreq': n}))
        got[n] = _b(low, _inside(), sigma='averaged')
    for n in (24, 30, 34):
        assert np.abs(got[n] - want).max() < 1e-6
    assert np.abs(got[34] - got[30]).max() < 1e-6
    assert np.abs(got[16] - want).max() > np.abs(got[34] - want).max()
