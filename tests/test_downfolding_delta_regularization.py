"""The regularization of Delta against intruder states,
`numerics.downfolding.delta_regularization` (eta, Ha, default 0.0), and the
report of `state_averaged_delta` that flags them.

Delta = b (w - lam)^-1 b^T diverges where an energy w it is evaluated at
meets an environment level lam with a coupling: an intruder state. With
eta > 0 every denominator x of Delta becomes Re 1/(x + i eta) =
x / (x^2 + eta^2), and its derivative in the energy (eta^2 - x^2) /
(x^2 + eta^2)^2, everywhere Delta is evaluated: the static forms
(`hybridization._static_block`: 'static_mf' and D_SA), the dense kernel of
'lowdin' and 'linearized' (`dynamic_backends._Sector.delta`) and the
remainder of 'sa_remainder' (`dynamic_backends._remainder_step`). eta = 0
is the code before the setting, bit for bit, with its delta_conv clamp.

- The setting: 0.0 by default, a finite eta >= 0, anything else refused;
  `dataclasses.replace` of the section (how DownfoldQuest sets it) works.
- The kernel `delta_kernel` and its derivative against their formulas;
  eta = 0 is 1/x and -1/x^2 exactly; finite on x = 0 for eta > 0.
- D_SA on a two-orbital model with known removal and attachment energies:
  each side's element is b^2 x / (x^2 + eta^2) (plus the far level), finite
  with a level exactly on w; 'static_mf' likewise at the orbital energies.
- The derivative the dense kernel and the remainder use for Z is the finite
  difference of their regularized g(E).
- On water NO CAS(4,4): the full-depth Lanczos remainder with eta equals
  the regularized dense-amplitude remainder, and each 'lowdin' root with
  eta is self-consistent in the regularized H_eff(E); on N2 NO CAS(6,6),
  'sa_remainder' with eta against 'lowdin' with the same eta within the bar
  of the eta = 0 tests (0.01 eV), and eta moves the energies.
- eta = 0.0 given explicitly equals the default to the bit (D_SA,
  'static_mf', 'linearized', 'lowdin', 'sa_remainder');
  diagnostics['fock_coupling']['delta_regularization'] records it.
- The report: on the model, min_distance, max_term and (w, lam, b) at the
  maximum are those built in; a side without coupling is None; the return
  value is the same with and without a report.
"""
import warnings
from dataclasses import replace

import numpy as np
import pytest

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import DOWNFOLDING_DELTA_REGULARIZATION
from src.Base.numerics.numerics import Numerics
from src.EffectiveHamiltonian.Downfolding import (build_effective_hamiltonian,
                                                  run_low_level)
from src.EffectiveHamiltonian.Downfolding.hybridization import (
    Coupling, state_averaged_delta, static_mf_delta)
from src.EffectiveHamiltonian.solvers.backends import PyscfFCISolver
from src.EffectiveHamiltonian.solvers.dynamic_backends import (
    LowdinSolver, RemainderSolver, _Poles, _remainder_step, _Sector,
    delta_kernel)
from tests.no_downfolding import close_chkfile, nitrogen, no_space, water

#: the eta of the tests with a regularization, Ha
ETA = 0.01

#: the bar of 'sa_remainder' against 'lowdin', 0.01 eV in Ha, as in
#: tests/test_downfolding_no_remainder.py
BAR = 3.7e-4

#: a Lanczos depth above every sector dimension of the CAS(4,4)
FULL_DEPTH = 100


def _numerics(eta, **downfolding):
    return Numerics(downfolding={'delta_regularization': eta, **downfolding})


def _quiet(call):
    """call() with every warning and flag recorded and dropped."""
    flags = []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return call()


def _integrals(h):
    """(h1, eri) of a build, as pyscf's FCI takes them."""
    h1 = 0.5 * (h.g_eff[1] + h.g_eff[1].T)
    eri = h.g_eff[2].transpose(0, 2, 1, 3)
    eri = 0.5 * (eri + eri.transpose(1, 0, 2, 3))
    eri = 0.5 * (eri + eri.transpose(0, 1, 3, 2))
    eri = 0.5 * (eri + eri.transpose(2, 3, 0, 1))
    return h1, eri


# ---------------------------------------------------------------- setting
def test_the_setting():
    assert DOWNFOLDING_DELTA_REGULARIZATION == 0.0
    assert Numerics().downfolding.delta_regularization == 0.0
    n = Numerics()
    m = replace(n, downfolding=replace(n.downfolding,
                                       delta_regularization=0.002))
    assert m.downfolding.delta_regularization == 0.002
    assert _numerics(0.0).downfolding == Numerics().downfolding
    for bad in (-1e-6, -1.0, float('nan'), float('inf')):
        with pytest.raises(ValueError, match='delta_regularization'):
            _numerics(bad)
        with pytest.raises(ValueError, match='delta_regularization'):
            replace(n.downfolding, delta_regularization=bad)


# ----------------------------------------------------------------- kernel
def test_the_kernel():
    x = np.array([-0.3, -1e-3, 0.0, 2e-4, 0.01, 0.7])
    eta = 0.01
    want = x / (x ** 2 + eta ** 2)
    want_d = (eta ** 2 - x ** 2) / (x ** 2 + eta ** 2) ** 2
    assert np.allclose(delta_kernel(x, eta), want, rtol=1e-14, atol=0)
    assert np.allclose(delta_kernel(x, eta, derivative=True), want_d,
                       rtol=1e-14, atol=0)
    assert np.all(np.abs(delta_kernel(x, eta)) <= 0.5 / eta * (1 + 1e-14))
    assert delta_kernel(np.array([0.0]), eta)[0] == 0.0
    y = x[x != 0.0]
    assert np.array_equal(delta_kernel(y, 0.0), 1.0 / y)
    assert np.array_equal(delta_kernel(y, 0.0, derivative=True),
                          -1.0 / y ** 2)
    # far from the pole the relative change is eta^2 / x^2 to second order
    far = np.array([0.5])
    rel = 1.0 - delta_kernel(far, eta)[0] * far[0]
    assert abs(rel - eta ** 2 / far[0] ** 2) <= (eta / far[0]) ** 4


# ------------------------------------------------ the two-orbital model
#: the model: one active occupied orbital (0) and one active virtual (1),
#: h1 = diag(-1, 0.5), no interaction; one state with dm1 = diag(1, 1).
#: The removal energy of the virtual is then W_P = 0.5, the attachment
#: energy of the occupied W_H = -1.
W_P, W_H = 0.5, -1.0
H1 = np.diag([W_H, W_P])
ERI = np.zeros((2, 2, 2, 2))
RDMS = [(np.eye(2), np.zeros((2, 2, 2, 2)))]


def _model(x_p=2e-4, b_p=0.027, x_h=5e-4, b_h=0.04, hole=True):
    """The model's Coupling: a particle level x_p below W_P with coupling
    b_p and a far one (lam 3.0, coupling 0.2); a hole level x_h above W_H
    with coupling b_h and a far one (lam -3.0, coupling 0.1), or no hole
    coupling."""
    b_particle = np.array([[0.0, 0.0], [b_p, 0.2]])
    lam_virtual = np.array([W_P - x_p, 3.0])
    b_hole = (np.array([[b_h, 0.1], [0.0, 0.0]]) if hole
              else np.zeros((2, 2)))
    lam_occupied = np.array([W_H + x_h, -3.0])
    return Coupling(b_particle, lam_virtual, b_hole, lam_occupied,
                    eps_active=np.array([W_H, W_P]), norms={}, left_out={},
                    blocks=('av_ev', 'ao_i'), n_act_occ=1)


def _term(b, x, eta):
    return b * b * x / (x * x + eta * eta)


@pytest.mark.parametrize('eta', [0.0, 1e-4, ETA])
def test_d_sa_on_the_model(eta):
    """D_SA's particle element is b_p^2 x / (x^2 + eta^2) plus the far
    level's term, its hole element likewise at the attachment energy, and
    c = -2 D_hole."""
    cp = _model()
    d, c = state_averaged_delta(H1, ERI, cp, RDMS, _numerics(eta))
    want_p = _term(0.027, 2e-4, eta) + _term(0.2, W_P - 3.0, eta)
    want_h = _term(0.04, -5e-4, eta) + _term(0.1, W_H + 3.0, eta)
    print(f'eta {eta}: D_p {d[1, 1]:.6f} (want {want_p:.6f}), D_h '
          f'{d[0, 0]:.6f} (want {want_h:.6f})')
    assert abs(d[1, 1] - want_p) < 1e-12 * max(1.0, abs(want_p))
    assert abs(d[0, 0] - want_h) < 1e-12 * max(1.0, abs(want_h))
    assert d[0, 1] == 0.0 and d[1, 0] == 0.0
    assert c == -2.0 * d[0, 0]


def test_d_sa_finite_on_a_level():
    """A level exactly on the removal energy: with eta > 0 its term is
    zero (Re 1/(0 + i eta)) and D_SA finite; at x = eta the term is the
    largest it can be, b^2 / (2 eta)."""
    cp = _model(x_p=0.0)
    d, _ = state_averaged_delta(H1, ERI, cp, RDMS, _numerics(ETA))
    assert np.all(np.isfinite(d))
    assert abs(d[1, 1] - _term(0.2, W_P - 3.0, ETA)) < 1e-12
    # the largest an intruder term can be is b^2 / (2 eta), at x = eta
    d, _ = state_averaged_delta(H1, ERI, _model(x_p=ETA), RDMS,
                                _numerics(ETA))
    assert abs(d[1, 1] - (0.027 ** 2 / (2 * ETA)
                          + _term(0.2, W_P - 3.0, ETA))) < 1e-12


@pytest.mark.parametrize('eta', [0.0, ETA])
def test_static_mf_on_the_model(eta):
    """'static_mf' at the orbital energies eps_active, which the model sets
    to W_P and W_H: the same elements as D_SA."""
    cp = _model()
    d, c = static_mf_delta(cp, _numerics(eta))
    assert abs(d[1, 1] - (_term(0.027, 2e-4, eta)
                          + _term(0.2, W_P - 3.0, eta))) < 1e-12
    assert abs(d[0, 0] - (_term(0.04, -5e-4, eta)
                          + _term(0.1, W_H + 3.0, eta))) < 1e-12
    d0, c0 = static_mf_delta(cp)
    if eta == 0.0:
        assert np.array_equal(d, d0) and c == c0


# ------------------------------------------------------------- the report
def test_the_report_on_the_model():
    """min_distance, max_term and (w, lam, b) at the maximum are the near
    level of each side; the return value equals the one without a report
    for any eta; a side without coupling is None."""
    cp = _model(x_p=1.8e-4, b_p=0.027, x_h=5e-4, b_h=0.04)
    for eta in (0.0, ETA):
        report = {}
        got = state_averaged_delta(H1, ERI, cp, RDMS, _numerics(eta),
                                   report=report)
        plain = state_averaged_delta(H1, ERI, cp, RDMS, _numerics(eta))
        assert np.array_equal(got[0], plain[0]) and got[1] == plain[1]
        assert set(report) == {'particle', 'hole'}
        p, h = report['particle'], report['hole']
        assert set(p) == {'min_distance', 'max_term', 'w', 'lam', 'b'}
        assert abs(p['min_distance'] - 1.8e-4) < 1e-12
        assert abs(p['max_term'] - 0.027 ** 2 / 1.8e-4) < 1e-9
        assert p['w'] == W_P and p['lam'] == cp.lam_virtual[0]
        assert abs(p['b'] - 0.027) < 1e-15
        assert abs(h['min_distance'] - 5e-4) < 1e-12
        assert abs(h['max_term'] - 0.04 ** 2 / 5e-4) < 1e-9
        assert h['w'] == W_H and h['lam'] == cp.lam_occupied[0]
        assert abs(h['b'] - 0.04) < 1e-15
    report = {}
    state_averaged_delta(H1, ERI, _model(hole=False), RDMS, None,
                         report=report)
    assert report['hole'] is None and report['particle'] is not None


def test_the_report_floor():
    """A level whose coupling is below the floor (1e-8) does not count for
    min_distance, even when it sits closer to w."""
    cp = _model(x_p=0.05, b_p=0.03)
    cp = replace(cp, b_particle=np.array([[0.0, 0.0, 0.0],
                                          [0.03, 0.2, 1e-10]]),
                 lam_virtual=np.array([W_P - 0.05, 3.0, W_P - 1e-6]))
    report = {}
    state_averaged_delta(H1, ERI, cp, RDMS, None, report=report)
    assert abs(report['particle']['min_distance'] - 0.05) < 1e-12
    assert abs(report['particle']['max_term'] - 0.03 ** 2 / 0.05) < 1e-12


# ------------------------------------------------- the dynamic derivative
def _toy_sector(kind, eta):
    rng = np.random.default_rng(3)
    e_m = np.array([-1.2, -0.4, 0.3])
    lam = np.array([0.8, 1.1, 2.5]) * (1 if kind == 'particle' else -1)
    b = rng.normal(size=(2, 3)) * 0.2
    return _Sector(kind, e_m, None, lam, b, 1e-8, eta)


@pytest.mark.parametrize('kind', ['particle', 'hole'])
def test_dense_derivative_is_the_finite_difference(kind):
    """`_Sector.delta(E, derivative=True)` with eta > 0 is the central
    finite difference of `_Sector.delta(E)`, also next to a pole."""
    s = _toy_sector(kind, ETA)
    pole = s.e_m[1] + s.sign * s.lam[0]
    for energy in (0.37, pole + 3e-3, pole):
        h = 1e-6
        fd = (s.delta(energy + h, False) - s.delta(energy - h, False)) / (2 * h)
        an = s.delta(energy, True)
        assert np.abs(fd - an).max() < 1e-6 * max(1.0, np.abs(an).max())
        assert np.all(np.isfinite(s.delta(energy, False)))


def test_remainder_derivative_is_the_finite_difference():
    """`_remainder_step` with eta > 0: g' (from Z = 1 / (1 - g')) is the
    finite difference of g (from dE = (g - stand_in) Z), also on a pole."""
    rng = np.random.default_rng(7)
    poles = [_Poles(1.0, np.array([0.6, 1.4]), rng.normal(size=(2, 2)) * 0.2,
                    np.array([-0.9, -0.2, 0.4]), rng.normal(size=(2, 3))),
             _Poles(-1.0, np.array([-0.7, -2.0]),
                    rng.normal(size=(2, 2)) * 0.1,
                    np.array([0.1, 0.9]), rng.normal(size=(2, 2)))]
    settings = _numerics(ETA).downfolding

    def g_and_dg(energy):
        de, z = _remainder_step(poles, energy, 0.0, settings)
        return de / z, 1.0 - 1.0 / z
    on_pole = -0.2 + 0.6
    for energy in (0.05, on_pole + 2e-3, on_pole):
        h = 1e-6
        fd = (g_and_dg(energy + h)[0] - g_and_dg(energy - h)[0]) / (2 * h)
        g, dg = g_and_dg(energy)
        assert np.isfinite(g) and np.isfinite(dg)
        assert abs(fd - dg) < 1e-6 * max(1.0, abs(dg))


# ----------------------------------------------- the forms on molecules
@pytest.fixture(scope='module')
def water_low():
    low = run_low_level(water('hf'), method='rpa', mode='casida',
                        natural_orbitals=True)
    yield low
    close_chkfile(low.mf)


@pytest.fixture(scope='module')
def water_records(water_low):
    """{eta: the water NO CAS(4,4), both sides, D_SA of three singlets and
    two triplets}, for eta 0.0 (given explicitly), ETA and the default."""
    out = {}
    for eta in (None, 0.0, ETA):
        numerics = None if eta is None else _numerics(eta)
        h = _quiet(lambda: build_effective_hamiltonian(
            water_low, no_space(water_low, 2, 2, rotate_occupied=True),
            screening='crpa', numerics=numerics))
        out[eta] = _quiet(lambda: h.prepare_delta(((3, 0), (2, 2))))
    return out


def test_zero_is_the_default_to_the_bit(water_records):
    """eta = 0.0 given explicitly: D_SA, and every Delta method's energies
    and Z, equal the default's to the bit."""
    default, zero = water_records[None], water_records[0.0]
    assert np.array_equal(default.hybridization.d_sa[0],
                          zero.hybridization.d_sa[0])
    assert default.hybridization.d_sa[1] == zero.hybridization.d_sa[1]
    for method in ('static_mf', 'static_sa', 'linearized', 'lowdin',
                   'sa_remainder'):
        outs = []
        for h in (default, zero):
            out = {}
            e = _quiet(lambda: h.solve('pyscf_fci', delta_method=method,
                                       nroots=3, spin=0, out=out))
            outs.append((np.asarray(e), out))
        assert np.array_equal(outs[0][0], outs[1][0]), method
        assert np.array_equal(outs[0][1]['z'], outs[1][1]['z']), method


def test_the_record(water_records):
    assert (water_records[None].diagnostics['fock_coupling']
            ['delta_regularization'] == 0.0)
    assert (water_records[ETA].diagnostics['fock_coupling']
            ['delta_regularization'] == ETA)
    assert water_records[ETA].numerics.downfolding.delta_regularization == ETA


def test_d_sa_moves_with_eta(water_records):
    """eta changes D_SA, by about eta^2 / x^2 relative where the levels are
    far (here at least 0.2 Ha away): a small change."""
    d0 = water_records[0.0].hybridization.d_sa[0]
    d1 = water_records[ETA].hybridization.d_sa[0]
    change = np.abs(d1 - d0).max()
    print(f'max |D_SA(eta) - D_SA(0)| = {change:.2e}, max |D_SA| = '
          f'{np.abs(d0).max():.2e}')
    assert 0.0 < change < 0.01 * np.abs(d0).max()


def _dense_g(h1, eri, sides, engine, energy, vector, eta):
    """(g, g') = <K|Delta(E)|K> and its derivative from the dense
    amplitudes of `LowdinSolver.sector`, both sides and spins, with the
    regularized kernel written out here."""
    dense = LowdinSolver(engine, sides)
    g = dg = 0.0
    for plan in dense.planned_sectors(4, (2, 2)):
        kind, e_m, amp, lam, b = dense.sector(h1, eri, 4, (2, 2), *plan)
        sign = 1.0 if kind == 'particle' else -1.0
        w = np.zeros((len(e_m), len(lam)))
        for u in np.flatnonzero(np.any(b != 0.0, axis=1)):
            w += np.outer(amp(u) @ vector.ravel(), b[u])
        x = (energy - e_m)[:, None] - sign * lam[None, :]
        s = x * x + eta * eta
        g += float(np.sum(w ** 2 * x / s))
        dg += float(np.sum(w ** 2 * (eta * eta - x * x) / s ** 2))
    return g, dg


def test_remainder_at_full_depth_is_the_regularized_dense_one(water_records):
    """With eta, the full-depth Lanczos remainder and its Z equal those of
    the regularized dense amplitudes, 1e-9: the remainder and D_SA (its
    stand-in) both regularized."""
    h = water_records[ETA]
    h1, eri = _integrals(h)
    sides, d_sa = h.hybridization.sides(), h.hybridization.d_sa
    D, c = d_sa
    engine = PyscfFCISolver()
    E, V = engine.roots(h1 + D, eri, 4, (2, 2), nroots=3, spin=None)
    numerics = _numerics(ETA, delta_lanczos_depth=FULL_DEPTH)
    res = _quiet(lambda: RemainderSolver(engine, sides, numerics,
                                         d_sa=d_sa).refine(
        h1, eri, 4, (2, 2), E + c, V))
    worst = 0.0
    for k in range(3):
        g, dg = _dense_g(h1, eri, sides, engine, E[k] + c, V[k], ETA)
        dm1 = engine.rdms(V[k], 4, (2, 2), spin=None)[0]
        r = g - (float(np.sum(D * dm1)) + c)
        z = 1.0 / (1.0 - dg)
        worst = max(worst, abs(res.energies[k] - (E[k] + c + r * z)),
                    abs(res.z[k] - z))
    print(f'full-depth Lanczos with eta against the dense amplitudes: '
          f'{worst:.1e}')
    assert worst < 1e-9


def test_lowdin_is_self_consistent_in_the_regularized_heff(water_records):
    """Each 'lowdin' root with eta satisfies <c|H_N + Delta_eta(E)|c> = E,
    Delta_eta written out from the dense amplitudes; its Z is
    1 / (1 - <c|dDelta_eta(E)|c>)."""
    h = water_records[ETA]
    h1, eri = _integrals(h)
    sides = h.hybridization.sides()
    engine = PyscfFCISolver()
    E, V = engine.roots(h1, eri, 4, (2, 2), nroots=3, spin=None)
    res = _quiet(lambda: LowdinSolver(engine, sides, _numerics(ETA)).refine(
        h1, eri, 4, (2, 2), E, V))
    h_n = engine.sector_matrix(h1, eri, 4, (2, 2))
    for k in range(3):
        c = np.asarray(res.vectors[k]).ravel()
        g, dg = _dense_g(h1, eri, sides, engine, res.energies[k], c, ETA)
        assert abs(c @ h_n @ c + g - res.energies[k]) < 1e-7
        assert abs(res.z[k] - 1.0 / (1.0 - dg)) < 1e-9


@pytest.fixture(scope='module')
def n2_records():
    """{eta: (record, record with D_SA of the ten lowest states)}: N2/6-31G
    NO CAS(6,6), canonical occupied orbitals (particle side), the weakly
    coupled case of tests/test_downfolding_no_remainder.py."""
    low = run_low_level(nitrogen(), method='rpa', mode='casida',
                        natural_orbitals=True)
    out = {}
    for eta in (0.0, ETA):
        h = _quiet(lambda: build_effective_hamiltonian(
            low, no_space(low, 3, 3), screening='crpa',
            numerics=_numerics(eta)))
        out[eta] = h, _quiet(lambda: h.prepare_delta(((10, None),)))
    yield out
    close_chkfile(low.mf)


def test_remainder_against_lowdin_with_eta(n2_records):
    """With the same eta, 'sa_remainder' against 'lowdin' within the bar
    of the eta = 0 tests (totals and excitation energies), and eta moves
    the energies of both."""
    got = {}
    for eta, (h, hs) in n2_records.items():
        got[eta] = (
            np.asarray(_quiet(lambda: hs.solve(
                'pyscf_fci', delta_method='sa_remainder', nroots=10))),
            np.asarray(_quiet(lambda: h.solve(
                'pyscf_fci', delta_method='lowdin', nroots=10))))
    remainder, lowdin = got[ETA]
    totals = np.abs(remainder - lowdin).max()
    excitation = np.abs((remainder - remainder[0])
                        - (lowdin - lowdin[0])).max()
    moved = np.abs(lowdin - got[0.0][1]).max()
    print(f'eta {ETA}: max |sa_remainder - lowdin| totals {totals:.2e}, '
          f'excitation {excitation:.2e}; lowdin moved by {moved:.2e}')
    assert totals < BAR and excitation < BAR
    assert moved > 1e-6
