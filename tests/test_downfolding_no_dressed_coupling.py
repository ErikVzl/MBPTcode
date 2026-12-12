"""The dressed coupling, delta_coupling=DRESSED (`fock_coupling` with a
`CouplingSelfEnergy`, Downfolding/hybridization.py; the self-energy from
`coupling_self_energy` of methods/rpa.py): Delta folds the quasiparticle
operator F + S between active and environment orbitals, S the static row
form of the G0W0 correlation self-energy with the internal orbital over
every orbital (S_te = Re Sigma_te(eps_t)), and the environment levels are
eigh[F + diag S] (docs/methods/downfolding.md, the dressed coupling).

- the kernels: the rectangular and the diagonal samples are the elements of
  the square `fitted_self_energy_matrix_imaginary_axis` (random factors);
- the samples of a space: the blocks Delta needs equal those elements of
  the square routine on the space's factors (imagfrequency, water; space-time,
  NH3 on G1), and full G in a rotated basis is T^T S T of the canonical one;
  with the internal orbital over the environment and in the averaged form
  the active block is Sigma_bar^E (`environment_self_energy`), the check of
  the prototype;
- the coupling: with S scaled to zero it is the bare coupling to the bit
  (blocks, levels, every energy, the Loewdin roots); otherwise its blocks
  are (F + S) U with the levels of F + diag S, e_singles stays the bare one,
  the diagnostics record the norms, the shifts and the settings;
- pins against the DownfoldQuest prototype (tests/delta_local/dq_sigc.py at
  SIGC_G=full, SIGC_E=row, SIGC_LEVELS=diag; produced on 2026-12-11 by a
  throwaway script, not imported here): water/6-31G PBE0 and HF, NO
  CAS(4,4) with both blocks rotated, and benzene/cc-pVDZ RHF pi NO CAS(6,6);
- refusals: casida, method='hf', an unrestricted reference, an unknown name.

Every build here uses bare_integrals='exact' (_exact).
"""
import warnings
from dataclasses import fields, replace

import numpy as np
import pytest
from pyscf.scf.hf import get_jk

from src.Base.numerics.numerics import Numerics, numerics_or_default
from src.Base.utils.grids.analytic_continuation import pade_nodes
from src.EffectiveHamiltonian.Downfolding import (build_effective_hamiltonian,
                                                  run_low_level)
from src.EffectiveHamiltonian.Downfolding.hybridization import (
    COUPLING_BLOCKS, COUPLINGS, DRESSED, SAME_KIND_BLOCKS)
from src.EffectiveHamiltonian.Downfolding.methods import rpa
from src.EffectiveHamiltonian.Downfolding.methods import LOW_LEVEL
from src.EffectiveHamiltonian.orbital_basis import semicanonical_rotation
from src.SingleReference.GW.imaginary_axis import (
    GW_DENSITY_W_FIT_TIKHONOV, fitted_self_energy_block_imaginary_axis,
    fitted_self_energy_diagonal_imaginary_axis,
    fitted_self_energy_matrix_imaginary_axis, screening_fit_grid)
from tests.downfolding_oracle import OH, unrestricted
from tests.no_downfolding import (G1, PIN_TOL, ammonia, benzene,
                                  benzene_pi_space, close_chkfile, no_space,
                                  random_basis, water)
from tests.test_downfolding_no_two_channels import _spaces as two_channel_spaces

#: the prototype's numbers (dq_sigc.py, full G, row form, diagonal levels)
#: on the systems of the fixtures: the Frobenius norms of b_particle and
#: b_hole, the levels, e_singles and the three lowest exact-Loewdin totals
#: (Eh) with screening='crpa', sigma='averaged'
PROTOTYPE = {
    'pbe0': dict(b_particle=0.6776042546676858, b_hole=0.26695068548830386,
                 lam_v_min=0.6395860558592319, lam_v_sum=6.478271211618646,
                 lam_o_max=-0.42708509083338214, lam_o_sum=-21.82672558873635,
                 e_singles=-0.000319559077827996,
                 energies=[-76.15478995609956, -75.72224488624187,
                           -75.66496414380762]),
    'hf': dict(b_particle=0.6797166919002703, b_hole=0.2911701228517856,
               lam_v_min=0.585330290291912, lam_v_sum=6.4241375915747945,
               lam_o_max=-0.44023241171680544, lam_o_sum=-22.037947385546925,
               e_singles=-1.0349540850771337e-10,
               energies=[-76.12777754050602, -75.65811293479305,
                         -75.60656340388772]),
}

#: the agreement asked of the coupling's numbers with the prototype's: the
#: two contract the same samples in another order (T^T S T of the full
#: matrix there, rotated factors here), which agree to 2e-16; the Pade
#: continuation of the diagonal of a virtual NO at 1.16 Ha (HF water) moves
#: that by 3.4e-8 Ha, the largest difference measured (2026-12-11)
PROTOTYPE_TOL = 1e-7


def _quiet(call):
    """call() with the warnings of Sigma^E near its poles silenced: the
    water NOs lie near the window's edge (tests/test_downfolding_no_sigma.py)
    and these tests are about the coupling."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return call()


# ------------------------------------------------------------- the kernels

def _random_fit(seed=0, naux=7, nmo=9, nocc=4, indefinite=False):
    """Random three-index factors, orbital energies, and a W grid of the
    shape the kernels take (W symmetric positive definite, below 1, as the
    RPA's on the imaginary axis; indefinite: W - 1 of either sign, which the
    diagonal kernel takes through (W - 1) B instead of the Cholesky factor
    of 1 - W)."""
    rng = np.random.default_rng(seed)
    b = rng.normal(size=(naux, nmo, nmo)) * 0.3
    b = 0.5 * (b + b.transpose(0, 2, 1))
    eps = np.sort(rng.normal(size=nmo))
    eps[nocc:] += 1.0
    points, _, poles = screening_fit_grid(eps, nocc)
    w = []
    for _ in points:
        a = rng.normal(size=(naux, naux)) * 0.1
        w.append(np.eye(naux) + a + a.T if indefinite
                 else np.linalg.inv(np.eye(naux) + a @ a.T))
    mu = 0.5 * (eps[nocc - 1] + eps[nocc])
    return b, eps - mu, points, np.array(w), poles


@pytest.mark.parametrize('indefinite', [False, True])
def test_kernels_are_the_elements_of_the_square_routine(indefinite):
    """The rectangular block (rows != columns) and the diagonal are the
    elements of `fitted_self_energy_matrix_imaginary_axis` on the rows
    stacked: 1e-12 relative."""
    b, eps_mu, points, w, poles = _random_fit(indefinite=indefinite)
    query = np.linspace(0.1, 3.0, 5)
    left, right = [0, 2, 3], [1, 4, 5, 6, 8]
    args = (eps_mu, points, w, query, poles, GW_DENSITY_W_FIT_TIKHONOV)
    rows = left + right
    full = fitted_self_energy_matrix_imaginary_axis(b[:, rows], *args)
    block = fitted_self_energy_block_imaginary_axis(b[:, left], b[:, right],
                                                    *args)
    diagonal = fitted_self_energy_diagonal_imaginary_axis(b[:, right], *args)
    scale = np.abs(full).max()
    n = len(left)
    assert block.shape == (len(query), n, len(right))
    assert np.abs(block - full[:, :n, n:]).max() < 1e-12 * scale
    assert np.abs(diagonal - np.einsum('qee->qe', full[:, n:, n:])).max() \
        < 1e-12 * scale


# ------------------------------------------------------------- the samples

@pytest.fixture(scope='module')
def mfs():
    out = {xc: water(xc, df=True) for xc in ('pbe0', 'hf')}
    yield out
    for mf in out.values():
        close_chkfile(mf)


@pytest.fixture(scope='module')
def lows(mfs):
    """{xc: (casida run with natural orbitals, imagfrequency run)}."""
    return {xc: (run_low_level(mf, method='rpa', mode='casida',
                               natural_orbitals=True),
                 run_low_level(mf, method='rpa', mode='imagfrequency'))
            for xc, mf in mfs.items()}


@pytest.fixture(scope='module')
def spaces(lows):
    """{xc: the NO CAS(4,4) with both blocks rotated}."""
    return {xc: no_space(cas, 2, 2, rotate_occupied=True)
            for xc, (cas, _) in lows.items()}


@pytest.fixture(scope='module')
def nh3():
    mf = ammonia('pbe0')
    yield mf
    close_chkfile(mf)


@pytest.fixture(scope='module')
def nh3_lows(nh3):
    return (run_low_level(nh3, method='rpa', mode='casida',
                          natural_orbitals=True),
            run_low_level(nh3, method='rpa', mode='space-time', numerics=G1))


def _nodes(low):
    return pade_nodes(numerics_or_default(low.numerics).quadrature)


def _square_samples(low, space, rotated=True):
    """The square routine on every orbital of the space's basis (rows rotated
    by T, the internal orbital over every canonical orbital) at the Pade
    nodes, on the route's factors; rotated=False: the canonical matrix."""
    T = (semicanonical_rotation(space.basis, space, low.eps)[0]
         if rotated else np.eye(len(low.eps)))
    points, w = rpa._screening_grid(low)
    poles = screening_fit_grid(low.eps, low.nocc, low.numerics)[2]
    mu = 0.5 * (low.eps[low.nocc - 1] + low.eps[low.nocc])
    if low.mode == 'space-time':
        x, d = low.cache['factors']
        pairs = ((x @ T)[:, :, None] * x[:, None, :]).reshape(len(x), -1)
        b = (d.T @ pairs).reshape(d.shape[1], len(low.eps), len(low.eps))
    else:
        b = np.einsum('Qpm,pt->Qtm', low.factors, T)
    return fitted_self_energy_matrix_imaginary_axis(
        b, low.eps - mu, points, w, _nodes(low), poles,
        GW_DENSITY_W_FIT_TIKHONOV), T


@pytest.mark.parametrize('route', ['imagfrequency', 'space-time'])
def test_needed_blocks_are_the_full_matrix(route, lows, spaces, nh3_lows):
    """`coupling_self_energy_samples` (rows the active orbitals, columns
    the environment) against the same elements of the square routine on
    the rotated factors: 1e-12 relative."""
    if route == 'imagfrequency':
        low, space = lows['pbe0'][1], spaces['pbe0']
    else:
        low, space = nh3_lows[1], no_space(nh3_lows[0], 3, 3,
                                           rotate_occupied=True)
    act, env = space.act, space.env
    block, diagonal = rpa.coupling_self_energy_samples(low, space, act, env,
                                                       _nodes(low))
    full, _ = _square_samples(low, space)
    scale = np.abs(full).max()
    err_b = np.abs(block - full[:, act][:, :, env]).max() / scale
    err_d = np.abs(diagonal - np.einsum('qee->qe',
                                        full[:, env][:, :, env])).max() / scale
    print(f'{route}: block {err_b:.1e}, diagonal {err_d:.1e} (relative)')
    assert err_b < 1e-12 and err_d < 1e-12


def test_space_time_builds(nh3_lows):
    """The dressed coupling on space-time (NH3, G1, NO CAS(6,6) with both
    blocks rotated): built from the route's own samples, finite, recorded."""
    cas, st = nh3_lows
    h = _build(st, no_space(cas, 3, 3, rotate_occupied=True), DRESSED)
    dressing = h.diagnostics['fock_coupling']['dressing']
    assert dressing['self_energy']['route'] == 'space-time'
    assert np.all(np.isfinite(h.hybridization.b_particle))
    assert dressing['norms']['av_ev']['S'] > 1e-4


def test_rotated_is_the_rotation_of_the_canonical_matrix(lows, spaces):
    """Full G: S in the rotated basis is T^T S T of the canonical matrix
    (the internal sum over every orbital is basis free): 1e-12 relative."""
    low, space = lows['pbe0'][1], spaces['pbe0']
    canonical, _ = _square_samples(low, space, rotated=False)
    T = semicanonical_rotation(space.basis, space, low.eps)[0]
    rotated = np.einsum('pi,qpr,rj->qij', T, canonical, T)
    act, env = space.act, space.env
    block, diagonal = rpa.coupling_self_energy_samples(low, space, act, env,
                                                       _nodes(low))
    scale = np.abs(canonical).max()
    assert np.abs(block - rotated[:, act][:, :, env]).max() < 1e-12 * scale
    assert np.abs(diagonal - np.einsum('qee->qe', rotated[:, env][:, :, env])
                  ).max() < 1e-12 * scale


@pytest.mark.parametrize('rotated', [False, True])
def test_environment_internal_is_sigma_bar(rotated, lows, spaces):
    """With the internal orbital over the environment (G^E) the active
    block is the samples of Sigma_bar^E, and continued in the averaged form
    `environment_self_energy(..., 'averaged')`: the prototype's check of
    the plumbing, 1e-12 (canonical: the identity basis's space without a
    basis, the canonical CAS(4,4) of the same indices)."""
    low, space = lows['pbe0'][1], spaces['pbe0']
    if not rotated:
        space = replace(space, basis=None)
    act = space.act
    nodes = _nodes(low)
    block, _ = rpa.coupling_self_energy_samples(low, space, act, act, nodes,
                                                internal=space.env)
    want = rpa.environment_self_energy_samples(low, space, nodes)
    assert np.abs(block - want).max() < 1e-12 * np.abs(want).max()
    z = rpa._mid_gap(rpa._channels(low, space)[0]) + 1j * nodes
    eps_act = rpa._channels(low, space)[0].eps[act]
    got = rpa.continued_self_energy(z, block, eps_act, 'averaged')
    ref = _quiet(lambda: rpa.environment_self_energy(low, space, 'averaged'))
    err = np.abs(got - ref).max()
    print(f'rotated={rotated}: |Sigma_bar| up to {np.abs(ref).max():.2e}, '
          f'difference {err:.1e}')
    assert np.abs(ref).max() > 1e-3 and err < 1e-12


# ------------------------------------------------------------ the coupling

# Pinned to bare_integrals='exact' (merge with df-integrals, 2026-12-12): the
# checks rebuild F from the exact J/K and the prototype pins were made with
# exact integrals; under the 'df' default F carries the fit error (1e-4 Ha
# on the levels here), which is df-integrals' concern, not this coupling's.
def _exact(low):
    """The run's own numerics with bare_integrals='exact'."""
    n = numerics_or_default(low.numerics)
    return replace(n, downfolding=replace(n.downfolding, bare_integrals='exact'))


def _build(low, space, coupling, **kw):
    kw.setdefault('numerics', _exact(low))
    return _quiet(lambda: build_effective_hamiltonian(
        low, space, screening='crpa', sigma='averaged',
        delta_coupling=coupling, **kw))


def _scaled(factor):
    """A stand-in for rpa.coupling_self_energy whose S is scaled."""
    original = rpa.coupling_self_energy

    def scaled(low, active_space):
        s = original(low, active_space)
        return replace(s, particle=factor * s.particle,
                       hole=factor * s.hole,
                       virtual_shift=factor * s.virtual_shift,
                       occupied_shift=factor * s.occupied_shift)
    return scaled


@pytest.mark.parametrize('xc', ['pbe0', 'hf'])
def test_zero_self_energy_is_the_bare_coupling(xc, lows, spaces,
                                               monkeypatch):
    """S scaled to zero: the dressed coupling is the bare one to the bit,
    its blocks, levels, e_singles and every energy, and the exact Loewdin
    roots."""
    low, space = lows[xc][1], spaces[xc]
    bare = _build(low, space, 'bare')
    monkeypatch.setattr(LOW_LEVEL['rpa'], 'coupling_self_energy',
                        _scaled(0.0))
    zero = _build(low, space, DRESSED)
    cb, cz = bare.hybridization, zero.hybridization
    for name in ('b_particle', 'lam_virtual', 'b_hole', 'lam_occupied',
                 'eps_active'):
        assert np.array_equal(getattr(cb, name), getattr(cz, name)), name
    assert cz.norms == cb.norms and cz.left_out == cb.left_out
    assert cz.e_singles == cb.e_singles and cz.coupling == DRESSED
    for f in fields(bare.energies):
        if f.name not in ('diagnostics', 'numerical_flags'):
            assert getattr(bare.energies, f.name) == \
                getattr(zero.energies, f.name), f.name
    for k in (0, 1, 2):
        assert np.array_equal(bare.g_eff[k], zero.g_eff[k])
    roots = [h.solve('pyscf_fci', delta_method='lowdin', nroots=3)
             for h in (bare, zero)]
    assert np.array_equal(*roots)


@pytest.fixture(scope='module')
def dressed(lows, spaces):
    return {xc: _build(lows[xc][1], spaces[xc], DRESSED) for xc in lows}


@pytest.mark.parametrize('xc', ['pbe0', 'hf'])
def test_blocks_are_the_dressed_operator(xc, mfs, lows, spaces, dressed):
    """b = (F + S) U with U, lam from eigh[F + diag S] on each side, S the
    record's own `coupling_self_energy`; e_singles the bare one."""
    mf, low, space = mfs[xc], lows[xc][1], spaces[xc]
    h = dressed[xc]
    c = h.hybridization
    s = _quiet(lambda: rpa.coupling_self_energy(low, space))
    T = semicanonical_rotation(space.basis, space, mf.mo_energy)[0]
    mo = mf.mo_coeff @ T
    j, k = get_jk(mf.mol, mf.make_rdm1())
    F = mo.T @ (mf.get_hcore() + j - 0.5 * k) @ mo
    act, ev, i = space.act, space.env_virt, space.env_occ
    for b, lam, env, s_block, shift in (
            (c.b_particle, c.lam_virtual, ev, s.particle, s.virtual_shift),
            (c.b_hole, c.lam_occupied, i, s.hole, s.occupied_shift)):
        level = F[np.ix_(env, env)] + np.diag(shift)
        assert np.abs(np.sort(np.linalg.eigvalsh(level)) - lam).max() < 1e-12
        source = F[np.ix_(act, env)] + s_block
        want = source @ np.linalg.solve(level, source.T)
        got = b @ (b.T / lam[:, None])
        assert np.abs(got - want).max() < 1e-9
    bare = _build(low, space, 'bare')
    assert c.e_singles == bare.hybridization.e_singles
    assert np.abs(s.particle).max() > 1e-3 and np.abs(s.hole).max() > 1e-3


@pytest.mark.parametrize('xc', ['pbe0', 'hf'])
def test_agrees_with_the_prototype(xc, dressed):
    """The DownfoldQuest prototype's numbers (PROTOTYPE): norms and levels
    to PROTOTYPE_TOL, the exact-Loewdin totals to PIN_TOL."""
    h, want = dressed[xc], PROTOTYPE[xc]
    c = h.hybridization
    got = dict(b_particle=np.linalg.norm(c.b_particle),
               b_hole=np.linalg.norm(c.b_hole),
               lam_v_min=c.lam_virtual.min(), lam_v_sum=c.lam_virtual.sum(),
               lam_o_max=c.lam_occupied.max(), lam_o_sum=c.lam_occupied.sum(),
               e_singles=c.e_singles)
    for name, value in got.items():
        assert abs(value - want[name]) < PROTOTYPE_TOL, (name, value)
    roots = h.solve('pyscf_fci', delta_method='lowdin', nroots=3)
    err = np.abs(roots - want['energies']).max()
    print(f'{xc}: largest difference of the Loewdin totals {err:.1e} Eh')
    assert err < PIN_TOL


@pytest.mark.parametrize('blocks', ['all', 'same_kind'])
def test_diagnostics_record(blocks, lows, spaces):
    """diagnostics['fock_coupling']: the choice, the norms of F, S and
    F + S per folded block, the level shifts and the self-energy settings;
    the rows of a block not folded stay zero."""
    low, space = lows['pbe0'][1], spaces['pbe0']
    h = _build(low, space, DRESSED, delta_blocks=blocks)
    record = h.diagnostics['fock_coupling']
    assert record['coupling'] == DRESSED
    dressing = record['dressing']
    assert dressing is h.hybridization.dressing
    folded = COUPLING_BLOCKS if blocks == 'all' else SAME_KIND_BLOCKS
    assert set(dressing['norms']) == set(folded)
    for name in folded:
        n = dressing['norms'][name]
        assert set(n) == {'F', 'S', 'F+S'} and n['S'] > 1e-4
    for side in ('virtual', 'occupied'):
        shifts = dressing['level_shifts'][side]
        assert shifts['min'] <= shifts['median'] <= shifts['max']
    assert dressing['self_energy']['internal'] == 'all'
    assert dressing['self_energy']['route'] == 'imagfrequency'
    n_occ = space.n_act_occ
    if blocks == 'same_kind':
        assert np.all(h.hybridization.b_particle[:n_occ] == 0.0)
        assert np.all(h.hybridization.b_hole[n_occ:] == 0.0)


# ------------------------------------------------------------- benzene pin

#: the prototype on benzene/cc-pVDZ RHF, pi NO CAS(6,6) (`benzene_pi_space`,
#: canonical occupied orbitals), screening='crpa', sigma='averaged'
BENZENE = dict(b_particle=0.32764810015939216, lam_v_min=0.15196780225868062,
               lam_v_sum=129.8346908672806,
               energies=[-231.62079700249262, -231.4631957580946,
                         -231.43425830462363])


def test_benzene_agrees_with_the_prototype():
    mf = benzene()
    try:
        cas = run_low_level(mf, method='rpa', mode='casida',
                            natural_orbitals=True)
        low = run_low_level(mf, method='rpa', mode='imagfrequency')
        h = _build(low, benzene_pi_space(cas), DRESSED)
    finally:
        close_chkfile(mf)
    c = h.hybridization
    # canonical occupied orbitals: the hole side is the SCF residual and
    # the symmetry-forbidden S(pi*, sigma), zero to rounding
    assert np.linalg.norm(c.b_hole) < 1e-10
    got = dict(b_particle=np.linalg.norm(c.b_particle),
               lam_v_min=c.lam_virtual.min())
    for name, value in got.items():
        assert abs(value - BENZENE[name]) < PROTOTYPE_TOL, (name, value)
    # the sum of the 90 environment virtual levels, up to 3.9 Ha, holds the
    # continuation of the diagonal far above the gap, where the Thiele fit
    # amplifies a difference of the samples at rounding (7.9e-6 Ha measured)
    err_sum = abs(c.lam_virtual.sum() - BENZENE['lam_v_sum'])
    roots = h.solve('pyscf_fci', delta_method='lowdin', nroots=3)
    err = np.abs(roots - BENZENE['energies']).max()
    print(f'benzene: levels up to {c.lam_virtual.max():.2f} Ha, their sum '
          f'{err_sum:.1e} Ha from the prototype, the Loewdin totals {err:.1e}')
    assert err_sum < 1e-4
    assert err < PIN_TOL


# -------------------------------------------------------------- refusals

def test_refusals(lows, spaces):
    """casida and method='hf' have no samples of Sigma_c for the coupling
    (NotImplementedError naming imagfrequency); an unknown coupling is a
    ValueError; DRESSED is one of COUPLINGS."""
    assert DRESSED in COUPLINGS
    cas, _ = lows['pbe0']
    space = spaces['pbe0']
    with pytest.raises(NotImplementedError, match="imagfrequency"):
        _build(cas, space, DRESSED)
    with pytest.raises(NotImplementedError, match="imagfrequency"):
        build_effective_hamiltonian(run_low_level(cas.mf, method='hf'),
                                    space, delta_coupling=DRESSED)
    with pytest.raises(ValueError, match='delta_coupling'):
        build_effective_hamiltonian(cas, space, delta_coupling='qp')


def test_unrestricted_stays_refused():
    low = run_low_level(unrestricted(OH, 1), method='rpa',
                        mode='imagfrequency')
    pair = two_channel_spaces(low.mf, random_basis(low))
    with pytest.raises(NotImplementedError, match='unrestricted.*delta=False'):
        build_effective_hamiltonian(low, pair, delta_coupling=DRESSED)


def test_canonical_space_builds_nothing(lows, spaces):
    """A space without a basis has no coupling, dressed or not."""
    low, space = lows['pbe0'][1], replace(spaces['pbe0'], basis=None)
    h = _build(low, space, DRESSED)
    assert h.hybridization is None and 'fock_coupling' not in h.diagnostics


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-v']))


def test_dressed_on_the_density_fitted_integrals(mfs, lows, spaces):
    """The default bare_integrals='df' (merge with df-integrals): the dressed
    coupling stands on the fitted F, records 'df', and differs from the exact
    build by the fit error only (levels and the Delta-folded energy)."""
    low, space = lows['pbe0'][1], spaces['pbe0']
    assert getattr(mfs['pbe0'], 'with_df', None) is not None
    fitted = _build(low, space, DRESSED, numerics=numerics_or_default(low.numerics))
    exact = _build(low, space, DRESSED)
    assert fitted.diagnostics['bare_integrals']['used'] == 'df'
    assert exact.diagnostics['bare_integrals']['used'] == 'exact'
    a, b = fitted.hybridization, exact.hybridization
    for x, y in ((a.lam_virtual, b.lam_virtual), (a.lam_occupied, b.lam_occupied)):
        assert np.abs(x - y).max() < 1e-3
    assert 'dressing' in fitted.diagnostics['fock_coupling']
    assert abs(fitted.diagnostics['fock_coupling']['dressing']['norms']['av_ev']['S']
               - exact.diagnostics['fock_coupling']['dressing']['norms']['av_ev']['S']) < 1e-9
