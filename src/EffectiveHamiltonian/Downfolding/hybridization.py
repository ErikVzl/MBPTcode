"""The Fock coupling a rotated orbital basis creates between the active and
the environment orbitals: what Delta folds (spec 6, 6e).

A rotation of the canonical orbitals inside the occupied and inside the
virtual space (natural orbitals, `OrbitalBasis`) leaves the reference's own
operator F_s = T^T diag(eps) T non-diagonal between active and environment
orbitals of the same space. That coupling, and nothing else, is what Delta
folds:

    F_s  = T^T diag(eps) T               the reference's own operator
    F    = C^T (h0 + J[D] - K[D]/2) C     the bare Fock operator, its J, K
                                          those of the bare v (below)
           (spin s of an unrestricted reference: C^s^T (h0 + J[D_a + D_b]
           - K[D_s]) C^s, spec 6c; the coupling conserves spin, one per spin)
    lam_E, U_E = eigh F(E_v, E_v);  lam_I, U_I = eigh F(I, I)
    B_p  = F_s(A_v, E_v) U_E               an electron leaves the active space
    B_h  = F_s(A_o, I) U_I                 an electron enters it

J and K are those of the rest of the bare Hamiltonian
(numerics.downfolding.bare_integrals): from the mean field's own density fit
under 'df', the default, when it has one, else exact four-centre ones.
For canonical orbitals F_s is diagonal and the coupling is identically zero
on any reference. X = F - F_s, the exchange part Sigma_x - v_xc of the bare
Fock operator on a reference that is not HF, is not folded between active
and environment orbitals (spec 6e); its norms are reported.

That is the default, coupling='rotation'. coupling='bare' folds the blocks of
the bare Fock operator itself instead: the rotation and X together, so that
the coupling, the levels lam and the active one-body part (the core Fock
operator, h_eff) all come from the one operator F. On HF the two are the
same, to the SCF residual of a converged HF; a density-fitted HF differs by
its fit error when F is built on exact integrals (bare_integrals='exact'),
and by its SCF residual alone when F is built on its own fit ('df'). On a
reference that is not HF, 'bare' is not zero for canonical orbitals: X
couples them too, and a space that should fold it takes an orbital basis
(the identity rotation for canonical orbitals).

With 'bare' every active row has a coupling on both sides (spec
2026-12-07-fock-coupling): the particle side folds F(A, E_v) U_E, the
same-kind block 'av_ev' F(A_v, E_v) and the cross-kind 'ao_ev' F(A_o, E_v);
the hole side F(A, I) U_I, 'ao_i' F(A_o, I) and 'i_av' F(A_v, I). The
cross-kind blocks of F_s are zero by construction (a rotation keeps occupied
and virtual orbitals apart), so with 'rotation' they fold nothing. The
environment's own occupied-virtual block F(I, E_v) ('i_ev') stays out of
Delta (its levels must be filled or empty): it is part of the starting
point, and its second-order energy, the environment's singles energy

    e_singles = -g sum_{i in I, e in E_v} |F~_ie|^2 / (lam_e - lam_i),
    F~ = U_I^T F(I, E_v) U_E,

goes into E_0 (`Coupling.e_singles`, with 'bare' and DRESSED). With
'rotation' and 'bare' the correlation part <t|Sigma_c|e> is left out
everywhere.

coupling=DRESSED, the dressed coupling, folds the quasiparticle operator
F + S instead, S a static form of the G0W0 correlation self-energy Sigma_c
of the reference with the internal orbital over every orbital, which the
low-level method supplies (`CouplingSelfEnergy`, `coupling_self_energy` of
methods/rpa.py):

    S_te = Re Sigma_c,te(eps_t)            the row form, at the active energy
    lam_E, U_E = eigh[F(E_v, E_v) + diag S_ee];  lam_I, U_I likewise on I
    B_p  = [F + S](A, E_v) U_E;  B_h = [F + S](A, I) U_I

with S_ee = Re Sigma_c,ee(eps_e) the diagonal of the environment, eps the
semicanonical energies of the rotated basis. e_singles stays that of the
bare F and its bare levels (a deliberate, open choice; excitation energies
do not see it). Why F + S between active and environment orbitals counts
nothing twice (Sigma_bar, the CI, e_c_hybridization, the cRPA screening):
docs/methods/downfolding.md, the dressed coupling.

Delta itself is energy dependent, Delta_tu(w) = sum_e b_te b_ue / (w - lam_e)
(particle side) + sum_i b_ti b_ui / (w - lam_i) (hole side), and is solved by
the dynamic backends of solvers/dynamic_backends.py. Both sides are folded
whenever their coupling is nonzero (`DEFAULT_BLOCKS`): with 'rotation' the
hole side exists only for a rotated occupied block (`rotate_occupied=True`)
with at least one active occupied orbital, and for canonical occupied
orbitals B_h is exactly zero. Its two static forms live here: a one-body matrix D added to h, and a
constant c added to the energy, D_tu = 1/2 [Delta_tu(w_t) + Delta_tu(w_u)]
at one energy per orbital, each side on its own orbitals (the particle side
on the active virtual, the hole side on the active occupied ones):

- 'static_mf' (`static_mf_delta`): w = the mean-field orbital energies
  eps_active, on both sides; nothing is solved first.
- 'static_sa' (`state_averaged_delta`): w = the removal energies of the
  active virtual orbitals (particle side, `removal_moment`) and the
  attachment energies of the active occupied orbitals (hole side,
  `attachment_moment`), averaged over a declared set of states, from their
  density matrices; the record builds it once with
  `DownfoldedHamiltonian.prepare_delta` and keeps it as `Coupling.d_sa`.

The hole part of a static form is a one-body term with the sign of the
particle one plus the constant c = -g tr(D_hole), g the spin weight
(`spin_weight`): the static hole operator sum D_h a_t a+_u is a constant
minus a one-body term. Without a hole side c = 0.

Where w meets a level lam with a coupling, 1/(w - lam) diverges (an
intruder state). numerics.downfolding.delta_regularization, eta, replaces
every denominator x of both forms by Re 1/(x + i eta) = x / (x^2 + eta^2),
the kernel of the dynamic methods (`delta_kernel` of
solvers/dynamic_backends.py), so that D_SA and Delta(E) of 'sa_remainder'
agree; eta = 0, the default, is the unregularized form bit for bit.
`state_averaged_delta` reports, on request, how close each side comes to
such a level.
"""
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
from pyscf import scf
from pyscf.df import df_jk
from pyscf.scf.hf import get_jk

from src.Base.numerics.constants import \
    DOWNFOLDING_DELTA_REPORT_COUPLING_FLOOR
from src.Base.numerics.numerics import numerics_or_default
from src.Base.utils.choices import require_choice
from src.EffectiveHamiltonian.solvers.dynamic_backends import delta_kernel

from .spin import spin_weight

#: the active-environment blocks of the coupling: the same-kind ones a
#: rotation inside the occupied and inside the virtual space can create,
#: active virtual - environment virtual ('av_ev', particle side) and active
#: occupied - inactive occupied ('ao_i', hole side), and the cross-kind ones
#: of the bare Fock operator of a reference that is not HF, active occupied -
#: environment virtual ('ao_ev', particle side) and inactive occupied - active
#: virtual ('i_av', hole side)
COUPLING_BLOCKS = ('av_ev', 'ao_i', 'ao_ev', 'i_av')

#: the two same-kind blocks only, the coupling before the cross-kind blocks
#: (delta_blocks='same_kind'): kept to measure what the cross-kind ones do
SAME_KIND_BLOCKS = ('av_ev', 'ao_i')

#: build_effective_hamiltonian's delta_blocks: the blocks each name folds
DELTA_BLOCKS = {'all': COUPLING_BLOCKS, 'same_kind': SAME_KIND_BLOCKS}

#: the rows of each block: (side, rows), rows 'occupied' (the first
#: n_act_occ) or 'virtual' (the rest)
_BLOCK_ROWS = {'av_ev': ('particle', 'virtual'), 'ao_ev': ('particle', 'occupied'),
               'ao_i': ('hole', 'occupied'), 'i_av': ('hole', 'virtual')}

#: the name of the dressed coupling, the bare Fock operator dressed with the
#: static G0W0 correlation self-energy (full G), F + S: the one place it is
#: spelt; code, tests and messages refer to it through this constant
DRESSED = 'dressed'

#: the operators the coupling may be taken from (`fock_coupling`): the
#: reference's own operator in the rotated basis, F_s = T^T diag(eps) T (the
#: rotation only, the default), the bare Fock operator F (the rotation and
#: X = Sigma_x - v_xc between active and environment orbitals), or F + S,
#: S the static correlation self-energy (DRESSED, `CouplingSelfEnergy`)
COUPLINGS = ('rotation', 'bare', DRESSED)

#: the blocks Delta folds: all four, every active-environment block of the
#: operator the coupling is taken from. With 'rotation' these are the blocks
#: whose coupling the E_0 term e_c_hybridization contains (spec 6b; the
#: cross-kind ones are zero there); with 'bare' the partition of F's one-body
#: part is complete (spec 2026-12-07-fock-coupling). A side whose rows are
#: all zero gives no side (`Coupling.sides`)
DEFAULT_BLOCKS = COUPLING_BLOCKS

#: the static forms of Delta: a one-body D added to h and a constant, solved
#: by any solver
STATIC_METHODS = ('static_sa', 'static_mf')

#: the values of delta_method that `DownfoldedHamiltonian.solve` takes
#: besides None (which is 'linearized') and False (no Delta)
DELTA_METHODS = ('linearized', 'lowdin', 'sa_remainder') + STATIC_METHODS


class DeltaOffWarning(UserWarning):
    """An active space on a rotated orbital basis built without Delta
    (`delta=False`): the coupling the rotation creates between active and
    environment orbitals is left out, and the result is the static
    Hamiltonian only."""


class StaticDeltaWarning(UserWarning):
    """delta_method='static_mf': Delta evaluated once, at the mean-field
    orbital energies of the active orbitals, instead of at the energy of
    each state. It is far from exact Loewdin, and further as the basis
    grows (the message gives the benzene benchmark of the handoff), so it
    warns on every use, with the flag 'delta_static_mf'. Its hole side
    (a rotated occupied block) is less trustworthy still than its particle
    side (spec 6): evaluated at the mean-field energies of the active
    occupied orbitals, it has poles at the occupied levels lam_occupied,
    where such an energy meets one of them."""


@dataclass(frozen=True)
class CouplingSelfEnergy:
    """The static correlation self-energy S that the dressed coupling
    (DRESSED) adds to the bare Fock operator, one spin channel, in the
    semicanonical orbitals of its active space; what a low-level method
    hands `fock_coupling` (`coupling_self_energy` of methods/rpa.py).

    particle: (n_act, n_ev), S(A, E_v): rows `space.act` (occupied first),
        columns `space.env_virt`; row t at its active orbital's energy,
        S_te = Re Sigma_c,te(eps_t).
    hole: (n_act, n_i), S(A, I): columns `space.env_occ`, likewise.
    virtual_shift: (n_ev,), S_ee = Re Sigma_c,ee(eps_e), added to the
        diagonal of F(E_v, E_v) before its levels are taken.
    occupied_shift: (n_i,), S_ii = Re Sigma_c,ii(eps_i), likewise on F(I, I).
    settings: {name: value}, how S was computed (the internal orbitals, the
        static form, the route, the sampling), copied into the diagnostics.
    """
    particle: np.ndarray
    hole: np.ndarray
    virtual_shift: np.ndarray
    occupied_shift: np.ndarray
    settings: dict


@dataclass(frozen=True)
class Coupling:
    """The Fock coupling of one spin channel between its active and its
    environment orbitals, in the semicanonical basis of its active space.

    b_particle: (n_act, n_ev), the coupling's F(A, E_v) U_E: the active
        virtual rows the block 'av_ev', the active occupied rows 'ao_ev'
        (zero with 'rotation', whose F_s has no cross-kind blocks). Rows
        follow `space.act` (occupied first). With DRESSED [F + S](A, E_v) U_E.
    lam_virtual: (n_ev,), the levels of the environment virtual orbitals,
        eigenvalues of the bare Fock operator F(E_v, E_v) (with DRESSED of
        F(E_v, E_v) + diag S_ee, `CouplingSelfEnergy.virtual_shift`).
    b_hole: (n_act, n_i), F(A, I) U_I: the active occupied rows 'ao_i', the
        active virtual rows 'i_av'. With DRESSED [F + S](A, I) U_I.
    lam_occupied: (n_i,), eigenvalues of F(I, I) (with DRESSED of F(I, I) +
        diag S_ii).
    eps_active: (n_act,), diag F(A, A).
    norms: {name: Frobenius norm} of each block of COUPLING_BLOCKS, whether
        folded or not (of the dressed b with DRESSED).
    left_out: {name: Frobenius norm} of X = F - F_s between active and
        environment orbitals ('av_ev', 'ao_i', 'ao_ev', 'i_av') and between
        the environment's occupied and virtual ones ('i_ev'): what Delta
        does not fold (0.0 for every block folded with 'bare' and
        DRESSED). Zero for an HF mean field to its SCF residual when F stands
        on the integrals of its SCF (exact ones for an HF without a fit; its
        own fit for a density-fitted one, bare_integrals='df'); the size of
        the fit error on a density-fitted HF whose F is exact
        (bare_integrals='exact').
    blocks: the blocks folded; the rows of a block not in `blocks` are zero.
    n_act_occ: the number of active occupied orbitals (the first rows).
    coupling: the operator b is taken from (COUPLINGS): 'rotation', F_s,
        'bare', F, or DRESSED, F + S.
    d_sa: None, or (D, c), the static form 'static_sa' of Delta
        (`state_averaged_delta`): D (n_act, n_act) is added to h and c to the
        constant. Set by `DownfoldedHamiltonian.prepare_delta`, which
        returns a copy of the record with it. The remainder method
        'sa_remainder' reads it too: its static states are those of h + D.
    e_singles: the environment's singles energy, -g sum_{i, e} |F~_ie|^2 /
        (lam_e - lam_i) with F~ = U_I^T F(I, E_v) U_E and g the channel's
        spin weight (2 restricted, 1 per spin): the second-order energy of
        the block 'i_ev' that Delta does not fold. With 'bare' and DRESSED
        (0.0 with 'rotation', which folds none of X), from the bare F and its
        bare levels with either (DRESSED does not dress it: a deliberate,
        open choice); a constant of E_0.
    dressing: None, or with DRESSED the record of the dressing: 'norms'
        {folded block: {'F', 'S', 'F+S'}: the Frobenius norms of the bare
        operator, of S and of their sum on that block's rows and columns,
        before the rotation into the levels}, 'level_shifts' {'virtual',
        'occupied': {'median', 'min', 'max'} of S_ee and S_ii}, 'levels'
        {'virtual_min', 'virtual_min_bare', 'occupied_max',
        'occupied_max_bare'} and 'self_energy' (`CouplingSelfEnergy.settings`).
        The driver puts it into diagnostics['fock_coupling']['dressing'].
    """
    b_particle: np.ndarray
    lam_virtual: np.ndarray
    b_hole: np.ndarray
    lam_occupied: np.ndarray
    eps_active: np.ndarray
    norms: dict
    left_out: dict
    blocks: tuple
    n_act_occ: int
    d_sa: Optional[tuple] = None
    coupling: str = 'rotation'
    e_singles: float = 0.0
    dressing: Optional[dict] = None

    def sides(self):
        """The coupling as plain data for the dynamic backends of the
        solvers package, [(kind, sigma, lam, b), ...]: kind 'particle' (an
        electron leaves the active space into an environment virtual level
        lam_virtual, b = b_particle) or 'hole' (an electron enters it from an
        inactive occupied level lam_occupied, b = b_hole); b (n_act,
        n_levels) with rows over every active orbital, zero where an orbital
        has no coupling, its column e paired with lam[e]. sigma is None: the
        Coupling of a restricted reference is one channel and each of its
        sides serves both spins (a per-spin coupling would name its spin, 0
        or 1, when Delta exists for two channels). A side appears when one of
        its blocks is folded (`blocks`; particle 'av_ev', 'ao_ev', hole
        'ao_i', 'i_av'), particle first, and a side whose b is identically
        zero is left out, so that no sector is built for it: with 'rotation'
        the hole side of canonical occupied orbitals (b_hole exactly zero)
        or of a space without active occupied orbitals, the particle side
        of a space without active virtual ones. No side at all means no
        Delta."""
        out = []
        for kind, lam, b in (('particle', self.lam_virtual, self.b_particle),
                             ('hole', self.lam_occupied, self.b_hole)):
            folded = any(_BLOCK_ROWS[name][0] == kind for name in self.blocks)
            if folded and np.any(b):
                out.append((kind, None, lam, b))
        return out


def fock_coupling(mf, mo_rotated, T, eps, active_space,
                  blocks=COUPLING_BLOCKS, spin=None, coupling='rotation',
                  with_df=None, self_energy=None):
    """The `Coupling` of one spin channel of the reference `mf`.

    mo_rotated = mo_coeff @ T are the orbitals of the active space, T its
    semicanonical rotation (`semicanonical_rotation`) and eps the canonical
    orbital energies of the reference, all of that channel. The bare Fock
    operator is built from D = mf.make_rdm1() for a restricted reference
    (spin=None), and for spin s (0 alpha, 1 beta) of an unrestricted one
    from (D_a, D_b) = mf.make_rdm1() as h0 + J[D_a + D_b] - K[D_s] (spec
    6c). Its J and K are the exact four-centre ones of `mf.mol` (pyscf's
    `get_jk`, this module's name for it) for with_df None, the default, and
    the fitted ones of a pyscf density-fitting object with_df otherwise
    (`df_jk.get_jk`): the driver hands in the mean field's own `mf.with_df`
    under numerics.downfolding.bare_integrals='df' (its default) when the
    mean field has one, so that F stands on the same integrals as the core
    Fock operator and the bare v of h_eff (`build_effective_hamiltonian`).
    An unrestricted reference without `spin`, or a restricted one with it,
    is refused (ValueError). `blocks` is a subset of COUPLING_BLOCKS (all four by
    default); the rows of a block not in it are zeroed, its norm reported.
    Rows: b_particle's active virtual rows 'av_ev' and active occupied rows
    'ao_ev', b_hole's active occupied rows 'ao_i' and active virtual rows
    'i_av'.

    coupling (COUPLINGS; either spelling, `require_choice`): 'rotation', the
    default, takes b from F_s, the rotation only (its cross-kind blocks are
    zero); 'bare' takes it from F, the rotation and X = F - F_s together.
    The levels lam are those of F either way. `left_out` holds the norms of
    X that Delta does not fold: every block with 'rotation'; with 'bare' the
    blocks it folds are 0.0, and the environment's own occupied-virtual
    block 'i_ev' remains. With 'bare', `e_singles` is that block's
    second-order energy (`Coupling.e_singles`), g = 2 for a restricted
    reference and 1 per spin channel; 0.0 with 'rotation'. Its levels are
    those of F in the environment's occupied and virtual blocks (the
    semicanonical form, the leading term of the renormalized singles, not
    RPA+SE's KS eigenvalues); an environment whose lowest virtual level lies
    at or below its highest occupied one is refused (ValueError).

    coupling=DRESSED takes b from F + S, S the `CouplingSelfEnergy`
    `self_energy` (required with DRESSED, refused otherwise, ValueError),
    and the levels from F + diag S on each environment block
    (`_dressed_coupling`); everything else, e_singles and its aufbau check
    included, is that of 'bare'. Its record of the dressing is
    `Coupling.dressing`."""
    unrestricted = isinstance(mf, scf.uhf.UHF)
    if unrestricted and spin not in (0, 1):
        raise ValueError(
            f'spin={spin!r}: the Fock coupling of an unrestricted reference '
            f'is one per spin channel, spin=0 (alpha) or 1 (beta).')
    if not unrestricted and spin is not None:
        raise ValueError(
            f'spin={spin!r}: a restricted reference is one spin channel; '
            f'leave spin=None.')
    coupling = require_choice(coupling, COUPLINGS, 'coupling')
    if (coupling == DRESSED) != (self_energy is not None):
        raise ValueError(
            f'coupling={coupling!r} with self_energy='
            f'{type(self_energy).__name__}: the dressed coupling '
            f'({DRESSED!r}) takes a CouplingSelfEnergy, the others none.')
    unknown = [b for b in blocks if b not in COUPLING_BLOCKS]
    if unknown:
        raise ValueError(f'unknown coupling blocks {unknown}; the blocks are '
                         f'{COUPLING_BLOCKS}.')
    space = active_space
    if with_df is None:
        def jk(dm):
            return get_jk(mf.mol, dm)
    else:
        def jk(dm):
            return df_jk.get_jk(with_df, dm, hermi=1)
    if unrestricted:
        j, k = jk(np.asarray(mf.make_rdm1()))
        fock = mf.get_hcore() + j[0] + j[1] - k[spin]
    else:
        j, k = jk(mf.make_rdm1())
        fock = mf.get_hcore() + j - 0.5 * k
    F = mo_rotated.T @ fock @ mo_rotated
    F_s = T.T @ (np.asarray(eps)[:, None] * T)
    X = F - F_s
    act, n_occ = space.act, space.n_act_occ
    av, ao, ev, i = (space.virt_active, space.occ_active, space.env_virt,
                     space.env_occ)

    def sub(M, rows, cols):
        return M[np.ix_(rows, cols)]

    lam_virtual, u_e = np.linalg.eigh(sub(F, ev, ev))
    lam_occupied, u_i = np.linalg.eigh(sub(F, i, i))
    source = F_s if coupling == 'rotation' else F
    b_particle = np.zeros((len(act), len(ev)))
    b_particle[n_occ:] = sub(source, av, ev) @ u_e
    b_particle[:n_occ] = sub(source, ao, ev) @ u_e
    b_hole = np.zeros((len(act), len(i)))
    b_hole[:n_occ] = sub(source, ao, i) @ u_i
    b_hole[n_occ:] = sub(source, av, i) @ u_i
    side = {'particle': b_particle, 'hole': b_hole}
    rows = {'occupied': slice(None, n_occ), 'virtual': slice(n_occ, None)}
    norms = {name: float(np.linalg.norm(side[s][rows[r]]))
             for name, (s, r) in ((n, _BLOCK_ROWS[n]) for n in COUPLING_BLOCKS)}
    for name in COUPLING_BLOCKS:
        if name not in blocks:
            s, r = _BLOCK_ROWS[name]
            side[s][rows[r]] = 0.0
    folded_x = tuple(blocks) if coupling != 'rotation' else ()
    left_out = {name: 0.0 if name in folded_x
                else float(np.linalg.norm(sub(X, r, c)))
                for name, (r, c) in (('av_ev', (av, ev)), ('ao_i', (ao, i)),
                                     ('ao_ev', (ao, ev)), ('i_av', (i, av)),
                                     ('i_ev', (i, ev)))}
    e_singles = 0.0
    if coupling != 'rotation' and len(i) and len(ev):
        gap = float(lam_virtual.min() - lam_occupied.max())
        if gap <= 0.0:
            raise ValueError(
                f'the environment levels of the bare Fock operator are not '
                f'aufbau: its lowest virtual level lies {-gap:.3e} Eh at or '
                f'below its highest occupied one, so the environment singles '
                f'have no second-order energy (e_singles); check the orbital '
                f'order of the basis (occupied orbitals first).')
        ft = u_i.T @ sub(F, i, ev) @ u_e
        g = 1 if unrestricted else 2
        e_singles = -g * float(np.sum(
            ft ** 2 / (lam_virtual[None, :] - lam_occupied[:, None])))
    out = Coupling(b_particle, lam_virtual, b_hole, lam_occupied,
                   np.diag(sub(F, act, act)).copy(), norms, left_out,
                   tuple(blocks), n_occ, coupling=coupling,
                   e_singles=e_singles)
    if coupling == DRESSED:
        out = _dressed_coupling(out, F, space, self_energy)
    return out


def _dressed_coupling(bare, F, space, self_energy):
    """The DRESSED `Coupling` from the bare one (`fock_coupling` with the
    bare operator F in the rotated orbitals, its blocks and e_singles) and
    the static self-energy S (`CouplingSelfEnergy`): the levels and U of
    F + diag S on each environment block, b = [F + S](A, env) U, row by row
    as the bare b (so that S = 0 gives the bare coupling to the bit), the
    norms of the new b, the rows of the blocks not folded zeroed, and the
    record `Coupling.dressing`. e_singles, left_out and eps_active are the
    bare coupling's."""
    act, n_occ = space.act, space.n_act_occ
    av, ao, ev, i = (space.virt_active, space.occ_active, space.env_virt,
                     space.env_occ)
    s_p, s_h = (np.asarray(self_energy.particle, dtype=float),
                np.asarray(self_energy.hole, dtype=float))
    shift_v = np.asarray(self_energy.virtual_shift, dtype=float)
    shift_o = np.asarray(self_energy.occupied_shift, dtype=float)
    if (s_p.shape != (len(act), len(ev)) or s_h.shape != (len(act), len(i))
            or shift_v.shape != (len(ev),) or shift_o.shape != (len(i),)):
        raise ValueError(
            f'the self-energy of the dressed coupling does not fit the active '
            f'space: particle {s_p.shape}, hole {s_h.shape}, shifts '
            f'{shift_v.shape} and {shift_o.shape}, for {len(act)} active, '
            f'{len(ev)} environment virtual and {len(i)} inactive occupied '
            f'orbitals.')

    def sub(M, rows, cols):
        return M[np.ix_(rows, cols)]

    lam_virtual, u_e = np.linalg.eigh(sub(F, ev, ev) + np.diag(shift_v))
    lam_occupied, u_i = np.linalg.eigh(sub(F, i, i) + np.diag(shift_o))
    b_particle = np.zeros((len(act), len(ev)))
    b_particle[n_occ:] = (sub(F, av, ev) + s_p[n_occ:]) @ u_e
    b_particle[:n_occ] = (sub(F, ao, ev) + s_p[:n_occ]) @ u_e
    b_hole = np.zeros((len(act), len(i)))
    b_hole[:n_occ] = (sub(F, ao, i) + s_h[:n_occ]) @ u_i
    b_hole[n_occ:] = (sub(F, av, i) + s_h[n_occ:]) @ u_i
    side = {'particle': b_particle, 'hole': b_hole}
    rows = {'occupied': slice(None, n_occ), 'virtual': slice(n_occ, None)}
    norms = {name: float(np.linalg.norm(side[s][rows[r]]))
             for name, (s, r) in ((n, _BLOCK_ROWS[n]) for n in COUPLING_BLOCKS)}
    for name in COUPLING_BLOCKS:
        if name not in bare.blocks:
            s, r = _BLOCK_ROWS[name]
            side[s][rows[r]] = 0.0
    env = {'particle': (ev, s_p), 'hole': (i, s_h)}
    block_norms = {}
    for name in bare.blocks:
        s, r = _BLOCK_ROWS[name]
        cols, s_block = env[s]
        f_block = F[np.ix_(act, cols)][rows[r]]
        s_block = s_block[rows[r]]
        block_norms[name] = {'F': float(np.linalg.norm(f_block)),
                             'S': float(np.linalg.norm(s_block)),
                             'F+S': float(np.linalg.norm(f_block + s_block))}

    def spread(x):
        return ({'median': float(np.median(x)), 'min': float(x.min()),
                 'max': float(x.max())} if len(x) else None)

    dressing = {
        'norms': block_norms,
        'level_shifts': {'virtual': spread(shift_v),
                         'occupied': spread(shift_o)},
        'levels': {
            'virtual_min': float(lam_virtual.min()) if len(ev) else None,
            'virtual_min_bare': (float(bare.lam_virtual.min()) if len(ev)
                                 else None),
            'occupied_max': float(lam_occupied.max()) if len(i) else None,
            'occupied_max_bare': (float(bare.lam_occupied.max()) if len(i)
                                  else None)},
        'self_energy': dict(self_energy.settings)}
    return replace(bare, b_particle=b_particle, lam_virtual=lam_virtual,
                   b_hole=b_hole, lam_occupied=lam_occupied, norms=norms,
                   dressing=dressing)


def removal_moment(h1, eri, dm1, dm2):
    """The generalized Fock matrix of one state K, (norb, norb):

        M1[t, u] = sum_q h1[u, q] dm1[t, q] + sum_qrs (uq|rs) dm2[t, q, r, s],

    h1 and eri (chemist) the static active Hamiltonian K is an eigenstate
    of, and dm1, dm2 its spin-summed density matrices in pyscf's convention,
    dm1[p, q] = <q+ p>, dm2[p, q, r, s] = <p+ r+ s q>. For an eigenstate it
    is the first moment of the removal energies,
    sum_sigma <a_t K|(E_K - H^(N-1))|a_u K>, a symmetric matrix."""
    return (np.einsum('uq,tq->tu', h1, dm1)
            + np.einsum('uqrs,tqrs->tu', eri, dm2))


def attachment_moment(h1, eri, dm1, dm2):
    """The first moment of the attachment energies of one state K,
    (norb, norb), from its density matrices (those of `removal_moment`):

        M1_h[t, u] = 2 h1[t, u] + sum_rs [2 (tu|rs) - (ts|ru)] dm1[r, s]
                     - M1[u, t],

    M1 = removal_moment(h1, eri, dm1, dm2). For an eigenstate K of the
    spin-free Hamiltonian (h1, eri) it is
    sum_sigma <a+_t K|(H^(N+1) - E_K)|a+_u K>, a symmetric matrix: the
    anticommutator {a_t, [H, a+_u]} summed over the two spins, minus the
    removal moment. The 2 is that sum over the two spins of each spatial
    orbital, for a state of any spin; dm1 and dm2 are spin-summed."""
    mean_field = (2.0 * np.asarray(h1)
                  + np.einsum('turs,rs->tu', eri, 2.0 * np.asarray(dm1))
                  - np.einsum('tsru,rs->tu', eri, dm1))
    return mean_field - removal_moment(h1, eri, dm1, dm2).T


def _static_block(b, lam, w, eta):
    """D_tu = 1/2 [Delta_tu(w_t) + Delta_tu(w_u)], Delta_tu(x) = sum_e b_te
    b_ue / (x - lam_e), over the rows of b; rows of b that are zero give
    zero rows and columns, and their w is not read. eta
    (numerics.downfolding.delta_regularization): each 1 / (x - lam_e) is
    Re 1/(x - lam_e + i eta) (`delta_kernel`), the dynamic methods' kernel;
    eta = 0 is the unregularized form bit for bit (and, as before, without a
    guard of a zero denominator)."""
    out = np.zeros((len(b), len(b)))
    rows = np.flatnonzero(np.any(b != 0.0, axis=1))
    if len(rows) == 0:
        return out
    br = b[rows]
    x = w[rows, None] - lam[None, :]
    if eta == 0.0:
        at_t = (br / x) @ br.T                              # Delta_tu(w_t)
    else:
        at_t = (br * delta_kernel(x, eta)) @ br.T
    out[np.ix_(rows, rows)] = 0.5 * (at_t + at_t.T)
    return out


def static_mf_delta(coupling, numerics=None):
    """(D, c): the static form 'static_mf' of Delta, at the mean-field
    energies eps = coupling.eps_active (the diagonal of the bare Fock
    operator on the active block, the operator the levels come from);
    numerics: a `Numerics` (None: the defaults), whose
    downfolding.delta_regularization eta regularizes every denominator
    (`_static_block`):

        D_tu = 1/2 [Delta_tu(eps_t) + Delta_tu(eps_u)],
        Delta_tu(w) = sum_e b_te b_ue / (w - lam_e)      particle side
                    + sum_i b_ti b_ui / (w - lam_i)      hole side.

    D is added to h. c = -g tr(D_hole), the hole part alone, g the spin
    weight (2 for the one channel of a restricted reference), is added to
    the energy: the static hole operator sum D_h a_t a+_u is a constant
    minus a one-body term, and that one-body term has the sign of the
    particle one. c is the same for every state, so excitation energies do
    not see it and totals and barriers do. Without a hole side (canonical
    occupied orbitals, whose b_hole is zero, or no active occupied orbital)
    c = 0. A plain function: the warning of 'static_mf' (StaticDeltaWarning)
    is raised where the method is chosen."""
    eta = numerics_or_default(numerics).downfolding.delta_regularization
    eps = np.asarray(coupling.eps_active, dtype=float)
    particle = _static_block(np.asarray(coupling.b_particle, dtype=float),
                             np.asarray(coupling.lam_virtual, dtype=float),
                             eps, eta)
    hole = _static_block(np.asarray(coupling.b_hole, dtype=float),
                         np.asarray(coupling.lam_occupied, dtype=float), eps,
                         eta)
    c = -spin_weight((coupling,)) * float(np.trace(hole))
    return particle + hole, c


def state_averaged_delta(h1, eri, coupling, rdms, numerics, report=None):
    """(D, c): the static form 'static_sa' of Delta, D_SA, from a set of
    states of the static Hamiltonian (h1, eri chemist), which enter with
    equal weight. rdms: [(dm1, dm2), ...], one spin-summed pair per state
    (pyscf's convention, `removal_moment`); numerics: a `Numerics` (None:
    the defaults); its downfolding.delta_regularization eta regularizes
    every denominator below, 1 / (x - lam_e) -> Re 1/(x - lam_e + i eta)
    (`_static_block`), as the dynamic methods do, so that 'sa_remainder',
    which subtracts D_SA from Delta(E), sees the same kernel in both.

    Each side is built on its active orbitals (its own kind, or all of A
    with cross-kind rows, below) from a state-averaged occupation gamma and
    first moment M1:

    - particle side, the active virtual orbitals: gamma the averaged dm1,
      M1 the averaged `removal_moment`, b = b_particle, lam = lam_virtual;
    - hole side, the active occupied orbitals: gamma = g - dm1 averaged,
      the occupation of the holes (g the spin weight, `spin_weight`, 2 for
      the one channel of a restricted reference), M1 the averaged
      `attachment_moment`, b = b_hole, lam = lam_occupied.

    The eigenvectors V of gamma whose occupation n is not above
    numerics.downfolding.delta_occupation_floor are dropped: no state of
    the average removes an electron from them (particle side) or adds one
    to them (hole side), so they have no removal or attachment energy, and
    D is zero along them. In the kept directions V_r,
    Omega = n^-1/2 V_r^T M1 V_r n^-1/2 = U diag(w) U^T holds the
    state-averaged removal (attachment) energies w; in the orbitals V_r U,
    with b' = (V_r U)^T b,

        D'_kl = 1/2 [Delta'_kl(w_k) + Delta'_kl(w_l)],
        Delta'_kl(x) = sum_e b'_ke b'_le / (x - lam_e),

    and D = (V_r U) D' (V_r U)^T on that side's block. A side with a
    cross-kind row (the particle side's active occupied rows 'ao_ev', the
    hole side's active virtual rows 'i_av', spec 2026-12-07-fock-coupling)
    is built on all of A instead of its own orbitals: its occupied and its
    virtual part each diagonalized on their own (V_r U zero outside each
    part, w the removal or attachment energies of that kind), and D' over
    the kept orbitals of both, so that D has elements between the active
    occupied and virtual orbitals (the second-order mixing through the
    environment) and tends to the old D as the cross-kind rows vanish
    (diagonalized together, every row's energies would move with the
    smallest cross-kind row: on RHF those rows are the SCF residual); the
    two sides' blocks add. Without cross-kind rows
    each side keeps its own orbitals and D is zero between the active
    occupied and the active virtual ones. D is added to h, and c = -g
    tr(D_hole), the constant of the hole part (`static_mf_delta`; the hole
    operator's normal ordering holds on any rows), to the energy; c = 0
    without a hole side. A side whose coupling is zero (b_hole for canonical
    occupied orbitals with 'rotation', or no active orbital with a row)
    gives a zero block. No state at all is refused (ValueError).

    report: None, or a dict that is filled with the closeness of each side
    to an intruder state (a removal or attachment energy w_k on an
    environment level lam_e), report['particle'] and report['hole'] =
    {'min_distance': min |w_k - lam_e|, 'max_term': max b'_ke^2 /
    |w_k - lam_e|, and at that maximum 'w': w_k, 'lam': lam_e, 'b':
    |b'_ke|}, Ha, over the kept energies w_k of the side and the levels
    whose coupling |b'_ke| (b' = (V_r U)^T b, the removal orbitals above)
    exceeds DOWNFOLDING_DELTA_REPORT_COUPLING_FLOOR (1e-8); max_term is
    unregularized whatever eta is, the size of the danger (inf on a level).
    A side that couples nothing there (no coupling, no kept direction, or no
    |b'_ke| above the floor) is None. The return value does not depend on
    it."""
    if not rdms:
        raise ValueError('state_averaged_delta needs at least one state.')
    settings = numerics_or_default(numerics).downfolding
    floor = settings.delta_occupation_floor
    g = spin_weight((coupling,))
    n_act, n_occ = len(coupling.eps_active), coupling.n_act_occ
    every = np.arange(n_act)
    # each side on its own orbitals, widened to all of A when it has a
    # cross-kind row (particle: an active occupied row, 'ao_ev'; hole: an
    # active virtual one, 'i_av'), so that without them D is the old one
    particle = (every if np.any(np.asarray(coupling.b_particle)[:n_occ])
                else np.arange(n_occ, n_act))
    hole = (every if np.any(np.asarray(coupling.b_hole)[n_occ:])
            else np.arange(n_occ))
    sides = ((particle, coupling.b_particle, coupling.lam_virtual,
              lambda dm1, idx: np.asarray(dm1)[np.ix_(idx, idx)],
              removal_moment),
             (hole, coupling.b_hole, coupling.lam_occupied,
              lambda dm1, idx: (g * np.eye(len(idx))
                                - np.asarray(dm1)[np.ix_(idx, idx)]),
              attachment_moment))
    d = np.zeros((n_act, n_act))
    blocks = []
    for name, (idx, b, lam, occupation_of, moment) in zip(
            ('particle', 'hole'), sides):
        b = np.asarray(b, dtype=float)[idx]
        block, closest = np.zeros((len(idx), len(idx))), None
        if np.any(b):
            gamma = np.mean([occupation_of(dm1, idx) for dm1, _ in rdms],
                            axis=0)
            m1 = np.mean([moment(h1, eri, dm1, dm2)[np.ix_(idx, idx)]
                          for dm1, dm2 in rdms], axis=0)
            # the removal (attachment) orbitals and energies per kind: a
            # widened side diagonalizes its occupied and its virtual part
            # apart, so that each row is evaluated at the energies of its
            # own kind and D tends to the old one as the cross-kind rows
            # vanish (diagonalized together, the old rows' energies would
            # change by any cross-kind row, however small)
            groups = ([np.arange(n_occ), np.arange(n_occ, n_act)]
                      if len(idx) == n_act and 0 < n_occ < n_act
                      else [np.arange(len(idx))])
            block, closest = _averaged_block(
                gamma, m1, b, np.asarray(lam, dtype=float), floor,
                settings.delta_regularization, groups)
        if report is not None:
            report[name] = closest
        # the two sides overlap once widened: their blocks add
        d[np.ix_(idx, idx)] += block
        blocks.append(block)
    c = -g * float(np.trace(blocks[1]))
    return d, c


def _removal_orbitals(gamma, m1, floor):
    """(orbitals, w) of one group of a side of D_SA: the eigenvectors of
    gamma with occupation above `floor`, V_r, and Omega = n^-1/2 V_r^T M1
    V_r n^-1/2 = U diag(w) U^T; orbitals = V_r U. None without a kept
    direction."""
    occupation, v = np.linalg.eigh(0.5 * (gamma + gamma.T))
    kept = occupation > floor
    if not np.any(kept):
        return None
    v_r = v[:, kept]
    scale = 1.0 / np.sqrt(occupation[kept])
    omega = scale[:, None] * (v_r.T @ m1 @ v_r) * scale[None, :]
    w, u = np.linalg.eigh(0.5 * (omega + omega.T))
    return v_r @ u, w


def _averaged_block(gamma, m1, b, lam, floor, eta, groups=None):
    """(block, closest): the block of D_SA of one side
    (`state_averaged_delta`): gamma and m1
    the state-averaged occupation and first moment on that side's active
    orbitals, b (n, n_levels) its coupling on them, lam its levels; the
    directions of gamma with occupation at or below `floor` dropped.
    groups (index arrays into the side's orbitals, default all of them in
    one): each is diagonalized on its own (`_removal_orbitals`), its
    orbitals zero outside it, and D' = 1/2 [Delta'(w_k) + Delta'(w_l)] is
    taken over the kept orbitals of every group together, regularized by
    eta (`_static_block`). closest: the side's entry of the report
    (`_closest_level`), None without a kept direction."""
    n = len(b)
    parts = []
    for grp in ([np.arange(n)] if groups is None else groups):
        got = _removal_orbitals(gamma[np.ix_(grp, grp)], m1[np.ix_(grp, grp)],
                                floor)
        if got is None:
            continue
        o, w = got
        if len(grp) == n:
            parts.append((o, w))
        else:
            full = np.zeros((n, o.shape[1]))
            full[grp] = o
            parts.append((full, w))
    if not parts:
        return np.zeros((n, n)), None
    orbitals = (parts[0][0] if len(parts) == 1
                else np.hstack([o for o, _ in parts]))
    w = parts[0][1] if len(parts) == 1 else np.concatenate([w for _, w in parts])
    b_prime = orbitals.T @ b
    d_prime = _static_block(b_prime, lam, w, eta)
    return orbitals @ d_prime @ orbitals.T, _closest_level(w, lam, b_prime)


def _closest_level(w, lam, b_prime):
    """The report of one side of D_SA (`state_averaged_delta`):
    {'min_distance', 'max_term', 'w', 'lam', 'b'} over the pairs (k, e)
    with |b'_ke| above DOWNFOLDING_DELTA_REPORT_COUPLING_FLOOR, the term
    b'_ke^2 / |w_k - lam_e| unregularized; None without such a pair."""
    size = np.abs(b_prime)
    seen = size > DOWNFOLDING_DELTA_REPORT_COUPLING_FLOOR
    if not np.any(seen):
        return None
    distance = np.abs(w[:, None] - lam[None, :])
    with np.errstate(divide='ignore', invalid='ignore'):
        term = np.where(seen, size ** 2 / distance, 0.0)
    k, e = np.unravel_index(np.argmax(term), term.shape)
    return {'min_distance': float(distance[seen].min()),
            'max_term': float(term[k, e]), 'w': float(w[k]),
            'lam': float(lam[e]), 'b': float(size[k, e])}
