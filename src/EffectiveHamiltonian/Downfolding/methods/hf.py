"""HF as the low-level method: no screening and no correlation, so the
downfolded Hamiltonian is the CASCI Hamiltonian of the reference orbitals
(of the UHF/UKS determinant in its own alpha and beta orbitals for an
unrestricted reference, pyscf's UCASCI).

The bare v is the whole interaction (vtilde = 0), the double counting is the
full one of a zero vtilde (so nothing), and both correlation energies are
zero, which leaves E_0 = E_nuc + E_HF,core + E_HF,ee: the CASCI core energy.
With a KS reference this is still the HF expression on the KS orbitals, as in
pyscf's CASCI.
"""
from dataclasses import dataclass, field

import numpy as np

from src.Base.numerics.numerics import NumericsMismatch, numerics_or_default

from ..hybridization import DRESSED
from ..spin import channels_of
from ..low_level import DownfoldingTerms

METHOD = 'hf'


@dataclass
class HFLowLevel:
    """The HF low-level result: the mean field and nothing else.
    numerical_flags is filled by `run_low_level`."""
    mf: object
    method: str = METHOD
    numerical_flags: list = field(default_factory=list)

    def settings(self, numerics):
        """The Numerics a build on this result uses: the defaults when
        `numerics` is None, else `numerics` itself, which may differ from
        the defaults in its downfolding section (what the general layer and
        the Delta solvers read: the cut check, bare_integrals, the settings
        of Delta; the Sigma^E ones are read by nothing here) and in its
        layout (the memory limit of the dense Delta methods among them).
        HF keeps no numerics of its own, so any other difference from the
        defaults is refused (NumericsMismatch, a ValueError, naming the
        fields): nothing of HF would read it."""
        if numerics is None:
            return numerics_or_default(None)
        held = numerics_or_default(None).values()
        asked = numerics.values()
        differ = [f'{section}.{name}' for section in held
                  if section not in ('downfolding', 'layout')
                  for name in held[section]
                  if held[section][name] != asked[section][name]]
        if differ:
            raise NumericsMismatch(
                f"method={METHOD!r}: the numerics of a build can differ from "
                f"the defaults in numerics.downfolding (the settings of the "
                f"general layer and of Delta) and numerics.layout (memory "
                f"and tiling) alone; these differ in {', '.join(differ)}, "
                f"which HF does not read.")
        return numerics


def _no_options(opts):
    if opts:
        raise TypeError(f"method={METHOD!r} takes no options; got "
                        + ', '.join(sorted(opts)))


def run(mf, **opts):
    """The HFLowLevel of `mf`; there is nothing to compute before the
    active space is known. HF takes no options."""
    _no_options(opts)
    return HFLowLevel(mf=mf)


def downfold(low, active_space, hybridization=False, numerics=None, **opts):
    """The DownfoldingTerms of HF: vtilde = 0 on the n_act active orbitals of
    `active_space`, one block for the ActiveSpace of a restricted reference and
    the three (aa, ab, bb) for the pair of an unrestricted one; no static
    self-energy, every correlation energy zero, and the full double counting
    (of a zero vtilde). HF takes no options but the build's numerics. An
    active space with an orbital basis is taken like any other: the terms
    are zeros, and the general layer rotates the orbitals.

    hybridization: what the general layer passes, True when it built the
        coupling of a rotated basis (Delta on). HF has no correlation
        energy, of the decoupled active space or of the hybridized one, so
        e_c_hybridization is 0.0 either way.
    numerics: what the general layer passes when the build was given a
        Numerics (`HFLowLevel.settings` resolved it); HF reads nothing of
        it, the general layer reads its downfolding section."""
    _no_options(opts)
    parts = channels_of(active_space)
    n_act = parts[0].n_act
    blocks = 1 if len(parts) == 1 else 3
    return DownfoldingTerms(
        vtilde=tuple(np.zeros((n_act,) * 4) for _ in range(blocks)),
        sigma_bar=None, e_c_full=0.0, e_c_active=0.0, dc='full',
        e_c_hybridization=0.0)


def coupling_self_energy(low, active_space):
    """The self-energy of the dressed coupling (delta_coupling=DRESSED,
    `CouplingSelfEnergy`): HF has no W and no correlation self-energy, so it
    is refused (NotImplementedError, naming the method and route that have
    one)."""
    raise NotImplementedError(
        f"method={METHOD!r} has no correlation self-energy for the dressed "
        f"coupling (delta_coupling={DRESSED!r}): use method='rpa' with "
        f"mode='imagfrequency' (or 'space-time').")
