"""The two-body term of the downfolded Hamiltonian, per spin channel.

v_eff = v + vtilde: the bare interaction on the active orbitals
(`active_eri`), from the mean field's density fit or from the exact
4-centre integrals (numerics.downfolding.bare_integrals, chosen by the
driver), plus the correction the low-level method hands back
(`effective_interaction`). All the physics of the screening is the method's;
what is general is only the bare v and the sum. Spin blocks as in spin.py:
(v,) or (aa, ab, bb).
"""
import numpy as np
from pyscf import ao2mo


def active_eri(mol, mo_act, with_df=None):
    """The chemist integrals (tu|vw) of the active orbitals, each block
    (n_act,)*4: (v,) for the one channel of a restricted reference, from one
    integral transformation, or (aa, ab, bb) for two channels (spin.py).

    mo_act = (C_A,) or (C_Aa, C_Ab) are the active orbital coefficients of the
    spin channels. with_df: None, the exact 4-centre integrals of `mol`
    (`ao2mo.general`); or a pyscf density-fitting object, the mean field's
    own `mf.with_df`, whose `ao2mo` gives the fitted ones,
    (tu|vw) = sum_P B_P,tu B_P,vw. The driver hands the fit in under
    numerics.downfolding.bare_integrals='df' (the default) when the mean
    field has one, and None under 'exact' or without a fit
    (`build_effective_hamiltonian`). An empty active space gives zero-size
    blocks without a transformation.
    """
    if len(mo_act) == 1:
        return (_block(mol, mo_act[0], mo_act[0], with_df),)
    ca, cb = mo_act
    return (_block(mol, ca, ca, with_df), _block(mol, ca, cb, with_df),
            _block(mol, cb, cb, with_df))


def _block(mol, c1, c2, with_df=None):
    """(c1 c1|c2 c2), (n1, n1, n2, n2): exact (`ao2mo.general`) for
    with_df None, else the fit's `ao2mo`."""
    n1, n2 = c1.shape[1], c2.shape[1]
    if n1 == 0 or n2 == 0:
        return np.zeros((n1, n1, n2, n2))
    if with_df is None:
        eri = ao2mo.general(mol, (c1, c1, c2, c2), compact=False)
    else:
        eri = with_df.ao2mo((c1, c1, c2, c2), compact=False)
    return eri.reshape(n1, n1, n2, n2)


def effective_interaction(mol, mo_act, vtilde, with_df=None):
    """v_eff = v + vtilde, one array per spin block: the two-body part of
    H_eff in chemist order (tu|vw) on the active orbitals.

    v is the bare interaction of `active_eri` on mo_act = (C_A,) or
    (C_Aa, C_Ab), exact for with_df None, else from the density fit
    `with_df`; vtilde is the method's correction on the same spin blocks,
    (v,) or (aa, ab, bb). A vtilde with another number of blocks, or of
    another shape, is refused.
    """
    bare = active_eri(mol, mo_act, with_df=with_df)
    if len(vtilde) != len(bare) or any(np.shape(vt) != v.shape
                                       for v, vt in zip(bare, vtilde)):
        raise ValueError(
            f'vtilde has blocks of shape {[np.shape(vt) for vt in vtilde]}; '
            f'the active interaction of {len(mo_act)} spin channel(s) has '
            f'{[v.shape for v in bare]}.')
    return tuple(v + vt for v, vt in zip(bare, vtilde))
