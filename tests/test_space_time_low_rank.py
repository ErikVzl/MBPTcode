"""remove_low_rank_polarization: [W^-1 + L S L^T]^-1 from W by the
push-through form, the residual screening W^R = [W^-1 + P^A]^-1 of
coh='dynamic' with the active bubble P^A = L S L^T of low rank."""
import numpy as np

from src.SingleReference.LinearResponse.space_time import \
    remove_low_rank_polarization


def test_remove_low_rank_polarization_matches_the_direct_inverse():
    """Against the direct inverse, for a negative S (a canonical bubble)
    and an indefinite one (the real form of a rotated bubble at i w); no
    column leaves W as it is."""
    rng = np.random.default_rng(7)
    q, _ = np.linalg.qr(rng.normal(size=(30, 30)))
    w = q @ np.diag(rng.uniform(0.2, 1.0, 30)) @ q.T
    l = rng.normal(size=(30, 6))
    for s in (-np.diag(rng.uniform(0.1, 1.0, 6)),
              np.block([[-np.eye(3), 0.3 * np.eye(3)],
                        [0.3 * np.eye(3), np.eye(3)]])):
        want = np.linalg.inv(np.linalg.inv(w) + l @ s @ l.T)
        got = remove_low_rank_polarization(w, l, s)
        assert np.abs(got - want).max() < 1e-10
        assert np.array_equal(got, got.T)
    assert np.array_equal(remove_low_rank_polarization(w, l[:, :0], s[:0, :0]),
                          w)


def test_a_singular_s_needs_no_inverse_of_s():
    """S of rank below k (a rotated bubble at w = 0 has a zero imaginary
    half): the form never inverts S."""
    rng = np.random.default_rng(11)
    q, _ = np.linalg.qr(rng.normal(size=(20, 20)))
    w = q @ np.diag(rng.uniform(0.3, 1.0, 20)) @ q.T
    l = rng.normal(size=(20, 4))
    s = np.zeros((4, 4))
    s[:2, :2] = -np.eye(2)
    want = np.linalg.inv(np.linalg.inv(w) + l @ s @ l.T)
    assert np.abs(remove_low_rank_polarization(w, l, s) - want).max() < 1e-10
