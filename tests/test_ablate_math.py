import numpy as np
import pytest

from kryptos import ablate_math as M


def _setup(seed=0):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(16, 24))
    r = rng.normal(size=16)
    r /= np.linalg.norm(r)
    return W, r


def test_full_ablation_removes_direction_and_preserves_norm():
    W, r = _setup()
    W2 = M.ablate_weight(W, r, strength=1.0, norm_preserving=True)
    assert M.direction_component(W2, r) < 1e-9
    np.testing.assert_allclose(np.linalg.norm(W2), np.linalg.norm(W), rtol=1e-9)


def test_without_norm_preserving_norm_shrinks():
    W, r = _setup(1)
    W2 = M.ablate_weight(W, r, strength=1.0, norm_preserving=False)
    assert M.direction_component(W2, r) < 1e-9
    assert np.linalg.norm(W2) < np.linalg.norm(W)


def test_partial_strength_reduces_component_proportionally():
    W, r = _setup(2)
    before = M.direction_component(W, r)
    W2 = M.ablate_weight(W, r, strength=0.85, norm_preserving=False)
    assert M.direction_component(W2, r) == pytest.approx(0.15 * before, rel=1e-9)


def test_strength_zero_is_identity():
    W, r = _setup(3)
    np.testing.assert_allclose(M.ablate_weight(W, r, 0.0, True), W)


def test_orthogonal_components_unchanged_without_rescale():
    W, r = _setup(4)
    W2 = M.ablate_weight(W, r, 1.0, norm_preserving=False)
    P = np.eye(16) - np.outer(r, r)
    np.testing.assert_allclose(P @ W2, P @ W, atol=1e-10)


def test_input_space_mode():
    rng = np.random.default_rng(5)
    E = rng.normal(size=(50, 16))  # embedding [vocab, hidden]
    r = rng.normal(size=16)
    E2 = M.ablate_weight(E, r, 1.0, True, row_space=False)
    assert M.direction_component(E2, r, row_space=False) < 1e-9
    np.testing.assert_allclose(np.linalg.norm(E2), np.linalg.norm(E))


def test_projected_direction_is_orthogonal_to_basis():
    rng = np.random.default_rng(6)
    d = rng.normal(size=16)
    h = rng.normal(size=16)
    p = M.project_out(d, h)
    assert abs(float(p @ (h / np.linalg.norm(h)))) < 1e-10
    assert np.linalg.norm(p) == pytest.approx(1.0)


def test_refusal_direction_mean_difference():
    harmless = np.stack([np.array([1.0, 0.0, 0.0])] * 4)
    harmful = np.stack([np.array([1.0, 2.0, 0.0])] * 4)
    r = M.refusal_direction(harmful.mean(0), harmless.mean(0))
    np.testing.assert_allclose(r, [0, 1, 0])


def test_dim_mismatch_raises():
    W, _ = _setup()
    with pytest.raises(ValueError):
        M.ablate_weight(W, np.ones(3))


def test_torch_matches_numpy():
    torch = pytest.importorskip("torch")
    W, r = _setup(7)
    a = M.ablate_weight(W, r, 0.85, True)
    b = M.ablate_weight(torch.tensor(W, dtype=torch.float32), torch.tensor(r, dtype=torch.float32), 0.85, True)
    np.testing.assert_allclose(a, b.numpy(), atol=1e-5)
