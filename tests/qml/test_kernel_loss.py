import numpy as np
import pytest

from AriaQuanta.qml.training.kernel_loss import (
    KernelLoss, KernelTargetAlignment, kernel_target_alignment, target_kernel,
    KERNEL_LOSS_REGISTRY, register_kernel_loss, get_kernel_loss,
)


def random_gram(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    k = a @ a.T
    d = np.sqrt(np.diag(k))
    return k / d[:, None] / d[None, :]                   # symmetric PSD with unit diagonal, like a fidelity Gram matrix

Y = np.array([0, 0, 1, 1, 1, 0])


def finite_difference(loss, K, y, h=1e-6):
    grad = np.zeros_like(K)
    for idx in np.ndindex(*K.shape):
        plus, minus = K.copy(), K.copy()
        plus[idx] += h
        minus[idx] -= h
        grad[idx] = (loss(plus, y) - loss(minus, y)) / (2 * h)
    return grad


# the ideal kernel ----------------------------------------------------------------------------------------------
def test_target_kernel_is_plus_minus_one_by_label_agreement():
    np.testing.assert_array_equal(target_kernel([0, 1, 0]), [[1, -1, 1], [-1, 1, -1], [1, -1, 1]])

def test_for_two_classes_the_target_is_the_outer_product_of_plus_minus_one_labels():
    signs = np.where(Y == 1, 1.0, -1.0)
    np.testing.assert_array_equal(target_kernel(Y), np.outer(signs, signs))

def test_string_and_multiclass_labels():
    target = target_kernel(np.array(['a', 'b', 'c', 'a']))
    assert target[0, 3] == 1 and target[0, 1] == -1 and target[1, 2] == -1


# values ---------------------------------------------------------------------------------------------------------------------
def test_alignment_of_the_ideal_kernel_is_one_and_of_its_negative_minus_one():
    ideal = target_kernel(Y)
    assert kernel_target_alignment(ideal, Y) == pytest.approx(1.0)
    assert kernel_target_alignment(-ideal, Y) == pytest.approx(-1.0)
    assert kernel_target_alignment(3.7 * ideal, Y) == pytest.approx(1.0)                  # scale invariant

def test_alignment_matches_its_definition():
    K = random_gram(6, 0)
    T = target_kernel(Y)
    expected = np.sum(K * T) / (np.linalg.norm(K) * np.linalg.norm(T))
    assert kernel_target_alignment(K, Y) == pytest.approx(expected)
    assert -1.0 <= kernel_target_alignment(K, Y) <= 1.0

def test_centered_alignment_matches_its_definition():
    K = random_gram(6, 1)
    H = np.eye(6) - 1.0 / 6
    Kc, Tc = H @ K @ H, H @ target_kernel(Y) @ H
    expected = np.sum(Kc * Tc) / (np.linalg.norm(Kc) * np.linalg.norm(Tc))
    assert kernel_target_alignment(K, Y, centered=True) == pytest.approx(expected)

def test_centering_removes_a_constant_offset():
    K = random_gram(6, 2)
    assert kernel_target_alignment(K + 5.0, Y, centered=True) == pytest.approx(kernel_target_alignment(K, Y, centered=True))
    assert kernel_target_alignment(K + 5.0, Y) != pytest.approx(kernel_target_alignment(K, Y))

def test_the_loss_is_the_negative_alignment():
    K = random_gram(6, 3)
    assert KernelTargetAlignment()(K, Y) == pytest.approx(-kernel_target_alignment(K, Y))
    assert KernelTargetAlignment(centered=True)(K, Y) == pytest.approx(-kernel_target_alignment(K, Y, centered=True))


# gradients ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('centered', [False, True])
@pytest.mark.parametrize('seed', [0, 1])
def test_gradient_matches_finite_differences(centered, seed):
    loss = KernelTargetAlignment(centered=centered)
    K = random_gram(6, seed)
    np.testing.assert_allclose(loss.gradient_of(K, Y), finite_difference(loss, K, Y), atol=1e-7)

def test_gradient_is_orthogonal_to_the_kernel_itself_because_alignment_is_scale_invariant():
    K = random_gram(6, 4)
    for centered in (False, True):
        assert np.sum(KernelTargetAlignment(centered=centered).gradient_of(K, Y) * K) == pytest.approx(0.0, abs=1e-12)


# validation -------------------------------------------------------------------------------------------------------------------
def test_needs_two_classes_and_a_non_constant_kernel():
    with pytest.raises(ValueError):
        KernelTargetAlignment()(random_gram(4, 0), np.zeros(4))
    with pytest.raises(ValueError):
        KernelTargetAlignment(centered=True)(np.ones((4, 4)), [0, 0, 1, 1])             # centered constant kernel: undefined

@pytest.mark.parametrize('K, y', [(np.zeros((3, 4)), [0, 1, 0]), (np.eye(3), [0, 1]), (np.array([[1.0, np.nan], [np.nan, 1.0]]), [0, 1]),
                                  (np.eye(2), np.zeros((2, 2))), (np.eye(2), [])])
def test_input_validation(K, y):
    with pytest.raises(ValueError):
        KernelTargetAlignment()(K, y)


# registry -------------------------------------------------------------------------------------------------------------------------
def test_get_kernel_loss_by_name_passes_keyword_arguments():
    loss = get_kernel_loss('target_alignment', centered=True)
    assert isinstance(loss, KernelTargetAlignment) and loss.centered

def test_get_kernel_loss_unknown_name_raises():
    with pytest.raises(ValueError):
        get_kernel_loss('nope')

def test_register_kernel_loss_rejects_duplicate_names():
    with pytest.raises(ValueError):
        @register_kernel_loss('target_alignment')
        class Another(KernelLoss):
            def forward(self, kernel_matrix, y): return 0.0
            def gradient(self, kernel_matrix, y): return kernel_matrix

def test_all_shipped_kernel_losses_are_registered():
    assert {'target_alignment'} <= set(KERNEL_LOSS_REGISTRY)
    assert all(issubclass(cls, KernelLoss) for cls in KERNEL_LOSS_REGISTRY.values())
