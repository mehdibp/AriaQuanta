import numpy as np
import pytest

from AriaQuanta.aqc.circuit import Circuit
from AriaQuanta.aqc.measure import MeasureQubit
from AriaQuanta.qml.encoding import angle_encoding, amplitude_encoding
from AriaQuanta.qml.feature_map import zz_feature_map
from AriaQuanta.qml.kernels import QuantumKernel, FidelityQuantumKernel, make_psd

N = 3


def final_state(circuit):
    return np.asarray(circuit.run(), dtype=complex).reshape(-1)

@pytest.fixture
def X():
    return np.random.default_rng(0).uniform(0, np.pi, (6, N))

@pytest.fixture
def Y():
    return np.random.default_rng(1).uniform(0, np.pi, (4, N))

@pytest.fixture
def zz_kernel():
    return FidelityQuantumKernel(lambda x: zz_feature_map(x, reps=2))


# values against direct constructions -------------------------------------------------------------------
def test_angle_encoding_kernel_is_a_product_of_cosines(X, Y):
    # RY(x)|0> per qubit  ->  |<phi(x)|phi(y)>|^2 = prod_i cos^2((x_i - y_i) / 2)
    K = FidelityQuantumKernel(lambda x: angle_encoding(x)).evaluate(X, Y)
    expected = np.prod(np.cos((X[:, None, :] - Y[None, :, :]) / 2) ** 2, axis=2)
    np.testing.assert_allclose(K, expected, atol=1e-12)

def test_zz_kernel_matches_the_overlap_of_the_feature_map_states(zz_kernel, X, Y):
    states_x = np.array([final_state(zz_feature_map(x, reps=2)) for x in X])
    states_y = np.array([final_state(zz_feature_map(y, reps=2)) for y in Y])
    np.testing.assert_allclose(zz_kernel.evaluate(X, Y), np.abs(states_x.conj() @ states_y.T) ** 2, atol=1e-12)

def test_amplitude_encoding_initial_state_is_honoured():
    a, b = np.array([[3.0, 4.0, 0.0, 0.0]]), np.array([[1.0, 1.0, 1.0, 1.0]])
    K = FidelityQuantumKernel(lambda x: amplitude_encoding(x)).evaluate(a, b)
    assert K[0, 0] == pytest.approx((0.6 * 0.5 + 0.8 * 0.5) ** 2)

@pytest.mark.qiskit
def test_zz_kernel_matches_qiskit(zz_kernel, X, Y):
    pytest.importorskip('qiskit')
    from qiskit.quantum_info import Statevector
    try:
        from qiskit.circuit.library import zz_feature_map as qiskit_zz
    except ImportError:
        from qiskit.circuit.library import ZZFeatureMap as qiskit_zz
    template = qiskit_zz(N, reps=2, entanglement='full')
    state = lambda x: Statevector(template.assign_parameters(x)).data       # qubit order is irrelevant for an overlap
    expected = np.abs(np.array([state(x) for x in X]).conj() @ np.array([state(y) for y in Y]).T) ** 2
    np.testing.assert_allclose(zz_kernel.evaluate(X, Y), expected, atol=1e-10)


# Gram-matrix structure ---------------------------------------------------------------------------------------
def test_symmetric_gram_matrix_properties(zz_kernel, X):
    K = zz_kernel.evaluate(X)
    assert K.shape == (6, 6)
    np.testing.assert_allclose(K, K.T, atol=1e-14)
    np.testing.assert_allclose(np.diag(K), 1.0)
    assert np.all(K >= 0) and np.all(K <= 1 + 1e-12)
    assert np.linalg.eigvalsh(K).min() > -1e-10

def test_symmetric_and_explicit_forms_agree(zz_kernel, X):
    np.testing.assert_allclose(zz_kernel.evaluate(X), zz_kernel.evaluate(X, X), atol=1e-12)

def test_kernel_is_callable_like_a_sklearn_kernel(zz_kernel, X, Y):
    np.testing.assert_allclose(zz_kernel(X, Y), zz_kernel.evaluate(X, Y))
    assert zz_kernel(X, Y).shape == (6, 4)

def test_kernel_depends_on_the_data(zz_kernel, X):
    assert not np.allclose(zz_kernel.evaluate(X[:2]), np.ones((2, 2)))


# shot noise ----------------------------------------------------------------------------------------------------
def test_shot_kernel_is_reproducible_and_unbiased(X, Y):
    feature_map = lambda x: zz_feature_map(x, reps=2)
    exact = FidelityQuantumKernel(feature_map).evaluate(X, Y)
    first = FidelityQuantumKernel(feature_map, shots=100, random_state=3).evaluate(X, Y)
    np.testing.assert_array_equal(first, FidelityQuantumKernel(feature_map, shots=100, random_state=3).evaluate(X, Y))
    assert np.allclose(first * 100, np.round(first * 100))                   # frequencies of 100 shots
    noisy = FidelityQuantumKernel(feature_map, shots=200, random_state=4)
    mean = np.mean([noisy.evaluate(X, Y) for _ in range(300)], axis=0)
    np.testing.assert_allclose(mean, exact, atol=0.02)

def test_shot_gram_matrix_stays_symmetric_and_psd(X):
    K = FidelityQuantumKernel(lambda x: zz_feature_map(x, reps=2), shots=20, random_state=0).evaluate(X)
    np.testing.assert_allclose(K, K.T, atol=1e-12)
    assert np.linalg.eigvalsh(K).min() > -1e-10

def test_make_psd_clips_negative_eigenvalues_and_leaves_psd_matrices_alone():
    bad = np.array([[1.0, 0.9, 0.0], [0.9, 1.0, 0.9], [0.0, 0.9, 1.0]])      # eigenvalues 1 - 0.9*sqrt(2) < 0
    fixed = make_psd(bad)
    assert np.linalg.eigvalsh(fixed).min() > -1e-12
    good = np.array([[1.0, 0.3], [0.3, 1.0]])
    np.testing.assert_array_equal(make_psd(good), good)


# validation ----------------------------------------------------------------------------------------------------
def test_base_class_is_abstract():
    with pytest.raises(TypeError):
        QuantumKernel(lambda x: Circuit(1))

def test_feature_map_must_be_callable():
    with pytest.raises(TypeError):
        FidelityQuantumKernel('zz')

def test_feature_map_must_return_a_circuit(X):
    with pytest.raises(TypeError):
        FidelityQuantumKernel(lambda x: np.zeros(8)).evaluate(X)

def test_measurement_in_the_feature_map_is_rejected(X):
    def measured(x):
        circuit = angle_encoding(x)
        circuit | MeasureQubit([0])
        return circuit
    with pytest.raises(ValueError):
        FidelityQuantumKernel(measured).evaluate(X)

@pytest.mark.parametrize('shots, error', [(0, ValueError), (2.5, TypeError), (True, TypeError)])
def test_shots_validation(shots, error):
    with pytest.raises(error):
        FidelityQuantumKernel(lambda x: angle_encoding(x), shots=shots)

def test_input_shapes_are_validated(zz_kernel, X):
    with pytest.raises(ValueError):
        zz_kernel.evaluate(X[0])                                              # must be 2-D
    with pytest.raises(ValueError):
        zz_kernel.evaluate(X, X[:, :2])                                       # different number of features
