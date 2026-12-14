import numpy as np
import pytest

from AriaQuanta.aqc.measure import MeasureQubit
from AriaQuanta.qml.encoding import angle_encoding, amplitude_encoding
from AriaQuanta.qml.feature_map import zz_feature_map
from AriaQuanta.qml.kernels import ComputeUncomputeKernel, FidelityQuantumKernel

N = 3


@pytest.fixture
def X():
    return np.random.default_rng(0).uniform(0, np.pi, (5, N))

@pytest.fixture
def Y():
    return np.random.default_rng(1).uniform(0, np.pi, (3, N))

@pytest.fixture
def zz():
    return lambda x: zz_feature_map(x, reps=2)


# same numbers as the statevector shortcut (this is the check of Circuit.inverse) ----------------------------
def test_exact_kernel_equals_the_statevector_fidelity_kernel(zz, X, Y):
    np.testing.assert_allclose(ComputeUncomputeKernel(zz).evaluate(X, Y), FidelityQuantumKernel(zz).evaluate(X, Y), atol=1e-10)

def test_symmetric_gram_matrix_equals_the_statevector_one(zz, X):
    K = ComputeUncomputeKernel(zz).evaluate(X)
    np.testing.assert_allclose(K, FidelityQuantumKernel(zz).evaluate(X), atol=1e-10)
    np.testing.assert_allclose(K, K.T, atol=1e-14)
    np.testing.assert_allclose(np.diag(K), 1.0)

def test_angle_encoding_kernel_is_a_product_of_cosines(X, Y):
    K = ComputeUncomputeKernel(lambda x: angle_encoding(x)).evaluate(X, Y)
    np.testing.assert_allclose(K, np.prod(np.cos((X[:, None, :] - Y[None, :, :]) / 2) ** 2, axis=2), atol=1e-12)

def test_it_is_a_fidelity_kernel_and_callable(zz, X, Y):
    kernel = ComputeUncomputeKernel(zz)
    assert isinstance(kernel, FidelityQuantumKernel)
    np.testing.assert_allclose(kernel(X, Y), kernel.evaluate(X, Y))


# the circuit itself ----------------------------------------------------------------------------------------------------
def test_kernel_circuit_is_the_feature_map_followed_by_the_inverse_of_the_other(zz, X):
    kernel = ComputeUncomputeKernel(zz)
    x, y = X[0], X[1]
    circuit = kernel.kernel_circuit(x, y)
    assert circuit.num_of_qubits == N
    assert len(circuit.gates) == len(zz(x).gates) + len(zz(y).gates)
    state = np.asarray(circuit.run(), dtype=complex).reshape(-1)
    assert abs(state[0]) ** 2 == pytest.approx(kernel.evaluate(X[:2])[0, 1], abs=1e-10)

def test_kernel_circuit_of_a_sample_with_itself_returns_to_zero(zz, X):
    state = np.asarray(ComputeUncomputeKernel(zz).kernel_circuit(X[0], X[0]).run(), dtype=complex).reshape(-1)
    assert abs(state[0]) == pytest.approx(1.0)

def test_building_the_circuit_does_not_modify_the_feature_map_circuits():
    circuits = {}
    def feature_map(x):
        circuits.setdefault(tuple(x), zz_feature_map(x, reps=1))
        return circuits[tuple(x)]                                  # a cached, shared circuit
    kernel = ComputeUncomputeKernel(feature_map)
    sizes = [len(kernel.kernel_circuit(np.array([0.1, 0.2]), np.array([0.3, 0.4])).gates) for _ in range(2)]
    assert sizes[0] == sizes[1]
    assert all(len(c.gates) == sizes[0] // 2 for c in circuits.values())


# shot noise -----------------------------------------------------------------------------------------------------------------
def test_shot_kernel_is_reproducible_unbiased_and_psd(zz, X):
    exact = ComputeUncomputeKernel(zz).evaluate(X[:3])
    shots = lambda seed: ComputeUncomputeKernel(zz, shots=100, random_state=seed).evaluate(X[:3])
    np.testing.assert_array_equal(shots(3), shots(3))
    noisy = ComputeUncomputeKernel(zz, shots=200, random_state=4)
    np.testing.assert_allclose(np.mean([noisy.evaluate(X[:3]) for _ in range(150)], axis=0), exact, atol=0.03)
    assert np.linalg.eigvalsh(shots(3)).min() > -1e-10


# what cannot be uncomputed -------------------------------------------------------------------------------------------
def test_amplitude_encoding_is_rejected():
    kernel = ComputeUncomputeKernel(lambda x: amplitude_encoding(x))
    with pytest.raises(ValueError):
        kernel.evaluate(np.array([[1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0]]))

def test_measurement_in_the_feature_map_is_rejected(X):
    def measured(x):
        circuit = angle_encoding(x)
        circuit | MeasureQubit([0])
        return circuit
    with pytest.raises(ValueError):
        ComputeUncomputeKernel(measured).evaluate(X[:2])

def test_feature_map_must_return_a_circuit(X):
    with pytest.raises(TypeError):
        ComputeUncomputeKernel(lambda x: np.zeros(8)).evaluate(X[:2])
