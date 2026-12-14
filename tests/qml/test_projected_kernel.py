import numpy as np
import pytest

from AriaQuanta.aqc.circuit import Circuit
from AriaQuanta.aqc.hamiltonian import Hamiltonian
from AriaQuanta.aqc.measure import MeasureQubit
from AriaQuanta.aqc.gatelibrary import H, S, X, CX
from AriaQuanta.qml.encoding import angle_encoding
from AriaQuanta.qml.feature_map import zz_feature_map
from AriaQuanta.qml.kernels import ProjectedQuantumKernel, FidelityQuantumKernel, bloch_vectors

N = 3


def final_state(circuit):
    return np.asarray(circuit.run(), dtype=complex).reshape(-1)

def reduced_density_matrices(state, n):
    # independent partial trace: contract every axis except qubit k's
    tensor = state.reshape([2] * n)
    return [np.tensordot(tensor, tensor.conj(), axes=([a for a in range(n) if a != k],) * 2) for k in range(n)]

@pytest.fixture
def X_data():
    return np.random.default_rng(0).uniform(0, np.pi, (5, N))

@pytest.fixture
def Y_data():
    return np.random.default_rng(1).uniform(0, np.pi, (3, N))

@pytest.fixture
def zz():
    return lambda x: zz_feature_map(x, reps=2)


# Bloch vectors ----------------------------------------------------------------------------------------------
def test_bloch_vectors_of_known_states():
    qc = Circuit(2)
    qc | H(0) | S(0) | X(1)                                  # qubit 0: |+i>, qubit 1: |1>
    vectors = bloch_vectors(final_state(qc).reshape(1, -1))
    np.testing.assert_allclose(vectors[0], [[0, 1, 0], [0, 0, -1]], atol=1e-12)

def test_an_entangled_qubit_has_a_zero_bloch_vector():
    qc = Circuit(2)
    qc | H(0) | CX(0, 1)                                     # Bell pair: each qubit alone is maximally mixed
    np.testing.assert_allclose(bloch_vectors(final_state(qc).reshape(1, -1)), 0.0, atol=1e-12)

def test_bloch_vectors_match_pauli_expectation_values():
    rng = np.random.default_rng(2)
    states = rng.normal(size=(4, 2 ** N)) + 1j * rng.normal(size=(4, 2 ** N))
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    vectors = bloch_vectors(states)
    assert vectors.shape == (4, N, 3)
    for s in range(4):
        for k in range(N):
            for j, letter in enumerate('XYZ'):
                matrix = Hamiltonian([('{}{}'.format(letter, k), 1.0)]).matrix(N)
                assert vectors[s, k, j] == pytest.approx(np.real(np.vdot(states[s], matrix @ states[s])), abs=1e-12)

def test_bloch_vectors_validation():
    with pytest.raises(ValueError):
        bloch_vectors(np.ones(4))                            # must be 2-D
    with pytest.raises(ValueError):
        bloch_vectors(np.ones((2, 3)))                       # length not a power of two


# kernel values against the definition ----------------------------------------------------------------------------------
@pytest.mark.parametrize('gamma', [0.3, 1.0, 2.5])
def test_kernel_matches_the_definition_with_frobenius_norms(zz, X_data, Y_data, gamma):
    def reference(x, y):
        rho_x = reduced_density_matrices(final_state(zz(x)), N)
        rho_y = reduced_density_matrices(final_state(zz(y)), N)
        return np.exp(-gamma * sum(np.linalg.norm(a - b) ** 2 for a, b in zip(rho_x, rho_y)))
    K = ProjectedQuantumKernel(zz, gamma=gamma).evaluate(X_data, Y_data)
    expected = np.array([[reference(x, y) for y in Y_data] for x in X_data])
    np.testing.assert_allclose(K, expected, atol=1e-10)

def test_product_state_kernel_is_analytic(X_data, Y_data):
    # RY(x)|0> has Bloch vector (sin x, 0, cos x), so |dr|^2 = 4 sin^2((x - y) / 2)  ->  k = exp(-2 gamma sum_k sin^2((x_k - y_k) / 2))
    gamma = 0.8
    K = ProjectedQuantumKernel(lambda x: angle_encoding(x), gamma=gamma).evaluate(X_data, Y_data)
    expected = np.exp(-2 * gamma * np.sum(np.sin((X_data[:, None, :] - Y_data[None, :, :]) / 2) ** 2, axis=2))
    np.testing.assert_allclose(K, expected, atol=1e-12)

@pytest.mark.qiskit
def test_kernel_matches_qiskit_partial_traces(zz, X_data, Y_data):
    pytest.importorskip('qiskit')
    from qiskit.quantum_info import Statevector, partial_trace
    try:
        from qiskit.circuit.library import zz_feature_map as qiskit_zz
    except ImportError:
        from qiskit.circuit.library import ZZFeatureMap as qiskit_zz
    template = qiskit_zz(N, reps=2, entanglement='full')
    def marginals(x):
        state = Statevector(template.assign_parameters(x))
        return [partial_trace(state, [q for q in range(N) if q != k]).data for k in range(N)]
    gamma = 1.3
    expected = np.array([[np.exp(-gamma * sum(np.linalg.norm(a - b) ** 2 for a, b in zip(marginals(x), marginals(y)))) for y in Y_data] for x in X_data])
    np.testing.assert_allclose(ProjectedQuantumKernel(zz, gamma=gamma).evaluate(X_data, Y_data), expected, atol=1e-10)


# Gram-matrix structure -----------------------------------------------------------------------------------------------------
def test_symmetric_gram_matrix_properties(zz, X_data):
    K = ProjectedQuantumKernel(zz, gamma=1.0).evaluate(X_data)
    assert K.shape == (5, 5)
    np.testing.assert_allclose(K, K.T, atol=1e-14)
    np.testing.assert_allclose(np.diag(K), 1.0)
    assert np.all(K > 0) and np.all(K <= 1.0)
    assert np.linalg.eigvalsh(K).min() > -1e-10

def test_symmetric_and_explicit_forms_agree_and_the_kernel_is_callable(zz, X_data):
    kernel = ProjectedQuantumKernel(zz, gamma=1.0)
    np.testing.assert_allclose(kernel.evaluate(X_data), kernel.evaluate(X_data, X_data), atol=1e-10)
    np.testing.assert_allclose(kernel(X_data[:2], X_data), kernel.evaluate(X_data[:2], X_data))

def test_gamma_controls_the_bandwidth(zz, X_data):
    off = lambda gamma: ProjectedQuantumKernel(zz, gamma=gamma).evaluate(X_data)[np.triu_indices(5, k=1)]
    assert np.all(off(1e-6) > 0.999)                         # tiny gamma: all ones
    assert np.all(off(0.5) >= off(2.0)) and np.all(off(2.0) >= off(50.0))
    assert np.all(off(1e4) < 1e-3)                           # huge gamma: the identity

def test_it_differs_from_the_fidelity_kernel(zz, X_data):
    assert not np.allclose(ProjectedQuantumKernel(zz, gamma=1.0).evaluate(X_data), FidelityQuantumKernel(zz).evaluate(X_data))

def test_projected_features_shape(zz, X_data):
    kernel = ProjectedQuantumKernel(zz)
    assert kernel.projected_features(X_data).shape == (5, 3 * N)

def test_suggest_gamma_converts_the_scale_heuristic(zz, X_data):
    kernel = ProjectedQuantumKernel(zz)
    features = kernel.projected_features(X_data)
    assert kernel.suggest_gamma(X_data) == pytest.approx(2.0 / (features.shape[1] * np.var(features)))
    assert kernel.suggest_gamma(X_data) > 0


# shot noise ------------------------------------------------------------------------------------------------------------------------
def test_shot_kernel_is_reproducible_and_close_to_exact(zz, X_data, Y_data):
    exact = ProjectedQuantumKernel(zz, gamma=1.0).evaluate(X_data, Y_data)
    make = lambda seed: ProjectedQuantumKernel(zz, gamma=1.0, shots=20000, random_state=seed).evaluate(X_data, Y_data)
    np.testing.assert_array_equal(make(3), make(3))
    assert not np.array_equal(make(3), make(4))
    np.testing.assert_allclose(make(3), exact, atol=0.05)

def test_shot_estimates_are_valid_expectation_values_and_the_gram_matrix_stays_psd(zz, X_data):
    kernel = ProjectedQuantumKernel(zz, gamma=1.0, shots=50, enforce_psd=False, random_state=0)
    features = kernel.projected_features(X_data)
    assert np.all(np.abs(features) <= 1.0)
    np.testing.assert_allclose(features * 50, np.round(features * 50), atol=1e-9)             # 2 * (count / shots) - 1 with shots = 50
    K = kernel.evaluate(X_data)
    assert np.linalg.eigvalsh(K).min() > -1e-8


# validation -----------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('gamma, error', [(0.0, ValueError), (-1.0, ValueError), (float('inf'), ValueError),
                                          (float('nan'), ValueError), ('1', TypeError), (True, TypeError)])
def test_gamma_validation(gamma, error):
    with pytest.raises(error):
        ProjectedQuantumKernel(lambda x: angle_encoding(x), gamma=gamma)

@pytest.mark.parametrize('shots, error', [(0, ValueError), (2.5, TypeError), (True, TypeError)])
def test_shots_validation(shots, error):
    with pytest.raises(error):
        ProjectedQuantumKernel(lambda x: angle_encoding(x), shots=shots)

def test_feature_map_validation(X_data):
    with pytest.raises(TypeError):
        ProjectedQuantumKernel('zz')
    with pytest.raises(TypeError):
        ProjectedQuantumKernel(lambda x: np.zeros(8)).evaluate(X_data)
    def measured(x):
        circuit = angle_encoding(x)
        circuit | MeasureQubit([0])
        return circuit
    with pytest.raises(ValueError):
        ProjectedQuantumKernel(measured).evaluate(X_data)

def test_input_shapes_are_validated(zz, X_data):
    kernel = ProjectedQuantumKernel(zz)
    with pytest.raises(ValueError):
        kernel.evaluate(X_data[0])
    with pytest.raises(ValueError):
        kernel.evaluate(X_data, X_data[:, :2])


# with the models ----------------------------------------------------------------------------------------------------------------------
def test_qsvc_trains_on_a_projected_kernel():
    pytest.importorskip('sklearn')
    from AriaQuanta.qml.models.qsvc import QSVC
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0.5, 0.15, (10, 2)), rng.normal(2.6, 0.15, (10, 2))])
    y = np.array([0] * 10 + [1] * 10)
    order = rng.permutation(20)
    X, y = X[order], y[order]
    qsvc = QSVC(ProjectedQuantumKernel(lambda x: angle_encoding(x), gamma=1.0), C=10.0).fit(X[:14], y[:14])
    assert qsvc.score(X[14:], y[14:]) == pytest.approx(1.0)
