import numpy as np
import pytest

from AriaQuanta.aqc.circuit import Circuit
from AriaQuanta.aqc.ansatz import Ansatz
from AriaQuanta.aqc.gatelibrary import RX, RY, RZ, CX, P
from AriaQuanta.qml.gradients import fubini_study_metric, natural_gradient, NaturalGradient
from AriaQuanta.qml.models.qnn import QNN
from AriaQuanta.qml.models.vqc import VQC, SoftmaxOutputMap
from AriaQuanta.qml.training.loss import CategoricalCrossEntropyLoss
from AriaQuanta.qml.training.optimizer import GradientDescent


def run_state(ansatz):
    return np.asarray(ansatz.run(), dtype=complex).reshape(-1)


def two_layer_ansatz(n=3):
    """RY, RZ on every qubit, a CX chain, then RY, RZ again: 4 * n parameters, mixed gate types and entanglement."""
    names = ['t{}'.format(i) for i in range(4 * n)]
    ansatz = Ansatz(n, names)
    k = 0
    for q in range(n):
        ansatz | RY(names[k], q); k += 1
    for q in range(n):
        ansatz | RZ(names[k], q); k += 1
    for q in range(n - 1):
        ansatz | CX(q, q + 1)
    for q in range(n):
        ansatz | RY(names[k], q); k += 1
    for q in range(n):
        ansatz | RZ(names[k], q); k += 1
    return ansatz


# Qiskit references -------------------------------------------------------------------------------------
def qiskit_two_layer_circuit(theta, n=3):
    qi = pytest.importorskip('qiskit')
    circuit = qi.QuantumCircuit(n)
    k = 0
    for q in range(n):
        circuit.ry(theta[k], q); k += 1
    for q in range(n):
        circuit.rz(theta[k], q); k += 1
    for q in range(n - 1):
        circuit.cx(q, q + 1)
    for q in range(n):
        circuit.ry(theta[k], q); k += 1
    for q in range(n):
        circuit.rz(theta[k], q); k += 1
    return circuit

def finite_difference_metric(state_of, theta, h=1e-6):
    """Fubini-Study metric from central-difference state derivatives -- independent of the shift-rule construction."""
    from qiskit.quantum_info import Statevector
    psi = Statevector(state_of(theta)).data
    d = np.array([(Statevector(state_of(theta + h * e)).data - Statevector(state_of(theta - h * e)).data) / (2 * h) for e in np.eye(theta.size)])
    overlap = np.conj(d) @ d.T
    berry = np.conj(d) @ psi
    return np.real(overlap - np.outer(berry, np.conj(berry)))


# analytic values -----------------------------------------------------------------------------------------
def test_single_ry_has_metric_one_quarter():
    ansatz = Ansatz(1, ['a'])
    ansatz | RY('a', 0)
    for value in (0.3, -1.2, 2.9):
        np.testing.assert_allclose(fubini_study_metric(ansatz, run_state, params_values=[value]), [[0.25]], atol=1e-12)

def test_rx_then_ry_metric_is_diagonal_with_cosine_squared():
    # textbook example (Stokes et al.): g = diag(1/4, cos^2(a) / 4) for RX(a) followed by RY(b) on |0>
    ansatz = Ansatz(1, ['a', 'b'])
    ansatz | RX('a', 0) | RY('b', 0)
    a, b = 0.7, 1.1
    np.testing.assert_allclose(fubini_study_metric(ansatz, run_state, params_values=[a, b]), np.diag([0.25, np.cos(a) ** 2 / 4]), atol=1e-12)

def test_a_redundant_parameter_has_zero_metric():
    ansatz = Ansatz(1, ['a'])
    ansatz | RZ('a', 0)                                           # RZ on |0> only changes the global phase
    np.testing.assert_allclose(fubini_study_metric(ansatz, run_state, params_values=[0.8]), [[0.0]], atol=1e-12)

def test_metric_is_symmetric_positive_semidefinite_and_has_the_right_shape():
    ansatz = two_layer_ansatz()
    theta = np.random.default_rng(0).uniform(-np.pi, np.pi, 12)
    g = fubini_study_metric(ansatz, run_state, params_values=theta)
    assert g.shape == (12, 12)
    np.testing.assert_allclose(g, g.T, atol=1e-14)
    assert np.linalg.eigvalsh(g).min() > -1e-10


# against Qiskit ---------------------------------------------------------------------------------------------
@pytest.mark.qiskit
def test_metric_matches_qiskit_finite_differences():
    theta = np.random.default_rng(1).uniform(-np.pi, np.pi, 12)
    ansatz = two_layer_ansatz()
    g = fubini_study_metric(ansatz, run_state, params_values=theta)
    reference = finite_difference_metric(lambda t: qiskit_two_layer_circuit(t), theta)
    np.testing.assert_allclose(g, reference, atol=1e-7)

@pytest.mark.qiskit
def test_metric_matches_qiskits_reverse_qgt():
    pytest.importorskip('qiskit')
    qiskit_algorithms_gradients = pytest.importorskip('qiskit_algorithms.gradients')
    from qiskit.circuit import ParameterVector
    n = 3
    theta = np.random.default_rng(2).uniform(-np.pi, np.pi, 12)
    template = qiskit_two_layer_circuit(ParameterVector('t', 12))
    qgt = qiskit_algorithms_gradients.ReverseQGT().run([template], [theta]).result().qgts[0]
    g = fubini_study_metric(two_layer_ansatz(n), run_state, params_values=theta)
    np.testing.assert_allclose(g, np.real(qgt), atol=1e-8)                 # QFI = 4 * Re(QGT) = 4 * g

@pytest.mark.qiskit
def test_a_parameter_shared_by_several_gates_matches_qiskit():
    qi = pytest.importorskip('qiskit')
    ansatz = Ansatz(2, ['a', 'b'])
    ansatz | RY('a', 0) | CX(0, 1) | RY('a', 1) | RX('b', 0) | RY('a', 0)       # 'a' appears three times
    theta = np.array([0.6, -0.9])

    def circuit_of(t):
        circuit = qi.QuantumCircuit(2)
        circuit.ry(float(t[0]), 0); circuit.cx(0, 1); circuit.ry(float(t[0]), 1); circuit.rx(float(t[1]), 0); circuit.ry(float(t[0]), 0)
        return circuit
    g = fubini_study_metric(ansatz, run_state, params_values=theta)
    np.testing.assert_allclose(g, finite_difference_metric(circuit_of, theta), atol=1e-7)


# state handling -------------------------------------------------------------------------------------------------
def test_params_values_bind_the_ansatz_to_that_point():
    ansatz = Ansatz(1, ['a', 'b'])
    ansatz | RX('a', 0) | RY('b', 0)
    ansatz.set_params_values([0.1, 0.2])
    fubini_study_metric(ansatz, run_state, params_values=[0.9, -0.4])
    np.testing.assert_allclose(ansatz.params_values, [0.9, -0.4])

def test_gates_are_restored_even_when_state_fn_raises():
    ansatz = two_layer_ansatz()
    theta = np.random.default_rng(3).uniform(-np.pi, np.pi, 12)
    expected = fubini_study_metric(ansatz, run_state, params_values=theta)
    calls = {'n': 0}
    def failing(a):
        calls['n'] += 1
        if calls['n'] == 4:
            raise RuntimeError('boom')
        return run_state(a)
    with pytest.raises(RuntimeError):
        fubini_study_metric(ansatz, failing, params_values=theta)
    np.testing.assert_allclose(fubini_study_metric(ansatz, run_state, params_values=theta), expected, atol=1e-14)


# validation ---------------------------------------------------------------------------------------------------------
def test_unsupported_trainable_gates_are_rejected():
    ansatz = Ansatz(1, ['a'])
    ansatz | P('a', 0)
    with pytest.raises(NotImplementedError):
        fubini_study_metric(ansatz, run_state, params_values=[0.3])

def test_state_fn_must_return_a_normalized_state():
    ansatz = Ansatz(1, ['a'])
    ansatz | RY('a', 0)
    with pytest.raises(ValueError):
        fubini_study_metric(ansatz, lambda a: 2.0 * run_state(a), params_values=[0.3])

def test_input_validation():
    ansatz = Ansatz(1, ['a'])
    ansatz | RY('a', 0)
    with pytest.raises(TypeError):
        fubini_study_metric('not an ansatz', run_state)
    with pytest.raises(TypeError):
        fubini_study_metric(ansatz, 'not callable')
    with pytest.raises(ValueError):
        fubini_study_metric(ansatz, run_state, params_values=[0.1, 0.2])


# natural_gradient -------------------------------------------------------------------------------------------------------
def test_natural_gradient_solves_the_regularized_system():
    rng = np.random.default_rng(4)
    A = rng.normal(size=(4, 4))
    metric = A @ A.T
    gradient = rng.normal(size=4)
    result = natural_gradient(gradient, metric, regularization=0.1)
    np.testing.assert_allclose((metric + 0.1 * np.eye(4)) @ result, gradient, atol=1e-10)

def test_natural_gradient_with_a_diagonal_metric_rescales_each_component():
    np.testing.assert_allclose(natural_gradient(np.array([1.0, 2.0]), np.diag([0.25, 0.5]), regularization=0.0), [4.0, 4.0])

def test_identity_metric_only_shrinks_by_the_regularization():
    np.testing.assert_allclose(natural_gradient(np.array([1.0, -2.0]), np.eye(2), regularization=1.0), [0.5, -1.0])

def test_singular_metric_needs_regularization():
    metric = np.diag([1.0, 0.0])
    assert np.all(np.isfinite(natural_gradient(np.array([1.0, 0.0]), metric, regularization=1e-3)))
    with pytest.raises(np.linalg.LinAlgError):
        natural_gradient(np.array([1.0, 1.0]), metric, regularization=0.0)

@pytest.mark.parametrize('gradient, metric, regularization', [
    (np.zeros((2, 2)), np.eye(2), 1e-3),                 # gradient must be 1-D
    (np.zeros(2), np.eye(3), 1e-3),                      # shape mismatch
    (np.array([1.0, np.nan]), np.eye(2), 1e-3),
    (np.zeros(2), np.array([[1.0, np.inf], [np.inf, 1.0]]), 1e-3),
    (np.zeros(2), np.eye(2), -1.0),
])
def test_natural_gradient_validation(gradient, metric, regularization):
    with pytest.raises(ValueError):
        natural_gradient(gradient, metric, regularization=regularization)


# metric of a model circuit (feature map + ansatz) -------------------------------------------------------------
@pytest.mark.qiskit
def test_sample_metric_includes_the_feature_map_and_matches_qiskit(ry_cx_ansatz, ry_feature_map, three_observables, exact_measurements):
    qi = pytest.importorskip('qiskit')
    N, REPS = 3, 2
    theta = np.random.default_rng(5).uniform(-np.pi, np.pi, N * REPS)
    X = np.random.default_rng(6).uniform(0, np.pi, (2, N))
    qnn = QNN(ry_feature_map(N), ry_cx_ansatz(N, REPS), three_observables, initial_params=theta)

    def circuit_of(x):
        def build(t):
            circuit = qi.QuantumCircuit(N)
            for q in range(N):
                circuit.ry(float(x[q]), q)
            k = 0
            for _ in range(REPS):
                for q in range(N):
                    circuit.ry(float(t[k]), q); k += 1
                for q in range(N - 1):
                    circuit.cx(q, q + 1)
            return circuit
        return build

    for x in X:
        metric = sample_metric(qnn, x)
        assert metric.shape == (N * REPS, N * REPS)
        np.testing.assert_allclose(metric, finite_difference_metric(circuit_of(x), theta), atol=1e-7)
    np.testing.assert_allclose(qnn.params_values, theta)                       # weights untouched


def sample_metric(qnn, x):
    return fubini_study_metric(qnn.ansatz, lambda _ansatz: qnn.build_circuit(x).run())


# VQC(gradient_transform=NaturalGradient()) ----------------------------------------------------------------------------------------------
@pytest.fixture
def toy_data():
    X = np.random.default_rng(7).uniform(0, np.pi, (6, 3))
    return X, np.argmax(X, axis=1)

def make_vqc(ry_cx_ansatz, ry_feature_map, three_observables, optimizer, **kwargs):
    return VQC(ry_feature_map(3), ry_cx_ansatz(3, 2), three_observables, CategoricalCrossEntropyLoss(), optimizer,
               output_map=SoftmaxOutputMap(2.5), random_state=0, num_of_iter_measure=10, **kwargs)

def test_fit_step_is_the_preconditioned_batch_gradient(ry_cx_ansatz, ry_feature_map, three_observables, toy_data, exact_measurements):
    X, y = toy_data
    lr, lam = 0.1, 1e-2
    vqc = make_vqc(ry_cx_ansatz, ry_feature_map, three_observables, GradientDescent(learning_rate=lr), gradient_transform=NaturalGradient(regularization=lam))
    theta = vqc.ansatz.params_values.copy()
    gradient = np.mean([vqc._gradient_for_sample(x, label)[0] for x, label in zip(X, y)], axis=0)
    metric = np.mean([sample_metric(vqc.qnn, x) for x in X], axis=0)
    expected = theta - lr * np.linalg.solve(metric + lam * np.eye(theta.size), gradient)

    vqc.fit(X, y, epochs=1, shuffle=False)                                     # one full-batch step
    np.testing.assert_allclose(vqc.ansatz.params_values, expected, atol=1e-10)

def test_the_registered_name_gives_the_same_step_as_the_instance(ry_cx_ansatz, ry_feature_map, three_observables, toy_data, exact_measurements):
    X, y = toy_data
    by_name = make_vqc(ry_cx_ansatz, ry_feature_map, three_observables, GradientDescent(learning_rate=0.1), gradient_transform='natural_gradient')
    by_instance = make_vqc(ry_cx_ansatz, ry_feature_map, three_observables, GradientDescent(learning_rate=0.1), gradient_transform=NaturalGradient())
    by_name.fit(X, y, epochs=1, shuffle=False)
    by_instance.fit(X, y, epochs=1, shuffle=False)
    np.testing.assert_allclose(by_name.ansatz.params_values, by_instance.ansatz.params_values, atol=1e-12)

def test_natural_gradient_is_off_by_default(ry_cx_ansatz, ry_feature_map, three_observables, toy_data, exact_measurements):
    X, y = toy_data
    lr = 0.1
    vqc = make_vqc(ry_cx_ansatz, ry_feature_map, three_observables, GradientDescent(learning_rate=lr))
    theta = vqc.ansatz.params_values.copy()
    gradient = np.mean([vqc._gradient_for_sample(x, label)[0] for x, label in zip(X, y)], axis=0)
    vqc.fit(X, y, epochs=1, shuffle=False)
    np.testing.assert_allclose(vqc.ansatz.params_values, theta - lr * gradient, atol=1e-10)

def test_fit_with_natural_gradient_reduces_the_loss(ry_cx_ansatz, ry_feature_map, three_observables, toy_data, exact_measurements):
    X, y = toy_data
    vqc = make_vqc(ry_cx_ansatz, ry_feature_map, three_observables, GradientDescent(learning_rate=0.1), gradient_transform=NaturalGradient())
    history = vqc.fit(X, y, epochs=10, batch_size=3, random_state=0)
    assert history['loss'][-1] < history['loss'][0]

def test_qng_regularization_must_be_positive():
    for bad in (0.0, -1e-3):
        with pytest.raises(ValueError):
            NaturalGradient(regularization=bad)