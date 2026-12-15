import numpy as np
import pytest

from AriaQuanta.aqc.ansatz import Ansatz
from AriaQuanta.aqc.circuit import Circuit
from AriaQuanta.aqc.gatelibrary import RY, P
from AriaQuanta.qml.ansatz import DataReUploadingAnsatz, HardwareEfficientAnsatz
from AriaQuanta.qml.kernels import FidelityQuantumKernel, TrainableFidelityQuantumKernel


@pytest.fixture
def X():
    return np.random.default_rng(0).uniform(0, np.pi, (5, 2))

@pytest.fixture
def Y():
    return np.random.default_rng(1).uniform(0, np.pi, (3, 2))

@pytest.fixture
def kernel():
    return TrainableFidelityQuantumKernel(DataReUploadingAnsatz(n_features=2, reps=2), random_state=0)


# it is a fidelity kernel of the bound circuit -------------------------------------------------------------------------------------
def test_evaluate_is_the_fidelity_of_the_bound_circuit(kernel, X, Y):
    def state(x):
        circuit = kernel.ansatz
        circuit.set_input_values(x)
        return np.asarray(circuit.run(), dtype=complex).reshape(-1)
    expected = np.abs(np.array([state(x) for x in X]).conj() @ np.array([state(y) for y in Y]).T) ** 2
    np.testing.assert_allclose(kernel.evaluate(X, Y), expected, atol=1e-12)

def test_it_matches_a_plain_fidelity_kernel_built_on_a_copy_of_the_circuit(X, Y):
    ansatz = DataReUploadingAnsatz(n_features=2, reps=2)
    kernel = TrainableFidelityQuantumKernel(ansatz, random_state=3)
    twin = DataReUploadingAnsatz(n_features=2, reps=2)
    twin.set_params_values(kernel.params_values)
    def feature_map(x):
        twin.set_input_values(x)
        return twin
    np.testing.assert_allclose(kernel.evaluate(X, Y), FidelityQuantumKernel(feature_map).evaluate(X, Y), atol=1e-12)

def test_gram_matrix_properties(kernel, X):
    K = kernel.evaluate(X)
    np.testing.assert_allclose(K, K.T, atol=1e-14)
    np.testing.assert_allclose(np.diag(K), 1.0)
    assert np.all(K >= 0) and np.all(K <= 1 + 1e-12)
    assert np.linalg.eigvalsh(K).min() > -1e-10


# the weights ---------------------------------------------------------------------------------------------------------------------------
def test_weights_live_in_the_ansatz_and_changing_them_changes_the_kernel(kernel, X):
    assert kernel.num_of_params == len(kernel.params_names) == 6
    before = kernel.evaluate(X)
    new = kernel.params_values + 0.7
    kernel.set_params_values(new)
    np.testing.assert_allclose(kernel.ansatz.params_values, new)
    assert not np.allclose(kernel.evaluate(X), before)

def test_initial_params_default_is_reproducible_with_random_state():
    make = lambda seed: TrainableFidelityQuantumKernel(DataReUploadingAnsatz(n_features=2, reps=1), random_state=seed).params_values
    np.testing.assert_array_equal(make(3), make(3))
    assert not np.allclose(make(3), make(4))

def test_explicit_initial_params():
    kernel = TrainableFidelityQuantumKernel(DataReUploadingAnsatz(n_features=2, reps=1), initial_params=np.arange(4) * 0.1)
    np.testing.assert_allclose(kernel.params_values, np.arange(4) * 0.1)
    with pytest.raises(ValueError):
        TrainableFidelityQuantumKernel(DataReUploadingAnsatz(n_features=2, reps=1), initial_params=[0.1])

def test_params_values_is_a_copy(kernel):
    values = kernel.params_values
    values += 1.0
    assert not np.allclose(kernel.params_values, values)

def test_a_trainable_block_after_all_the_data_gates_cancels_out_of_the_kernel(X, Y):
    # reps=0: data upload, then ONE trainable layer -- V(theta) cancels in <phi(y)|phi(x)>, so theta is irrelevant
    kernel = TrainableFidelityQuantumKernel(DataReUploadingAnsatz(n_features=2, reps=0), random_state=0)
    before = kernel.evaluate(X, Y)
    kernel.set_params_values(kernel.params_values + 1.3)
    np.testing.assert_allclose(kernel.evaluate(X, Y), before, atol=1e-12)
    _, gradient = kernel.evaluate_with_gradient(X)
    np.testing.assert_allclose(gradient, 0.0, atol=1e-12)

def test_shot_noise_applies_to_evaluate_only(X):
    kernel = TrainableFidelityQuantumKernel(DataReUploadingAnsatz(n_features=2, reps=1), shots=30, random_state=0)
    exact, _ = kernel.evaluate_with_gradient(X)
    assert not np.allclose(kernel.evaluate(X), exact)                    # evaluate() is a finite-shot estimate ...
    np.testing.assert_allclose(exact, kernel.evaluate_with_gradient(X)[0])  # ... the exact path is deterministic


# the exact Gram derivative ----------------------------------------------------------------------------------------------------------------
def finite_difference_gram(kernel, X, h=1e-6):
    theta = kernel.params_values
    derivatives = []
    for i in range(theta.size):
        plus, minus = theta.copy(), theta.copy()
        plus[i] += h
        minus[i] -= h
        kernel.set_params_values(plus)
        k_plus = kernel.evaluate(X)
        kernel.set_params_values(minus)
        k_minus = kernel.evaluate(X)
        derivatives.append((k_plus - k_minus) / (2 * h))
    kernel.set_params_values(theta)
    return np.array(derivatives)

def test_gram_and_gradient_match_evaluate_and_central_differences(kernel, X):
    K, dK = kernel.evaluate_with_gradient(X)
    assert dK.shape == (kernel.num_of_params, 5, 5)
    np.testing.assert_allclose(K, kernel.evaluate(X), atol=1e-12)
    np.testing.assert_allclose(dK, finite_difference_gram(kernel, X), atol=1e-7)

def test_gradient_with_entangling_gates_and_several_parameter_kinds(X):
    ansatz = DataReUploadingAnsatz(n_features=2, reps=2, trainable_rotation=['RX', 'RZ'], num_of_qubits=3)
    kernel = TrainableFidelityQuantumKernel(ansatz, random_state=1)
    _, dK = kernel.evaluate_with_gradient(X)
    np.testing.assert_allclose(dK, finite_difference_gram(kernel, X), atol=1e-7)

def test_gradient_is_symmetric_with_zero_diagonal(kernel, X):
    _, dK = kernel.evaluate_with_gradient(X)
    np.testing.assert_allclose(dK, np.swapaxes(dK, 1, 2), atol=1e-12)
    np.testing.assert_allclose(np.diagonal(dK, axis1=1, axis2=2), 0.0, atol=1e-12)

def test_a_weight_shared_by_several_gates_is_differentiated_correctly(X):
    ansatz = Ansatz(2, ['w'], input_names=['x0', 'x1'])
    ansatz | RY('x0', 0) | RY('w', 0) | RY('x1', 1) | RY('w', 1) | RY('x0', 1) | RY('w', 0)
    kernel = TrainableFidelityQuantumKernel(ansatz, initial_params=[0.7])
    _, dK = kernel.evaluate_with_gradient(X)
    np.testing.assert_allclose(dK, finite_difference_gram(kernel, X), atol=1e-7)

def test_unsupported_trainable_gates_are_rejected_for_the_exact_gradient(X):
    ansatz = Ansatz(1, ['w'], input_names=['x0'])
    ansatz | RY('x0', 0) | P('w', 0) | RY('x0', 0)
    kernel = TrainableFidelityQuantumKernel(ansatz, initial_params=[0.4])
    kernel.evaluate(X[:, :1])                                                       # plain evaluation still works
    with pytest.raises(NotImplementedError):
        kernel.evaluate_with_gradient(X[:, :1])


# validation ----------------------------------------------------------------------------------------------------------------------------------
def test_ansatz_must_be_an_ansatz_with_input_parameters():
    with pytest.raises(TypeError):
        TrainableFidelityQuantumKernel(Circuit(2))
    with pytest.raises(ValueError):
        TrainableFidelityQuantumKernel(HardwareEfficientAnsatz(2, reps=1))          # no input parameters: data would never enter

def test_sample_size_must_match_the_inputs(kernel):
    with pytest.raises(ValueError):
        kernel.evaluate(np.ones((3, 5)))
