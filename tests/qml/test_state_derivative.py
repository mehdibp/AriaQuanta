import numpy as np
import pytest

from AriaQuanta.aqc.ansatz import Ansatz
from AriaQuanta.aqc.gatelibrary import RX, RY, RZ, CX, P
from AriaQuanta.qml.gradients import state_derivatives


def run_state(ansatz):
    return np.asarray(ansatz.run(), dtype=complex).reshape(-1)

def shared_parameter_ansatz():
    ansatz = Ansatz(2, ['a', 'b'])
    ansatz | RY('a', 0) | CX(0, 1) | RY('a', 1) | RX('b', 0) | RZ('b', 1) | RY('a', 0)      # 'a' three times, 'b' twice
    return ansatz

def test_derivatives_match_central_differences_including_shared_parameters():
    ansatz = shared_parameter_ansatz()
    theta = np.array([0.6, -0.9])
    psi, d_psi = state_derivatives(ansatz, run_state, params_values=theta)
    h = 1e-6
    for i in range(2):
        plus, minus = theta.copy(), theta.copy()
        plus[i] += h
        minus[i] -= h
        ansatz.set_params_values(plus)
        state_plus = run_state(ansatz)
        ansatz.set_params_values(minus)
        state_minus = run_state(ansatz)
        np.testing.assert_allclose(d_psi[i], (state_plus - state_minus) / (2 * h), atol=1e-8)
    ansatz.set_params_values(theta)
    np.testing.assert_allclose(psi, run_state(ansatz), atol=1e-14)

def test_gates_of_an_inverted_ansatz_flip_the_sign_of_their_derivative():
    # Circuit.inverse() keeps the parameter names but binds -theta (gate.param_sign = -1)
    ansatz = shared_parameter_ansatz()
    ansatz.set_params_values([0.6, -0.9])
    inverse = ansatz.inverse()
    assert any(gate.param_sign == -1 for gate, _, _ in inverse.params_gates)

    theta, h = np.array([0.3, 1.1]), 1e-6
    _, d_psi = state_derivatives(inverse, run_state, params_values=theta)
    for i in range(2):
        plus, minus = theta.copy(), theta.copy()
        plus[i] += h
        minus[i] -= h
        inverse.set_params_values(plus)
        state_plus = run_state(inverse)
        inverse.set_params_values(minus)
        state_minus = run_state(inverse)
        np.testing.assert_allclose(d_psi[i], (state_plus - state_minus) / (2 * h), atol=1e-8)

def test_a_normalized_state_has_an_imaginary_overlap_with_its_derivative():
    ansatz = shared_parameter_ansatz()
    psi, d_psi = state_derivatives(ansatz, run_state, params_values=[0.3, 1.2])
    np.testing.assert_allclose((np.conj(psi) @ d_psi.T).real, 0.0, atol=1e-12)

def test_ansatz_is_left_bound_to_the_point_and_gates_are_restored():
    ansatz = shared_parameter_ansatz()
    state_derivatives(ansatz, run_state, params_values=[0.6, -0.9])
    np.testing.assert_allclose(ansatz.params_values, [0.6, -0.9])
    reference = shared_parameter_ansatz()
    reference.set_params_values([0.6, -0.9])
    np.testing.assert_allclose(run_state(ansatz), run_state(reference), atol=1e-14)

def test_validation():
    ansatz = Ansatz(1, ['a'])
    ansatz | P('a', 0)
    with pytest.raises(NotImplementedError):
        state_derivatives(ansatz, run_state, params_values=[0.3])
    ansatz = Ansatz(1, ['a'])
    ansatz | RY('a', 0)
    with pytest.raises(TypeError):
        state_derivatives('not an ansatz', run_state)
    with pytest.raises(TypeError):
        state_derivatives(ansatz, 'not callable')
    with pytest.raises(ValueError):
        state_derivatives(ansatz, run_state, params_values=[0.1, 0.2])
    with pytest.raises(ValueError):
        state_derivatives(ansatz, lambda a: 2.0 * run_state(a), params_values=[0.3])
