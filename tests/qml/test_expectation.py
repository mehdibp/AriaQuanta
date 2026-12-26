import numpy as np
import pytest

from AriaQuanta.aqc.circuit import Circuit
from AriaQuanta.aqc.hamiltonian import Hamiltonian
from AriaQuanta.aqc.gatelibrary import RY, RX, CX, H, Barrier
from AriaQuanta.aqc.measure import MeasureQubit
from AriaQuanta.aqc.noise import BitFlipNoise
from AriaQuanta.algorithms.eigen_solver import find_expectation_value
from AriaQuanta.backend import Simulator
from AriaQuanta.qml.models.qnn import QNN

H_MIXED = Hamiltonian([('Z0', 0.5), ('X1', -0.3), ('Y0Z2', 0.7), ('Z1Z2', 1.1), ('I', 0.2)])


def circuit():
    qc = Circuit(3)
    qc | RY(0.4, 0) | RX(1.1, 1) | RY(2.0, 2) | Barrier() | CX(0, 1) | CX(1, 2) | RX(0.3, 0)
    return qc

def reference(qc, hamiltonian):
    psi = np.asarray(qc.run()).reshape(-1)
    return np.real(np.vdot(psi, hamiltonian.matrix(qc.num_of_qubits) @ psi))


def test_exact_value_matches_the_matrix():
    qc = circuit()
    assert find_expectation_value(qc, H_MIXED, None)[1] == pytest.approx(reference(qc, H_MIXED), abs=1e-12)

def test_shot_estimate_is_close_and_really_random():
    np.random.seed(0)
    qc = circuit()
    values = [find_expectation_value(qc, H_MIXED, 2000)[1] for _ in range(50)]
    assert np.mean(values) == pytest.approx(reference(qc, H_MIXED), abs=0.02)
    assert np.std(values) > 0.005

@pytest.mark.parametrize('extra, expected', [(H(0), True), (MeasureQubit([0]), False), (BitFlipNoise(0.1, 0), False)])
def test_is_deterministic(extra, expected):
    qc = circuit()
    qc | extra
    assert qc.is_deterministic is expected

def test_exact_value_needs_a_deterministic_circuit():
    qc = circuit()
    qc | BitFlipNoise(0.1, 0)
    with pytest.raises(ValueError):
        find_expectation_value(qc, H_MIXED, None)
    find_expectation_value(qc, H_MIXED, 20)                 # shots still work, one run per shot

@pytest.mark.parametrize('make, runs', [(circuit, 1), (lambda: circuit() | BitFlipNoise(0.1, 0), 25)])
def test_simulator_runs_a_deterministic_circuit_once(monkeypatch, make, runs):
    calls = []
    original = Circuit.run
    monkeypatch.setattr(Circuit, 'run', lambda self: calls.append(1) or original(self))
    result = Simulator().simulate(make(), 25, show_progress=False)
    assert len(calls) == runs and len(result.statevector_all) == 25
    assert sum(result.count()[0].values()) == 25

def test_qnn_exact_mode():
    from AriaQuanta.aqc.ansatz import Ansatz
    ansatz = Ansatz(1, ['a'])
    ansatz | RY('a', 0)
    qnn = QNN(lambda x: Circuit(1), ansatz, Hamiltonian([('Z0', 1.0)]), num_of_iter_measure=None, initial_params=[0.7])
    assert qnn.forward_sample(np.zeros(1))[0] == pytest.approx(np.cos(0.7), abs=1e-12)
    assert qnn.backward(np.zeros((1, 1)))[0, 0, 0] == pytest.approx(-np.sin(0.7), abs=1e-12)
