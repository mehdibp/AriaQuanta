from typing import Dict, List, Optional, Tuple

from AriaQuanta._utils import np

from AriaQuanta.aqc.circuit import Circuit
from AriaQuanta.backend.simulator import Simulator
from AriaQuanta.aqc.gatelibrary import H, Sdg
from AriaQuanta.aqc.hamiltonian import Hamiltonian, parse_pauli_string


# -------------------------------------------------------------------------------------------
def _basis_change_gates(pauli_string: str, num_of_qubits: int) -> List:
    # the gates that turn a measurement of pauli_string into a Z-basis measurement
    gates = []

    active_qubits = parse_pauli_string(pauli_string, num_of_qubits)
    for qubit, pauli_char in active_qubits:
        if pauli_char == 'X':
            gates.append(H(qubit))
        elif pauli_char == 'Y':
            gates += [Sdg(qubit), H(qubit)]         # 'Z' needs no basis change
    return gates

# -------------------------------------------------------------------------------------------
def pauli_transform_circuit(circuit: Circuit, pauli_string: str) -> Circuit:
    """
    Return a *copy* of circuit with the basis-change gates needed to measure pauli_string
    in the Z basis appended (H for X, Sdg+H for Y; Z/I need no rotation). The original
    circuit is left untouched.

    :param circuit: Circuit to base the rotated copy on.
    :param pauli_string: e.g. 'Z0X1'.
    :return: A new Circuit with the basis-change gates appended.
    """
    circuit_copy = circuit.copy()

    for gate in _basis_change_gates(pauli_string, circuit.num_of_qubits):
        circuit_copy | gate

    return circuit_copy

# -------------------------------------------------------------------------------------------
def find_expectation_value(circuit: Circuit, hamiltonian: Hamiltonian, num_of_iter_measure: Optional[int]) -> Tuple[Dict[str, float], float]:
    """
    <psi|H|psi> for the state prepared by circuit, term by term.

    :param circuit: Circuit that prepares the state |psi> (not yet measured).
    :param hamiltonian: Hamiltonian whose expectation value is wanted.
    :param num_of_iter_measure: Number of measurement shots per measurement basis, or None for the exact value
                    (no shot noise). None needs a deterministic circuit (no measurement, classical control or noise).
    :return: (per-term weighted expectation values, total energy)
    """
    if not isinstance(circuit, Circuit):
        raise TypeError("'circuit' must be a Circuit instance, got {}.".format(type(circuit).__name__))
    if not isinstance(hamiltonian, Hamiltonian):
        raise TypeError("'hamiltonian' must be a Hamiltonian instance, got {}.".format(type(hamiltonian).__name__))
    if num_of_iter_measure is not None:
        if not isinstance(num_of_iter_measure, int) or isinstance(num_of_iter_measure, bool):
            raise TypeError("'num_of_iter_measure' must be an int or None, got {}.".format(type(num_of_iter_measure).__name__))
        if num_of_iter_measure < 1:
            raise ValueError("'num_of_iter_measure' must be at least 1, got {}.".format(num_of_iter_measure))

    num_of_qubits = circuit.num_of_qubits
    deterministic = circuit.is_deterministic
    if num_of_iter_measure is None and not deterministic:
        raise ValueError("An exact expectation value (num_of_iter_measure=None) needs a circuit without measurement, "
                         "classical control or noise; give a number of shots instead.")

    # a deterministic circuit is run once; every measurement basis starts from this state
    state = circuit.copy().run() if deterministic else None

    def probabilities_in_basis(pauli_string: str) -> np.ndarray:
        # probability of every bit string after rotating pauli_string into the Z basis ('I' -> no rotation)
        if not deterministic:           # random circuit: every shot must be its own run
            circuit_rotated = pauli_transform_circuit(circuit, pauli_string)
            _, probability = Simulator().simulate(circuit_rotated, num_of_iter_measure, 4, show_progress=False).count()
            return np.array([probability[key] for key in sorted(probability)])

        rotated = state
        for gate in _basis_change_gates(pauli_string, num_of_qubits):
            rotated = gate.apply(num_of_qubits, rotated)
        probabilities = np.abs(rotated.reshape(-1)) ** 2
        probabilities = probabilities / probabilities.sum()
        if num_of_iter_measure is None:
            return probabilities
        return np.random.multinomial(num_of_iter_measure, probabilities) / num_of_iter_measure

    indices = np.arange(2 ** num_of_qubits)
    probability_z = None                # measured once; every term made of Z/I only reuses it
    pauli_exp_value: Dict[str, float] = {}
    total_energy = 0.0

    for pauli_string, coef in zip(hamiltonian.paulis, hamiltonian.coefs):
        active_qubits = parse_pauli_string(pauli_string, num_of_qubits)   # [(qubit, 'X'|'Y'|'Z'), ...]

        if not active_qubits:
            this_exp_value = 1.0        # every factor is identity
        else:
            if any(pauli_char in ('X', 'Y') for _, pauli_char in active_qubits):
                probabilities = probabilities_in_basis(pauli_string)
            else:
                if probability_z is None:
                    probability_z = probabilities_in_basis('I')
                probabilities = probability_z

            # +1 for bit strings with even parity on the term's qubits, -1 for odd (qubit 0 = most significant bit)
            parity = np.zeros(2 ** num_of_qubits, dtype=int)
            for qubit, _ in active_qubits:
                parity ^= (indices >> (num_of_qubits - 1 - qubit)) & 1
            this_exp_value = float(np.sum(probabilities * (1 - 2 * parity)))

        pauli_exp_value[pauli_string] = this_exp_value * coef
        total_energy += this_exp_value * coef

    # example:
    # {'I': 1.0, 'Z0': 0.0, 'Z1': 0.2, 'Z0Z1': 0.4, 'X0X1': -0.4}
    #  0.2
    return pauli_exp_value, total_energy
