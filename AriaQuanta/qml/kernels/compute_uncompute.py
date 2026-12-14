from AriaQuanta._utils import np
from AriaQuanta.aqc.circuit import Circuit
from AriaQuanta.qml.kernels.fidelity import FidelityQuantumKernel, _check_pure_state_circuit


# -------------------------------------------------------------------------------------------
# The compute-uncompute fidelity kernel -- the circuit a quantum computer would actually run:
#
#     U(x)|0...0>  followed by  U(y)^dagger   ->   P(all qubits read 0) = |<phi(y)|phi(x)>|^2 = k(x, y)
#
# One circuit PER PAIR of samples, of twice the feature map's depth: O(N^2) circuit runs for an
# N x N Gram matrix (N(N-1)/2 for a training matrix), against the O(N) of FidelityQuantumKernel's
# statevector shortcut. In exact mode both give the same numbers -- that equality is the check
# that Circuit.inverse() is right -- so use this class when you want the genuine hardware-style
# circuit (its depth, its gate count, kernel_circuit(x, y) to draw it) and FidelityQuantumKernel
# when you just want the Gram matrix fast.
# -------------------------------------------------------------------------------------------


class ComputeUncomputeKernel(FidelityQuantumKernel):
    """
    k(x, y) = P(|0...0>) after U(x) and then U(y)^dagger, for the unitary feature map U(.).

    Same parameters (shots, enforce_psd, random_state) and the same meaning as FidelityQuantumKernel.
    With shots=None the exact probability is used; with an int each entry is a binomial estimate
    of it, as a QPU would return.

    The feature map must be a plain unitary circuit starting from |0...0> -- Circuit.inverse() cannot
    uncompute a custom initial state, so amplitude_encoding is NOT supported here (use
    FidelityQuantumKernel for it), and neither are measurements or noise channels.
    """

    def kernel_circuit(self, x: np.ndarray, y: np.ndarray) -> Circuit:
        """
        The compute-uncompute circuit of one pair: the gates of feature_map(x) followed by the
        inverse gates of feature_map(y), on the feature map's qubits. Run it and read
        |state[0]|^2 for k(x, y). A new Circuit is built on every call (the feature maps' own
        circuits are never modified).
        """
        circuit_x = self._feature_circuit(x)
        circuit_y = self._feature_circuit(y)
        if circuit_x.num_of_qubits != circuit_y.num_of_qubits:
            raise ValueError("feature_map(x) and feature_map(y) act on different numbers of qubits ({} and {})."
                             .format(circuit_x.num_of_qubits, circuit_y.num_of_qubits))

        circuit = Circuit(circuit_x.num_of_qubits)
        circuit.initial_state = circuit_x.initial_state
        circuit.statevector = circuit_x.initial_state
        circuit.gates = list(circuit_x.gates) + list(circuit_y.inverse().gates)
        return circuit

    # ------------------------------------------------------------
    def _exact_matrix(self, x_vec: np.ndarray, y_vec: np.ndarray, symmetric: bool) -> np.ndarray:
        n_x, n_y = x_vec.shape[0], y_vec.shape[0]
        matrix = np.zeros((n_x, n_y))
        for i in range(n_x):
            for j in range(i + 1 if symmetric else 0, n_y):          # symmetric: upper triangle only, mirrored below
                matrix[i, j] = self._return_probability(x_vec[i], y_vec[j])
        return matrix + matrix.T if symmetric else matrix            # the diagonal is set to 1 by the caller

    def _return_probability(self, x: np.ndarray, y: np.ndarray) -> float:
        state = np.asarray(self.kernel_circuit(x, y).run(), dtype=complex).reshape(-1)
        return float(np.abs(state[0]) ** 2)

    def _feature_circuit(self, x: np.ndarray) -> Circuit:
        circuit = self.feature_map(np.asarray(x, dtype=float))
        if not isinstance(circuit, Circuit):
            raise TypeError("'feature_map' must return a Circuit, got {}.".format(type(circuit).__name__))
        _check_pure_state_circuit(circuit)
        return circuit

    def __repr__(self) -> str:
        return "ComputeUncomputeKernel(shots={}, enforce_psd={})".format(self.shots, self.enforce_psd)
