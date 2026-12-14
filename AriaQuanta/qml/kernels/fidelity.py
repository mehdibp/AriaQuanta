from typing import Callable, Optional

from AriaQuanta._utils import np
from AriaQuanta.aqc.circuit import Circuit
from AriaQuanta.aqc.measure import Measure
from AriaQuanta.aqc.operations import Operations
from AriaQuanta.aqc.noise import NoiseClass
from AriaQuanta.qml.kernels.base import QuantumKernel


# -------------------------------------------------------------------------------------------
# Fidelity quantum kernel (Havlicek et al., Nature 2019; Schuld & Killoran, PRL 2019):
#
#     k(x, y) = |<phi(x)|phi(y)>|^2 ,     |phi(x)> = U(x)|0...0>  (the feature map's state)
#
# On hardware this overlap is estimated with a compute-uncompute circuit U(y)^dagger U(x),
# measuring the probability of |0...0> -- one circuit per PAIR of samples, O(N^2) circuits for an
# N x N Gram matrix. AriaQuanta is a statevector simulator, so this class takes the same shortcut
# as Qiskit ML's FidelityStatevectorKernel: run the feature map ONCE per sample, then every entry
# is an inner product -- O(N) circuit runs plus one (N x 2^n) @ (2^n x M) product.
#
# shots != None imitates the hardware estimate: each entry is replaced by a binomial sample
# Binomial(shots, k) / shots, i.e. the frequency of |0...0> in `shots` compute-uncompute runs.
# The genuine compute-uncompute circuit is ComputeUncomputeKernel (compute_uncompute.py), a subclass of this one.
# -------------------------------------------------------------------------------------------


class FidelityQuantumKernel(QuantumKernel):
    """
    k(x, y) = |<phi(x)|phi(y)>|^2 for the pure state phi(x) prepared by feature_map(x).

    :param feature_map: Callable(x) -> Circuit, e.g. `lambda x: zz_feature_map(x, reps=2)`.
                    The circuit must be unitary: no Measure, classical control or noise
                    channel (those make run() stochastic and the state no longer pure). An
                    initial state set by the feature map (amplitude_encoding) is honoured.
    :param shots: None (default) for the exact kernel. An int simulates a finite-shot estimate
                    of every entry (binomial sampling); the symmetric Gram matrix then stays
                    symmetric with an exact unit diagonal, and enforce_psd repairs its spectrum.
    :param enforce_psd: See QuantumKernel.
    :param random_state: Seeds the shot-noise sampling.
    """

    def __init__(self, feature_map: Callable[[np.ndarray], Circuit], shots: Optional[int]=None, enforce_psd: bool=True,
                 random_state: Optional[int]=None) -> None:

        super().__init__(feature_map, enforce_psd=enforce_psd)

        if shots is not None:
            if not isinstance(shots, int) or isinstance(shots, bool):
                raise TypeError("'shots' must be an int or None, got {}.".format(type(shots).__name__))
            if shots < 1:
                raise ValueError("'shots' must be at least 1, got {}.".format(shots))
        self.shots = shots
        self._rng = np.random.default_rng(random_state)


    # ------------------------------------------------------------
    def statevectors(self, _vec: np.ndarray) -> np.ndarray:
        """The feature-map state of every sample, shape (n_samples, 2**n). One circuit run per sample."""
        _vec = np.asarray(_vec, dtype=float)
        if _vec.ndim != 2:
            raise ValueError("'_vec' must be 2-D (n_samples, n_features), got shape {}.".format(_vec.shape))
        states = [self._statevector(x) for x in _vec]
        sizes = {s.size for s in states}
        if len(sizes) != 1:
            raise ValueError("feature_map produced circuits of different sizes for different samples: {}.".format(sorted(sizes)))
        return np.stack(states)

    # ------------------------------------------------------------
    def _evaluate(self, x_vec: np.ndarray, y_vec: np.ndarray, symmetric: bool) -> np.ndarray:
        kernel_matrix = np.clip(self._exact_matrix(x_vec, y_vec, symmetric), 0.0, 1.0)   # rounding can push it a hair past 1

        if self.shots is not None:
            kernel_matrix = self._sample(kernel_matrix, symmetric)
        if symmetric:
            np.fill_diagonal(kernel_matrix, 1.0)                          # k(x, x) = 1, no need to estimate it
        return kernel_matrix

    def _exact_matrix(self, x_vec: np.ndarray, y_vec: np.ndarray, symmetric: bool) -> np.ndarray:
        """
        The exact |<phi(x_i)|phi(y_j)>|^2 matrix -- the one step that differs between the kernels built on this
        class (ComputeUncomputeKernel overrides it); shot noise, clipping and the unit diagonal stay shared.
        """
        psi_x = self.statevectors(x_vec)
        psi_y = psi_x if symmetric else self.statevectors(y_vec)
        if psi_x.shape[1] != psi_y.shape[1]:
            raise ValueError("x_vec and y_vec were embedded on different numbers of qubits.")

        kernel_matrix = np.abs(np.conj(psi_x) @ psi_y.T) ** 2           # |<phi(x_i)|phi(y_j)>|^2
        return kernel_matrix

    def _sample(self, kernel_matrix: np.ndarray, symmetric: bool) -> np.ndarray:
        sampled = self._rng.binomial(self.shots, kernel_matrix) / self.shots
        if symmetric:                                                   # one estimate per pair, mirrored
            upper = np.triu(sampled, k=1)
            sampled = upper + upper.T
        return sampled

    # ------------------------------------------------------------
    def _statevector(self, x: np.ndarray) -> np.ndarray:
        circuit = self.feature_map(x)
        if not isinstance(circuit, Circuit):
            raise TypeError("'feature_map' must return a Circuit, got {}.".format(type(circuit).__name__))
        _check_pure_state_circuit(circuit)

        psi = np.asarray(circuit.run(), dtype=complex).reshape(-1)
        norm = float(np.real(np.vdot(psi, psi)))
        if not np.isclose(norm, 1.0, atol=1e-8):
            raise ValueError("feature_map(x) prepared a non-normalized state (|psi|^2 = {:.6f}).".format(norm))
        return psi

    def __repr__(self) -> str:
        return "FidelityQuantumKernel(shots={}, enforce_psd={})".format(self.shots, self.enforce_psd)


# -------------------------------------------------------------------------------------------
def _check_pure_state_circuit(circuit: Circuit) -> None:
    for gate in circuit.gates:
        if isinstance(gate, (Measure, Operations, NoiseClass)):
            raise ValueError(
                "A fidelity kernel needs the pure state a unitary feature map prepares, but the circuit contains "
                "'{}' (measurement, classical control or noise). Remove it from the feature map.".format(gate.name)
            )
