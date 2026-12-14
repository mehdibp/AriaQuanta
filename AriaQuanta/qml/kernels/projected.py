import math
from typing import Callable, Optional

from AriaQuanta._utils import np
from AriaQuanta.aqc.circuit import Circuit
from AriaQuanta.qml.kernels.base import QuantumKernel
from AriaQuanta.qml.kernels.fidelity import FidelityQuantumKernel


# -------------------------------------------------------------------------------------------
# Projected quantum kernel (Huang, Broughton, Mohseni, Babbush, Boixo, Neven & McClean, "Power of
# data in quantum machine learning", Nature Communications 12, 2631 (2021)):
#
#     k(x, y) = exp( -gamma * sum_k || rho_k(x) - rho_k(y) ||_F^2 )
#
# with rho_k(x) the reduced density matrix of qubit k of the feature-map state |phi(x)>. The
# fidelity kernel compares the two states in the full 2^n-dimensional Hilbert space, where
# distinct states tend to be almost orthogonal as n grows (the kernel concentrates around a
# constant and the Gram matrix becomes nearly the identity); the projected kernel first projects
# each state down to n small one-qubit marginals and compares those with an ordinary Gaussian
# kernel, which was designed to avoid that. How much it helps depends on the feature map and the
# data -- see the paper -- which is exactly what the planned kernel diagnostics will measure.
#
# Because rho = (I + r.sigma) / 2 for a qubit with Bloch vector r, || rho - rho' ||_F^2 = |r - r'|^2 / 2,
# so the kernel is a plain Gaussian (RBF) kernel on the vector of all single-qubit Pauli
# expectation values R(x) = (<X_k>, <Y_k>, <Z_k>)_{k = 0..n-1}:
#
#     k(x, y) = exp( -(gamma / 2) * || R(x) - R(y) ||^2 )
#
# That is what is computed here -- from the statevector, O(n 2^n) per sample (no 2^n x 2^n matrix),
# and one feature-map run per sample like FidelityQuantumKernel. A Gaussian kernel on fixed features
# is positive semi-definite by construction.
# -------------------------------------------------------------------------------------------


class ProjectedQuantumKernel(QuantumKernel):
    """
    k(x, y) = exp(-gamma * sum_k ||rho_k(x) - rho_k(y)||_F^2), rho_k = reduced state of qubit k of feature_map(.).

    :param feature_map: Callable(x) -> Circuit, e.g. `lambda x: zz_feature_map(x, reps=2)`. Must be
                    a unitary circuit (no Measure, classical control or noise), as for FidelityQuantumKernel.
    :param gamma: Bandwidth, in the convention of the paper's Eq. (9) (Frobenius norms of the reduced density
                    matrices): large gamma = narrow kernel = the Gram matrix approaches the identity; small gamma = it
                    approaches all ones. It is the main hyperparameter -- tune it (cross-validation), or start from
                    suggest_gamma(X_train). Note the paper's numerical-study appendix (Eq. L6) writes the same kernel
                    with the squared differences of the Pauli expectation values, i.e. a bandwidth of gamma / 2 in
                    this convention.
    :param shots: None (default) for exact expectation values. An int simulates measuring every
                    <X_k>, <Y_k>, <Z_k> with that many shots (three measurement bases per sample, each
                    estimate a binomial sample); the noisy features then go through the same Gaussian
                    formula. Unlike the fidelity kernel the Gram matrix stays positive semi-definite, but
                    every evaluate() call re-estimates the features of ALL samples it is given with
                    fresh noise (the training samples too, when predicting).
    :param enforce_psd: See QuantumKernel (already satisfied up to rounding here).
    :param random_state: Seeds the shot-noise sampling.
    """

    def __init__(self, feature_map: Callable[[np.ndarray], Circuit], gamma: float = 1.0, shots: Optional[int] = None,
                 enforce_psd: bool = True, random_state: Optional[int] = None) -> None:
        super().__init__(feature_map, enforce_psd=enforce_psd)

        if isinstance(gamma, bool) or not isinstance(gamma, (int, float, np.floating, np.integer)):
            raise TypeError("'gamma' must be a number, got {}.".format(type(gamma).__name__))
        if not (math.isfinite(gamma) and gamma > 0):
            raise ValueError("'gamma' must be positive and finite, got {}.".format(gamma))
        if shots is not None:
            if not isinstance(shots, int) or isinstance(shots, bool):
                raise TypeError("'shots' must be an int or None, got {}.".format(type(shots).__name__))
            if shots < 1:
                raise ValueError("'shots' must be at least 1, got {}.".format(shots))

        self.gamma = float(gamma)
        self.shots = shots
        self._rng = np.random.default_rng(random_state)
        # runs the feature map on every sample and validates the circuit (unitary, normalized state)
        self._state_source = FidelityQuantumKernel(feature_map)

    # ------------------------------------------------------------
    def projected_features(self, x_vec: np.ndarray) -> np.ndarray:
        """
        The vector R(x) = (<X_0>, <Y_0>, <Z_0>, <X_1>, ...) of every sample, shape (n_samples, 3 * n_qubits) --
        the features the Gaussian kernel is taken on (exact, or shot-noisy when shots is set).
        """
        vectors = bloch_vectors(self._state_source.statevectors(x_vec))
        if self.shots is not None:
            vectors = self._estimate(vectors)
        return vectors.reshape(vectors.shape[0], -1)

    def suggest_gamma(self, x_vec: np.ndarray) -> float:
        """
        A data-driven starting value, the analogue of scikit-learn's gamma='scale': 2 / (d * Var(R)) with
        d = 3 * n_qubits and Var(R) the variance over all projected features of x_vec -- i.e. the RBF bandwidth
        1 / (d * Var) converted to this class's convention (gamma_here = 2 * gamma_rbf). Falls back to 1.0 if
        the features have no variance. A starting point for tuning, not an optimum.
        """
        features = self.projected_features(x_vec)
        variance = float(np.var(features))
        if variance <= 0.0:
            return 1.0
        return 2.0 / (features.shape[1] * variance)

    # ------------------------------------------------------------
    def _evaluate(self, x_vec: np.ndarray, y_vec: np.ndarray, symmetric: bool) -> np.ndarray:
        features_x = self.projected_features(x_vec)
        features_y = features_x if symmetric else self.projected_features(y_vec)

        squared_distance = (np.sum(features_x ** 2, axis=1)[:, None] + np.sum(features_y ** 2, axis=1)[None, :]
                            - 2.0 * features_x @ features_y.T)
        kernel_matrix = np.exp(-0.5 * self.gamma * np.maximum(squared_distance, 0.0))      # ||R - R'||^2 = 2 * sum_k ||rho_k - rho_k'||_F^2
        if symmetric:
            np.fill_diagonal(kernel_matrix, 1.0)
        return kernel_matrix

    def _estimate(self, vectors: np.ndarray) -> np.ndarray:
        # a Pauli measurement returns +-1 with P(+1) = (1 + <P>) / 2 -> the estimate is 2 * (frequency of +1) - 1
        p_plus = np.clip((1.0 + vectors) / 2.0, 0.0, 1.0)
        return 2.0 * self._rng.binomial(self.shots, p_plus) / self.shots - 1.0

    def __repr__(self) -> str:
        return "ProjectedQuantumKernel(gamma={}, shots={}, enforce_psd={})".format(self.gamma, self.shots, self.enforce_psd)


# -------------------------------------------------------------------------------------------
def bloch_vectors(statevectors: np.ndarray) -> np.ndarray:
    """
    Bloch vector (<X>, <Y>, <Z>) of every qubit of every state, from the reduced density matrices:
    rho = (I + x X + y Y + z Z) / 2, so x = 2 Re rho_01, y = -2 Im rho_01, z = rho_00 - rho_11.
    A qubit entangled with the rest has a Bloch vector shorter than 1 (a Bell pair: all zeros).

    :param statevectors: Shape (n_samples, 2**n); qubit 0 is the most significant bit, as everywhere in AriaQuanta.
    :return: Real array of shape (n_samples, n, 3). Costs O(n_samples * n * 2**n) -- no 2**n x 2**n matrix is formed.
    """
    states = np.asarray(statevectors, dtype=complex)
    if states.ndim != 2:
        raise ValueError("'statevectors' must be 2-D (n_samples, 2**n), got shape {}.".format(states.shape))
    n_samples, dim = states.shape
    n_qubits = int(round(math.log2(dim)))
    if dim < 2 or 2 ** n_qubits != dim:
        raise ValueError("The statevector length must be a power of two (at least 2), got {}.".format(dim))

    tensor = states.reshape((n_samples,) + (2,) * n_qubits)
    vectors = np.empty((n_samples, n_qubits, 3))
    for k in range(n_qubits):
        qubit_k_first = np.moveaxis(tensor, k + 1, 1).reshape(n_samples, 2, -1)         # (n_samples, 2, 2**(n-1))
        rho = np.einsum('nai,nbi->nab', qubit_k_first, np.conj(qubit_k_first))           # reduced state of qubit k
        vectors[:, k, 0] = 2.0 * np.real(rho[:, 0, 1])
        vectors[:, k, 1] = -2.0 * np.imag(rho[:, 0, 1])
        vectors[:, k, 2] = np.real(rho[:, 0, 0] - rho[:, 1, 1])
    return vectors
