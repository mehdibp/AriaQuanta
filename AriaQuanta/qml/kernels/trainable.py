from typing import List, Optional, Tuple, Union

from AriaQuanta._utils import np
from AriaQuanta.aqc.ansatz import Ansatz
from AriaQuanta.qml._shared import validate_X
from AriaQuanta.qml.gradients.state_derivative import state_derivatives
from AriaQuanta.qml.kernels.fidelity import FidelityQuantumKernel


# -------------------------------------------------------------------------------------------
# Trainable fidelity kernel -- Qiskit Machine Learning's TrainableFidelityQuantumKernel.
#
# A fixed feature map (zz_feature_map, ...) cannot adapt to the data. A trainable one carries
# weights theta, k_theta(x, y) = |<phi_theta(y)|phi_theta(x)>|^2, and the weights are tuned so the
# kernel suits the labels (qml.models.KernelTrainer, with a loss from qml.training.kernel_loss).
#
# Qiskit builds such a map from a circuit with two kinds of Parameters (features and training
# parameters). AriaQuanta already has exactly that split in the Ansatz: `input_names` (data,
# bound per sample with set_input_values) and `params_names` (trainable weights). So the model
# here is simply an Ansatz that has both -- DataReUploadingAnsatz, or any custom one.
#
# IMPORTANT -- where the weights must sit. For a fidelity kernel a trainable block V(theta)
# applied AFTER the whole data encoding cancels out:
#     <0|U(y)^dagger V^dagger V U(x)|0> = <0|U(y)^dagger U(x)|0>
# so the kernel would not depend on theta at all (and training would do nothing). The weights
# must come before or between data gates: DataReUploadingAnsatz with reps >= 1 does that (its
# first trainable layer is followed by another data upload); with reps = 0 it does not.
# -------------------------------------------------------------------------------------------


class TrainableFidelityQuantumKernel(FidelityQuantumKernel):
    """
    k_theta(x, y) = |<phi_theta(y)|phi_theta(x)>|^2 with |phi_theta(x)> = ansatz(x; theta)|0...0>.

    Everything FidelityQuantumKernel does (evaluate, shots, PSD handling, callable use with the
    models) works unchanged on the current weights; this class adds the weights themselves and
    the EXACT derivative of the Gram matrix with respect to them.

    :param ansatz: An Ansatz with BOTH input parameters (ansatz.input_names, the data) and trainable
                    parameters (ansatz.params_names), e.g. DataReUploadingAnsatz(n_features=4, reps=2).
                    Its weights are owned by the kernel from now on: evaluate() and training rebind them.
                    For exact gradients its trainable gates must be RX/RY/RZ/RXX/RYY/RZZ.
    :param initial_params: Starting weights. Default: uniform in [-pi, pi) (seeded by random_state).
    :param shots: See FidelityQuantumKernel (affects evaluate(); gradients are always exact).
    :param enforce_psd: See QuantumKernel.
    :param random_state: Seeds the default initial weights and the shot noise.
    """

    def __init__(self, ansatz: Ansatz, initial_params: Optional[Union[List[float], np.ndarray]] = None,
                 shots: Optional[int] = None, enforce_psd: bool = True, random_state: Optional[int] = None) -> None:
        if not isinstance(ansatz, Ansatz):
            raise TypeError("'ansatz' must be an Ansatz instance, got {}.".format(type(ansatz).__name__))
        if not ansatz.input_names:
            raise ValueError("A trainable kernel needs an ansatz that carries the data through input parameters "
                             "(ansatz.input_names, e.g. DataReUploadingAnsatz); this one has none, so every sample would give the same state.")

        def feature_map(x: np.ndarray) -> Ansatz:
            ansatz.set_input_values(x)                       # the sample, bound into the (single, shared) circuit
            return ansatz

        shot_seed, init_seed = np.random.SeedSequence(random_state).spawn(2)
        super().__init__(feature_map, shots=shots, enforce_psd=enforce_psd, random_state=shot_seed)
        self.ansatz = ansatz

        if initial_params is None:
            initial_params = np.random.default_rng(init_seed).uniform(-np.pi, np.pi, size=len(ansatz.params_names))
        self.set_params_values(initial_params)

    # ------------------------------------------------------------
    @property
    def params_names(self) -> List[str]:
        return self.ansatz.params_names

    @property
    def params_values(self) -> np.ndarray:
        return np.array(self.ansatz.params_values, dtype=float)

    @property
    def num_of_params(self) -> int:
        return len(self.ansatz.params_names)

    def set_params_values(self, params_values: Union[List[float], np.ndarray]) -> None:
        self.ansatz.set_params_values(params_values)

    # ------------------------------------------------------------
    def evaluate_with_gradient(self, x_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        The exact training Gram matrix K(X, X) and its derivative with respect to every weight.

        With |psi_j> the state of sample j, o_jk = <psi_j|psi_k> and k_jk = |o_jk|^2:

            d_i k_jk = 2 Re( conj(o_jk) * ( <d_i psi_j|psi_k> + <psi_j|d_i psi_k> ) )

        with |d_i psi_j> from qml.gradients.state_derivatives. Cost: 2 circuit runs per
        parametrized gate (plus one) per sample, then O(P N^2 2^n) for the products -- statevector
        based, exact (no shot noise), simulator-only. (The simultaneous +-pi/2 parameter-shift rule is NOT
        exact here: each weight appears in both U(x) and U(y)^dagger of every entry.)

        :param x_vec: Samples, shape (N, n_features).
        :return: (K, dK): K of shape (N, N), dK of shape (P, N, N) with dK[i] = dK/dtheta_i.
        """
        x_vec = validate_X(x_vec)
        states, derivatives = [], []
        for x in x_vec:
            self.ansatz.set_input_values(x)
            psi, d_psi = state_derivatives(self.ansatz, lambda a: a.run())
            states.append(psi)
            derivatives.append(d_psi)
        psi = np.stack(states)                                            # (N, 2^n)
        d_psi = np.stack(derivatives)                                     # (N, P, 2^n)

        overlap = np.conj(psi) @ psi.T                                    # o_jk = <psi_j|psi_k>
        d_overlap = (np.einsum('jpd,kd->pjk', np.conj(d_psi), psi)        # <d_p psi_j|psi_k>
                     + np.einsum('jd,kpd->pjk', np.conj(psi), d_psi))     # <psi_j|d_p psi_k>

        kernel_matrix = np.clip(np.abs(overlap) ** 2, 0.0, 1.0)
        np.fill_diagonal(kernel_matrix, 1.0)
        gradient = 2.0 * np.real(np.conj(overlap)[None, :, :] * d_overlap)
        return kernel_matrix, gradient

    def __repr__(self) -> str:
        return "TrainableFidelityQuantumKernel(num_of_params={}, shots={})".format(self.num_of_params, self.shots)
