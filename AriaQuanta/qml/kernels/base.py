from abc import ABC, abstractmethod
from typing import Callable, Optional

from AriaQuanta._utils import np
from AriaQuanta.aqc.circuit import Circuit
from AriaQuanta.qml._shared import validate_X


# -------------------------------------------------------------------------------------------
# Quantum kernels for AriaQuanta.qml -- the counterpart of Qiskit Machine Learning's BaseKernel.
#
# A quantum kernel turns a feature map (any Callable(x) -> Circuit, exactly the same contract
# QNN/VQC already use, so every function in qml.encoding / qml.feature_map plugs in as is) into
# a similarity measure k(x, y) between two classical samples. A kernel knows nothing about SVMs,
# losses or optimizers -- the models that consume a Gram matrix (QSVC, QSVR, ...) live in
# qml.models, one level up:
#
#   models (QSVC, QSVR, ...)  -->  kernels  -->  feature_map/encoding  -->  aqc
#
# A kernel instance is also callable as kernel(X, Y), so it can be handed directly to any library
# that accepts a callable kernel (e.g. sklearn's SVC(kernel=...)).
# -------------------------------------------------------------------------------------------


class QuantumKernel(ABC):
    """
    Base class of every quantum kernel. Subclasses implement _evaluate(); evaluate() handles
    input validation, the symmetric (training) case and the optional PSD projection.

    :param feature_map: Callable(x) -> Circuit embedding ONE classical sample x, e.g.
                    `lambda x: zz_feature_map(x, reps=2)`.
    :param enforce_psd: If True, a symmetric Gram matrix (evaluate(X) with no Y) that came out
                    with negative eigenvalues (shot noise) is projected onto the closest
                    positive semi-definite matrix, as SVM solvers require. An exact kernel is
                    already PSD and is returned unchanged.
    """

    def __init__(self, feature_map: Callable[[np.ndarray], Circuit], enforce_psd: bool=True) -> None:
        if not callable(feature_map):
            raise TypeError("'feature_map' must be callable (x -> Circuit), got {}.".format(type(feature_map).__name__))
        self.feature_map = feature_map
        self.enforce_psd = bool(enforce_psd)

    # ------------------------------------------------------------
    def evaluate(self, x_vec: np.ndarray, y_vec: Optional[np.ndarray]=None) -> np.ndarray:
        """
        Kernel matrix K[i, j] = k(x_vec[i], y_vec[j]).

        :param x_vec: Samples, shape (n_x, n_features).
        :param y_vec: Samples, shape (n_y, n_features). 
                      None means y_vec = x_vec (symmetric training Gram matrix), which is cheaper and gets the PSD treatment
        :return: Array of shape (n_x, n_y).
        """
        x_vec = validate_X(x_vec)
        symmetric = y_vec is None
        if symmetric:
            y_vec = x_vec
        else:
            y_vec = validate_X(y_vec)
            if y_vec.shape[1] != x_vec.shape[1]:
                raise ValueError("'x_vec' and 'y_vec' must have the same number of features, got {} and {}."
                                 .format(x_vec.shape[1], y_vec.shape[1]))

        kernel_matrix = self._evaluate(x_vec, y_vec, symmetric)
        if symmetric and self.enforce_psd:
            kernel_matrix = make_psd(kernel_matrix)
        return kernel_matrix

    def __call__(self, x_vec: np.ndarray, y_vec: Optional[np.ndarray] = None) -> np.ndarray:
        return self.evaluate(x_vec, y_vec)

    # ------------------------------------------------------------
    @abstractmethod
    def _evaluate(self, x_vec: np.ndarray, y_vec: np.ndarray, symmetric: bool) -> np.ndarray:
        """Kernel matrix for already-validated inputs. symmetric=True means y_vec is x_vec."""
        raise NotImplementedError


# -------------------------------------------------------------------------------------------
def make_psd(kernel_matrix: np.ndarray, tol: float=1e-12) -> np.ndarray:
    """
    Closest (Frobenius-norm) positive semi-definite matrix to a symmetric kernel matrix:
    negative eigenvalues are clipped to zero. Returned unchanged when it is already PSD
    (smallest eigenvalue >= -tol), so exact kernels are never perturbed.
    """
    kernel_matrix = 0.5 * (kernel_matrix + kernel_matrix.T)
    eigenvalues, eigenvectors = np.linalg.eigh(kernel_matrix)
    if eigenvalues.min() >= -tol:
        return kernel_matrix
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    return (eigenvectors * eigenvalues) @ eigenvectors.T
