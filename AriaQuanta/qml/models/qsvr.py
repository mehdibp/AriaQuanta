from typing import Any

from AriaQuanta.config import npnumpy
from AriaQuanta.qml.kernels import QuantumKernel
from AriaQuanta.qml.models.kernel_machine import SklearnSVMMachine


# -------------------------------------------------------------------------------------------
class QSVR(SklearnSVMMachine):
    """
    Quantum support vector regressor (epsilon-SVR with a quantum kernel). Same role as Qiskit
    Machine Learning's QSVR.

        qsvr = QSVR(FidelityQuantumKernel(lambda x: angle_encoding(x)), C=100.0, epsilon=0.01)
        qsvr.fit(X_train, y_train)
        qsvr.score(X_test, y_test)          # R^2

    :param kernel: A QuantumKernel.
    :param C: SVM regularization strength.
    :param epsilon: Half-width of the epsilon-insensitive tube: training errors smaller than
                    this are not penalized.
    :param svm_kwargs: Further arguments of sklearn.svm.SVR (tol, max_iter, ...).
    """

    def __init__(self, kernel: QuantumKernel, C: float = 1.0, epsilon: float = 0.1, **svm_kwargs: Any) -> None:
        if epsilon < 0:
            raise ValueError("'epsilon' must be non-negative, got {}.".format(epsilon))
        super().__init__(kernel, C, epsilon=float(epsilon), **svm_kwargs)

    # ------------------------------------------------------------
    def _build_estimator(self, svm_module):
        return svm_module.SVR(kernel='precomputed', **self.svm_params)

    def _validate_targets(self, y):
        y = npnumpy.asarray(y, dtype=float)
        if y.ndim == 2 and y.shape[1] == 1: y = y.reshape(-1)
        if y.ndim != 1: raise ValueError("'y' must be a 1-D array of real targets, got shape {}.".format(y.shape))
        if y.size == 0: raise ValueError("'y' must contain at least one target.")
        if not npnumpy.all(npnumpy.isfinite(y)): raise ValueError("'y' contains NaN or Inf values.")
        return y
