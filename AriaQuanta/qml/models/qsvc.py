from typing import Any, Optional

from AriaQuanta.config import npnumpy
from AriaQuanta.qml.kernels import QuantumKernel
from AriaQuanta.qml.models.kernel_machine import KernelMachine


# -------------------------------------------------------------------------------------------
class QSVC(KernelMachine):
    """
    Quantum support vector classifier: a support-vector classifier whose kernel is a quantum
    kernel (Havlicek et al., Nature 2019). Same role as Qiskit Machine Learning's QSVC.

        qsvc = QSVC(FidelityQuantumKernel(lambda x: zz_feature_map(x, reps=2)), C=10.0)
        qsvc.fit(X_train, y_train)
        qsvc.score(X_test, y_test)

    Labels can be anything scikit-learn accepts (ints, strings, ...); more than two classes are
    handled one-vs-one by the solver.

    :param kernel: A QuantumKernel.
    :param C: SVM regularization strength.
    :param class_weight: None, 'balanced', or {label: weight}.
    :param probability: If True, fit() also calibrates class probabilities (Platt scaling, an
                    internal 5-fold cross-validation -- noticeably slower to train), enabling predict_proba().
    :param random_state: Seeds the probability calibration. Only matters with probability=True.
    :param svm_kwargs: Further arguments of sklearn.svm.SVC (tol, max_iter, decision_function_shape, ...).
    """

    def __init__(self, kernel: QuantumKernel, C: float=1.0, class_weight: Optional[Any]=None,
                 probability: bool=False, random_state: Optional[int]=None, **svm_kwargs: Any) -> None:
        super().__init__(kernel, C, class_weight=class_weight, probability=probability,
                         random_state=random_state, **svm_kwargs)

    # ------------------------------------------------------------
    def decision_function(self, X):
        """Signed distance to the separating hyperplane (binary: shape (n_samples,)), larger = more confident."""
        return self._fitted_svm().decision_function(self._test_gram(X))

    def predict_proba(self, X):
        """Class probabilities, shape (n_samples, n_classes), columns ordered as classes_. Needs probability=True."""
        if not self.svm_params.get('probability'):
            raise ValueError("predict_proba() needs QSVC(..., probability=True) -- the calibration is done during fit().")
        return self._fitted_svm().predict_proba(self._test_gram(X))

    # ------------------------------------------------------------
    @property
    def classes_(self):
        return self._fitted_svm().classes_
    @property
    def n_support_(self):
        """Number of support vectors per class."""
        return self._fitted_svm().n_support_

    # ------------------------------------------------------------
    def _build_estimator(self, svm_module):
        return svm_module.SVC(kernel='precomputed', **self.svm_params)

    def _validate_targets(self, y):
        y = npnumpy.asarray(y)
        if y.ndim == 2 and y.shape[1] == 1: y = y.reshape(-1)
        if y.ndim != 1: raise ValueError("'y' must be a 1-D array of class labels, got shape {}.".format(y.shape))
        if y.size == 0: raise ValueError("'y' must contain at least one label.")
        if y.dtype.kind == 'f' and not npnumpy.all(npnumpy.isfinite(y)): raise ValueError("'y' contains NaN or Inf values.")
        return y

    def fit(self, X, y) -> "QSVC":
        y = self._validate_targets(y)
        if npnumpy.unique(y).size < 2:
            raise ValueError("'y' must contain at least 2 different classes, got only {!r}.".format(y[0]))
        return super().fit(X, y)
