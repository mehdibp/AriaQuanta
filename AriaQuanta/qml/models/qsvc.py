from typing import Any, Optional

from scipy.optimize import minimize
from scipy.special import expit

from AriaQuanta.config import npnumpy
from AriaQuanta.qml.kernels import QuantumKernel
from AriaQuanta.qml.models.kernel_machine import SklearnSVMMachine, validate_class_labels, _import_svm


# hyperparameters that belong to QSVC itself (probability calibration) and are never handed to sklearn's SVC.
# In particular `probability` is NOT forwarded: scikit-learn deprecated SVC(probability=...) in 1.9, and its
# suggested replacement (CalibratedClassifierCV) does not work on precomputed kernels as far as I know,
# so the calibration is done here (see _calibrate).
_OWN_PARAMS = ('probability', 'calibration_folds', 'random_state')



# -------------------------------------------------------------------------------------------
class QSVC(SklearnSVMMachine):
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
    :param probability: If True, fit() also calibrates class probabilities (Platt scaling on
                    out-of-fold decision values: calibration_folds extra SVM fits on the stored
                    Gram matrix -- no extra circuit runs), enabling predict_proba(). One sigmoid
                    for two classes; one-vs-rest sigmoids, normalized to sum to 1, for more.
    :param calibration_folds: Cross-validation folds of that calibration (stratified; capped by
                    the size of the smallest class).
    :param random_state: Seeds the calibration folds. Only matters with probability=True.
    :param svm_kwargs: Further arguments of sklearn.svm.SVC (tol, max_iter, ...).
    """

    def __init__(self, kernel: QuantumKernel, C: float=1.0, class_weight: Optional[Any]=None,
                 probability: bool=False, calibration_folds: int=5, random_state: Optional[int]=None, **svm_kwargs: Any) -> None:

        if not isinstance(calibration_folds, int) or isinstance(calibration_folds, bool) or calibration_folds < 2:
            raise ValueError("'calibration_folds' must be an int >= 2, got {!r}.".format(calibration_folds))
        if probability and svm_kwargs.get('decision_function_shape', 'ovr') != 'ovr':
            raise ValueError("probability=True calibrates the one-vs-rest decision values; decision_function_shape must stay 'ovr'.")
        super().__init__(kernel, C, class_weight=class_weight, probability=bool(probability),
                         calibration_folds=calibration_folds, random_state=random_state, **svm_kwargs)
        self._platt_ = None

    # ------------------------------------------------------------
    def decision_function(self, X):
        """Signed distance to the separating hyperplane (binary: shape (n_samples,)), larger = more confident."""
        return self._fitted_svm().decision_function(self._test_gram(X))

    def predict_proba(self, X):
        """Calibrated class probabilities, shape (n_samples, n_classes), columns ordered as classes_. Needs probability=True."""
        if not self.svm_params['probability']:
            raise ValueError("predict_proba() needs QSVC(..., probability=True) -- the calibration is done during fit().")
        scores = npnumpy.asarray(self.decision_function(X), dtype=float)
        if self.classes_.size == 2:
            p = _platt_probability(scores, self._platt_[0])
            return npnumpy.column_stack([1.0 - p, p])
        probabilities = npnumpy.column_stack([_platt_probability(scores[:, k], self._platt_[k]) for k in range(scores.shape[1])])
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    @property
    def classes_(self):
        return self._fitted_svm().classes_
    @property
    def n_support_(self):
        """Number of support vectors per class."""
        return self._fitted_svm().n_support_

    # ------------------------------------------------------------
    def _build_estimator(self, svm_module):
        params = {k: v for k, v in self.svm_params.items() if k not in _OWN_PARAMS}
        return svm_module.SVC(kernel='precomputed', **params)

    def _validate_targets(self, y):
        return validate_class_labels(y)

    def fit(self, X, y) -> "QSVC":
        y = self._validate_targets(y)
        if npnumpy.unique(y).size < 2:
            raise ValueError("'y' must contain at least 2 different classes, got only {!r}.".format(y[0]))
        return super().fit(X, y)

    # ------------------------------------------------------------
    def _after_fit(self, gram, y) -> None:
        self._platt_ = self._calibrate(gram, y) if self.svm_params['probability'] else None

    def _calibrate(self, gram, y):
        """Sigmoid (A, B) per calibrated column, fitted on out-of-fold decision values. Shape (1 or K, 2)."""
        classes = self.svm_.classes_
        counts = [int(npnumpy.sum(y == c)) for c in classes]
        if min(counts) < 2:
            raise ValueError("probability=True needs at least 2 samples of every class to calibrate, got class counts {}.".format(counts))
        folds = min(self.svm_params['calibration_folds'], min(counts))

        rng = npnumpy.random.default_rng(self.svm_params['random_state'])
        fold_of = npnumpy.empty(y.shape[0], dtype=int)
        for c in classes:                                   # stratified: every class is spread over all folds
            idx = npnumpy.flatnonzero(y == c)
            rng.shuffle(idx)
            fold_of[idx] = npnumpy.arange(idx.size) % folds

        svm_module = _import_svm()
        scores = None
        for fold in range(folds):
            validation = npnumpy.flatnonzero(fold_of == fold)
            training = npnumpy.flatnonzero(fold_of != fold)
            estimator = self._build_estimator(svm_module)
            estimator.fit(gram[npnumpy.ix_(training, training)], y[training])
            fold_scores = npnumpy.asarray(estimator.decision_function(gram[npnumpy.ix_(validation, training)]), dtype=float)
            if scores is None:
                scores = npnumpy.zeros((y.shape[0],) + fold_scores.shape[1:])
            scores[validation] = fold_scores

        if classes.size == 2:                               # positive class = classes_[1], as in decision_function
            return npnumpy.array([_fit_platt(scores, y == classes[1])])
        return npnumpy.array([_fit_platt(scores[:, k], y == classes[k]) for k in range(classes.size)])



# -------------------------------------------------------------------------------------------
def _fit_platt(scores, positive):
    """
    Platt scaling: P(positive | f) = 1 / (1 + exp(A f + B)), (A, B) by minimizing the negative
    log-likelihood with Platt's smoothed targets (Lin, Lin & Weng 2007), which keeps A, B finite
    even when the scores separate the classes perfectly.
    """
    scores = npnumpy.asarray(scores, dtype=float)
    positive = npnumpy.asarray(positive, dtype=bool)
    n_pos = float(positive.sum())
    n_neg = float(positive.size - n_pos)
    target = npnumpy.where(positive, (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0))

    def objective(ab):
        z = ab[0] * scores + ab[1]
        value = npnumpy.sum(target * npnumpy.logaddexp(0.0, z) + (1.0 - target) * npnumpy.logaddexp(0.0, -z))
        dz = expit(z) - (1.0 - target)
        return value, npnumpy.array([npnumpy.sum(dz * scores), npnumpy.sum(dz)])

    start = npnumpy.array([0.0, npnumpy.log((n_neg + 1.0) / (n_pos + 1.0))])
    return minimize(objective, start, jac=True, method='L-BFGS-B').x

def _platt_probability(scores, ab):
    return expit(-(ab[0] * scores + ab[1]))
