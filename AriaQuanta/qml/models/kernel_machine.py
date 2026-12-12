import json
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from AriaQuanta._utils import np
from AriaQuanta.config import npnumpy
from AriaQuanta.qml._shared import validate_X
from AriaQuanta.qml.kernels import QuantumKernel


# -------------------------------------------------------------------------------------------
# Kernel machines -- the "model" half for quantum kernels, same layering as QNN/VQC:
#
#   QuantumKernel (qml.kernels)  -- a function (x, y) -> similarity. Nothing else.
#   KernelMachine (this file)    -- a QuantumKernel + a solver that works on Gram matrices; owns
#                                   fit / predict / score / save / load. Solver-agnostic: it never imports scikit-learn.
#   SklearnSVMMachine(this file) -- a KernelMachine whose solver is scikit-learn's SVC / SVR in
#                                   'precomputed' mode. QSVC and QSVR derive from it.
#   PegasosQSVC (pegasos.py)     -- a KernelMachine with a hand-written numpy solver (no sklearn).
#
# AriaQuanta computes the Gram matrix K(X, X) with the quantum kernel and hands it to the solver;
# at prediction time it computes K(X_new, X_train). scikit-learn is an OPTIONAL dependency,
# imported lazily (a missing install is reported when a SklearnSVMMachine is constructed, not when
# AriaQuanta is imported). Replacing scikit-learn by a hand-written solver later means writing
# another KernelMachine subclass -- nothing else changes.
#
# Persistence is plain JSON (no pickle, same reasoning as qml.models.persistence): the training
# samples, the labels and the training Gram matrix are stored, and load() refits the solver from
# that stored Gram matrix -- no circuit has to be re-simulated, and the result is deterministic.
# -------------------------------------------------------------------------------------------

_FORMAT  = 'AriaQuanta.kernel_machine'
_VERSION = 1


# -------------------------------------------------------------------------------------------
def _import_svm():
    try:
        from sklearn import svm
    except ImportError as error:
        raise ImportError("QSVC/QSVR use scikit-learn's SVC/SVR; install it with 'pip install scikit-learn'.") from error
    return svm

def _to_numpy(array) -> npnumpy.ndarray:
    # scikit-learn only understands real numpy arrays; with Config.use_gpu the kernel returns cupy arrays
    return array.get() if hasattr(array, 'get') else npnumpy.asarray(array)

def validate_class_labels(y) -> "npnumpy.ndarray":
    """Class labels (ints, strings, ...) as a 1-D numpy array."""
    y = npnumpy.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1: y = y.reshape(-1)
    if y.ndim != 1: raise ValueError("'y' must be a 1-D array of class labels, got shape {}.".format(y.shape))
    if y.size == 0: raise ValueError("'y' must contain at least one label.")
    if y.dtype.kind == 'f' and not npnumpy.all(npnumpy.isfinite(y)): raise ValueError("'y' contains NaN or Inf values.")

    return y



# -------------------------------------------------------------------------------------------
class KernelMachine(ABC):
    """
    A quantum kernel plus a solver working on Gram matrices.

    :param kernel: A QuantumKernel, e.g. FidelityQuantumKernel(lambda x: zz_feature_map(x)).
    :param C: Regularization strength (inverse: smaller C = stronger regularization).
    :param svm_kwargs: Solver-specific hyperparameters, kept in self.svm_params (and compared by
                    load(strict=True)).

    Fitted attributes (RuntimeError / None before fit): X_train_, y_train_, gram_matrix_ (the
    training Gram matrix), n_features_in_.

    Subclasses implement _validate_targets, _fit_solver, _predict_from_gram and _score_from_gram.
    """

    def __init__(self, kernel: QuantumKernel, C: float=1.0, **svm_kwargs: Any) -> None:
        if not isinstance(kernel, QuantumKernel):
            raise TypeError("'kernel' must be a QuantumKernel instance, got {}.".format(type(kernel).__name__))
        if not (C > 0):
            raise ValueError("'C' must be positive, got {}.".format(C))
        self._check_solver()

        self.kernel = kernel
        self.svm_params: Dict[str, Any] = {'C': float(C), **svm_kwargs}
        self.X_train_: Optional[np.ndarray] = None
        self.y_train_: Optional[Any] = None
        self.gram_matrix_: Optional[np.ndarray] = None
        self.n_features_in_: Optional[int] = None

    # ------------------------------------------------------------
    def _check_solver(self) -> None:
        """Hook: fail at construction if the solver's dependency is missing. Nothing to check by default."""

    @abstractmethod
    def _validate_targets(self, y) -> Any:
        """Checks y and returns it as a 1-D numpy array."""
        raise NotImplementedError

    @abstractmethod
    def _fit_solver(self, gram, y) -> None:
        """Trains the solver on the training Gram matrix (numpy, shape (n, n)) and labels y."""
        raise NotImplementedError

    @abstractmethod
    def _predict_from_gram(self, test_gram):
        """Predictions from K(X_new, X_train), shape (n_samples, n_train)."""
        raise NotImplementedError

    @abstractmethod
    def _score_from_gram(self, test_gram, y) -> float:
        raise NotImplementedError

    def _after_fit(self, gram, y) -> None:
        """Hook run at the end of every fit/load, once the solver and the training data are stored."""

    # ------------------------------------------------------------
    def fit(self, X: np.ndarray, y) -> "KernelMachine":
        """
        Computes the training Gram matrix K(X, X) with the quantum kernel and fits the solver to it.
        Calling fit() again starts from scratch.
        """
        X = validate_X(X)
        y = self._validate_targets(y)
        if X.shape[0] != y.shape[0]:
            raise ValueError("'X' and 'y' must have same number of samples, got {} and {}.".format(X.shape[0], y.shape[0]))

        gram = _to_numpy(self.kernel.evaluate(X))
        self._fit_gram(X, y, gram)
        return self

    def predict(self, X: np.ndarray):
        """Class labels (classifiers) or real values (regressors), shape (n_samples,)."""
        return self._predict_from_gram(self._test_gram(X))

    def score(self, X: np.ndarray, y) -> float:
        """Accuracy (classifiers) or R^2 (regressors) of predict(X) against y."""
        y = self._validate_targets(y)
        gram = self._test_gram(X)
        if gram.shape[0] != y.shape[0]:
            raise ValueError("'X' and 'y' must have same number of samples, got {} and {}.".format(gram.shape[0], y.shape[0]))
        return float(self._score_from_gram(gram, y))

    @property
    def is_fitted(self) -> bool:
        return self.X_train_ is not None

    # ------------------------------------------------------------
    def save(self, path: str) -> None:
        """
        Writes the fitted model to a JSON file: training samples, labels and training Gram matrix
        (the solver is refitted from them by load()). Missing folders are created, an existing
        file is replaced atomically. The kernel itself is NOT stored -- load() into a machine
        built with the same kernel (same feature map and settings).
        """
        self._check_fitted()
        payload = {
            'format':      _FORMAT,
            'version':     _VERSION,
            'model':       type(self).__name__,
            'svm_params':  self.svm_params,
            'kernel':      repr(self.kernel),                  # informational only
            'n_features':  int(self.n_features_in_),
            'X_train':     self.X_train_.tolist(),
            'y_train':     self.y_train_.tolist(),
            'gram_matrix': self.gram_matrix_.tolist(),
        }
        text = json.dumps(payload, indent=2, allow_nan=False)   # serialize first: a bad value must not leave a half-written file

        path = os.fspath(path)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp_path = path + '.tmp'
        with open(tmp_path, 'w', encoding='utf-8') as f:
            f.write(text)
        os.replace(tmp_path, path)

    def load(self, path: str, strict: bool = True) -> "KernelMachine":
        """
        Restores a model written by save(): refits the solver from the stored Gram matrix.

        :param strict: True (default): the hyperparameters of this machine must equal the saved
                    ones, otherwise ValueError -- the restored model would not be the saved one.
                    False: refit with THIS machine's hyperparameters (e.g. to retry another C on the
                    same stored Gram matrix).
        """
        with open(path, 'r', encoding='utf-8') as f:
            payload = json.load(f)

        if not isinstance(payload, dict) or payload.get('format') != _FORMAT:
            raise ValueError("'{}' is not an AriaQuanta kernel-machine file.".format(path))
        if payload.get('version') != _VERSION:
            raise ValueError("Unsupported file version {!r} (this AriaQuanta reads version {}).".format(payload.get('version'), _VERSION))
        if payload.get('model') != type(self).__name__:
            raise ValueError("The file holds a {}, this is a {}.".format(payload.get('model'), type(self).__name__))
        if strict and payload.get('svm_params') != json.loads(json.dumps(self.svm_params)):
            raise ValueError("The saved hyperparameters {} differ from this machine's {} (use strict=False to refit with these).".format(
                payload.get('svm_params'), self.svm_params))

        X = validate_X(payload['X_train'])
        y = self._validate_targets(payload['y_train'])
        gram = npnumpy.asarray(payload['gram_matrix'], dtype=float)
        n = X.shape[0]
        if y.shape[0] != n or gram.shape != (n, n) or X.shape[1] != payload.get('n_features'):
            raise ValueError("'{}' is corrupted: sample, label and Gram-matrix sizes disagree.".format(path))
        if not npnumpy.all(npnumpy.isfinite(gram)):
            raise ValueError("'{}' contains NaN or Inf in its Gram matrix.".format(path))

        self._fit_gram(X, y, gram)
        return self

    # ------------------------------------------------------------
    def _fit_gram(self, X: np.ndarray, y, gram) -> None:
        self._fit_solver(gram, y)

        self.X_train_ = X
        self.y_train_ = y
        self.gram_matrix_ = gram
        self.n_features_in_ = X.shape[1]
        self._after_fit(gram, y)

    def _test_gram(self, X: np.ndarray):
        """K(X, X_train), shape (n_samples, n_train) -- what a precomputed-kernel solver expects at prediction time."""
        self._check_fitted()
        X = validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("'X' has {} features, but the model was fitted on {}.".format(X.shape[1], self.n_features_in_))
        return _to_numpy(self.kernel.evaluate(X, self.X_train_))

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("This {} is not fitted yet -- call fit() first.".format(type(self).__name__))



# -------------------------------------------------------------------------------------------
class SklearnSVMMachine(KernelMachine):
    """
    KernelMachine whose solver is a scikit-learn SVC / SVR with kernel='precomputed'. Subclasses
    only say which estimator (_build_estimator) and how targets are validated.

    Extra fitted attributes: svm_ (the fitted estimator), support_, dual_coef_, intercept_.
    """

    def __init__(self, kernel: QuantumKernel, C: float=1.0, **svm_kwargs: Any) -> None:
        super().__init__(kernel, C, **svm_kwargs)
        self.svm_ = None

    # ------------------------------------------------------------
    @abstractmethod
    def _build_estimator(self, svm_module):
        """A fresh, unfitted scikit-learn estimator with kernel='precomputed' and self.svm_params."""
        raise NotImplementedError

    def _check_solver(self) -> None:
        _import_svm()                                   # fail early, with a clear message, if scikit-learn is missing

    def _fit_solver(self, gram, y) -> None:
        estimator = self._build_estimator(_import_svm())
        estimator.fit(gram, y)
        self.svm_ = estimator

    def _predict_from_gram(self, test_gram):
        return self.svm_.predict(test_gram)

    def _score_from_gram(self, test_gram, y) -> float:
        return self.svm_.score(test_gram, y)

    # ------------------------------------------------------------
    @property
    def support_(self):
        """Indices (into the training set) of the support vectors."""
        return self._fitted_svm().support_
    @property
    def dual_coef_(self):
        return self._fitted_svm().dual_coef_
    @property
    def intercept_(self):
        return self._fitted_svm().intercept_
    def _fitted_svm(self):
        self._check_fitted()
        return self.svm_
