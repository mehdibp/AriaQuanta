from typing import Optional

from AriaQuanta.config import npnumpy
from AriaQuanta.qml.kernels import QuantumKernel
from AriaQuanta.qml.models.kernel_machine import KernelMachine, validate_class_labels


# -------------------------------------------------------------------------------------------
class PegasosQSVC(KernelMachine):
    """
    Binary quantum support vector classifier trained with kernelized Pegasos (Shalev-Shwartz,
    Singer, Srebro & Cotter, "Pegasos: primal estimated sub-gradient solver for SVM", 2011) --
    the same role as Qiskit Machine Learning's PegasosQSVC. Pure numpy: no scikit-learn needed.

    Pegasos minimizes  lambda/2 * ||w||^2 + (1/m) * sum_i hinge_i  by stochastic sub-gradient
    descent. In its kernel form only a vector of integer counts alpha (how often each training
    sample violated the margin) is stored, and one step costs a single row of the Gram matrix:

        step t = 1..num_steps:  pick i at random;
                                if y_i * (1 / (lambda t)) * sum_j alpha_j y_j K(i, j) < 1:  alpha_i += 1
        decision(x) = (1 / (lambda T)) * sum_j alpha_j y_j K(x_j, x),    T = num_steps

    Unlike QSVC (which solves the SVM exactly) this is a stochastic approximation: cheaper and
    dependency-free, but the result depends on num_steps and random_state. There is no bias
    term (as in the paper's kernel version).

    C has the same meaning as in QSVC: lambda = 1 / (C * m) with m the number of training samples
    (an SVM with sum-of-hinge weight C is the Pegasos objective with exactly this lambda).

    Exactly two classes, with arbitrary labels: classes_[1] is the "positive" class.

    :param kernel: A QuantumKernel.
    :param C: Regularization strength, as in QSVC.
    :param num_steps: Number of Pegasos iterations T.
    :param random_state: Seeds the random choice of the sample in every step.

    Fitted attributes: classes_, alphas_ (violation counts), coef_ (decision(x) = sum_j coef_[j] K(x_j, x)),
    support_ (indices with alpha > 0).
    """

    def __init__(self, kernel: QuantumKernel, C: float=1.0, num_steps: int=1000, random_state: Optional[int]=None) -> None:
        if not isinstance(num_steps, int) or isinstance(num_steps, bool):
            raise TypeError("'num_steps' must be an int, got {}.".format(type(num_steps).__name__))
        if num_steps < 1:
            raise ValueError("'num_steps' must be at least 1, got {}.".format(num_steps))
        
        super().__init__(kernel, C, num_steps=num_steps, random_state=random_state)
        self._classes = None
        self._alphas  = None
        self._coef    = None

    # ------------------------------------------------------------
    def decision_function(self, X):
        """Signed margin-like score, shape (n_samples,): > 0 means classes_[1]."""
        return self._decision_from_gram(self._test_gram(X))

    @property
    def classes_(self):
        self._check_fitted()
        return self._classes

    @property
    def alphas_(self):
        self._check_fitted()
        return self._alphas

    @property
    def coef_(self):
        self._check_fitted()
        return self._coef

    @property
    def support_(self):
        self._check_fitted()
        return npnumpy.flatnonzero(self._alphas > 0)

    # ------------------------------------------------------------
    def _validate_targets(self, y):
        return validate_class_labels(y)

    def _fit_solver(self, gram, y) -> None:
        classes = npnumpy.unique(y)
        if classes.size != 2:
            raise ValueError("PegasosQSVC is a binary classifier: 'y' must contain exactly 2 classes, got {}. "
                             "Use QSVC for more classes.".format(classes.size))
        labels = npnumpy.where(y == classes[1], 1.0, -1.0)
        m = labels.size
        num_steps = self.svm_params['num_steps']
        regularization = 1.0 / (self.svm_params['C'] * m)                  # lambda

        rng = npnumpy.random.default_rng(self.svm_params['random_state'])
        alphas = npnumpy.zeros(m)
        for t in range(1, num_steps + 1):
            i = int(rng.integers(m))
            margin = labels[i] * (gram[i] @ (alphas * labels)) / (regularization * t)
            if margin < 1.0:
                alphas[i] += 1.0

        self._classes = classes
        self._alphas = alphas
        self._coef = alphas * labels / (regularization * num_steps)

    def _decision_from_gram(self, test_gram):
        return test_gram @ self._coef

    def _predict_from_gram(self, test_gram):
        return self._classes[(self._decision_from_gram(test_gram) > 0).astype(int)]

    def _score_from_gram(self, test_gram, y) -> float:
        return float(npnumpy.mean(self._predict_from_gram(test_gram) == y))
