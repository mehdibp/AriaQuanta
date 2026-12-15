from typing import Dict, List, Optional, Union

from AriaQuanta._utils import np
from AriaQuanta.qml._shared import validate_X
from AriaQuanta.qml.gradients.spsa import spsa_gradient, spsa_perturbation_schedule
from AriaQuanta.qml.kernels.trainable import TrainableFidelityQuantumKernel
from AriaQuanta.qml.models.kernel_machine import _to_numpy, validate_class_labels
from AriaQuanta.qml.models.persistence import save_params, load_params, read_params
from AriaQuanta.qml.training.kernel_loss import KernelLoss, get_kernel_loss
from AriaQuanta.qml.training.optimizer import Optimizer, Adam, get_optimizer


# -------------------------------------------------------------------------------------------
# Kernel training -- Qiskit Machine Learning's QuantumKernelTrainer.
#
# It ties together the same kind of pieces VQC does, with a kernel in place of a model:
#
#   kernel      -- a TrainableFidelityQuantumKernel (its weights are what is trained)
#   loss        -- a KernelLoss of the Gram matrix and the labels (default: kernel-target alignment)
#   optimizer   -- any qml.training Optimizer, stepped with the gradient below
#   gradient    -- 'exact': dL/dtheta_i = sum_jk dL/dK_jk * dK_jk/dtheta_i, with the exact Gram
#                          derivative of the kernel (statevector based) and the analytic dL/dK;
#                  'spsa': noisy 2-evaluations-per-step estimate of the gradient of the loss, which
#                          needs nothing but loss values -- usable with any gates, with shot noise,
#                          and the only choice that carries over to a QPU.
#
# After fit() the kernel itself holds the trained weights: hand it straight to QSVC / QSVR /
# PegasosQSVC. No SVM is trained here -- the point of an alignment loss is that it is solver-free.
# -------------------------------------------------------------------------------------------

_GRADIENT_METHODS = ('exact', 'spsa')


class KernelTrainer:
    """
    Trains the weights of a TrainableFidelityQuantumKernel so that its Gram matrix agrees with the labels.

        kernel = TrainableFidelityQuantumKernel(DataReUploadingAnsatz(n_features=4, reps=2), random_state=0)
        trainer = KernelTrainer(kernel, optimizer=Adam(learning_rate=0.1))
        trainer.fit(X_train, y_train, epochs=30, batch_size=16)
        QSVC(kernel).fit(X_train, y_train)          # the kernel now carries the trained weights

    :param kernel: The kernel to train (modified in place).
    :param loss: A KernelLoss instance or the name of a registered one ('target_alignment'). Configure
                    one by passing an instance, e.g. KernelTargetAlignment(centered=True).
    :param optimizer: An Optimizer instance or registered name. Default Adam(learning_rate=0.1).
    :param gradient_method: 'exact' (default) or 'spsa' -- see the module notes. 'exact' needs trainable gates
                    among RX/RY/RZ/RXX/RYY/RZZ and uses exact kernel values even if the kernel has shots.
    :param spsa_c: Starting perturbation size of SPSA; it decays as c / (k + 1) ** spsa_gamma over the
                    optimizer steps taken so far (also across fit() calls). Only used by 'spsa'.
    :param spsa_gamma: Decay exponent (Spall's 0.101).
    :param random_state: Seeds the SPSA perturbation directions.

    Attributes: kernel, loss, optimizer, history ({'loss': [...]} of the last fit()), skipped_batches_.
    """

    def __init__(self, kernel: TrainableFidelityQuantumKernel, loss: Union[str, KernelLoss] = 'target_alignment',
                 optimizer: Optional[Union[str, Optimizer]] = None, gradient_method: str = 'exact',
                 spsa_c: float = 0.2, spsa_gamma: float = 0.101, random_state: Optional[int] = None) -> None:
        if not isinstance(kernel, TrainableFidelityQuantumKernel):
            raise TypeError("'kernel' must be a TrainableFidelityQuantumKernel, got {}.".format(type(kernel).__name__))
        if gradient_method not in _GRADIENT_METHODS:
            raise ValueError("'gradient_method' must be one of {}, got {!r}.".format(_GRADIENT_METHODS, gradient_method))
        if spsa_c <= 0:
            raise ValueError("'spsa_c' must be positive, got {}.".format(spsa_c))
        if spsa_gamma <= 0:
            raise ValueError("'spsa_gamma' must be positive, got {}.".format(spsa_gamma))

        self.kernel = kernel
        self.loss = self._resolve_loss(loss)
        self.optimizer = self._resolve_optimizer(optimizer)
        self.gradient_method = gradient_method
        self.spsa_c = spsa_c
        self.spsa_gamma = spsa_gamma
        self._rng = np.random.default_rng(random_state)
        self._steps = 0                                   # optimizer steps taken so far (drives the SPSA schedule)
        self.history: Dict[str, List[float]] = {'loss': []}
        self.skipped_batches_ = 0

    # ------------------------------------------------------------
    def fit(self, X: np.ndarray, y, epochs: int = 50, batch_size: Optional[int] = None, shuffle: bool = True,
            verbose: bool = False, random_state: Optional[int] = None) -> Dict[str, List[float]]:
        """
        Optimizes the kernel's weights on (X, y). Calling fit() again continues from the current weights
        and optimizer state (a warm start).

        A batch whose labels hold a single class has no defined alignment and is skipped (counted in
        skipped_batches_) -- use a larger batch_size if that happens often; if every batch is skipped
        (the labels hold one class) a ValueError is raised.

        Cost per step with the 'exact' gradient: batch_size samples x (2 * number of parametrized gates + 1) circuit
        runs, plus O(P * batch_size^2 * 2^n) for the Gram derivative -- the kernel is trained on batches of
        samples, so batch_size (not the dataset size) sets the N^2 cost.

        :param X: (n_samples, n_features).
        :param y: Class labels, (n_samples,) -- any dtype (ints, strings, ...).
        :param epochs: Passes over the dataset.
        :param batch_size: Samples per step (the loss is computed on that batch's Gram matrix). Default: the full dataset.
        :param shuffle: Reshuffle the sample order every epoch.
        :param verbose: Print the epoch loss.
        :param random_state: Seeds the epoch shuffling.
        :return: {'loss': [mean batch loss per epoch]}, also stored on self.history. The loss of an epoch is
                 measured BEFORE each of its steps, as in VQC.fit().
        """
        X = validate_X(X)
        y = validate_class_labels(y)
        if X.shape[0] != y.shape[0]:
            raise ValueError("'X' and 'y' must have the same number of samples, got {} and {}.".format(X.shape[0], y.shape[0]))
        n_samples = X.shape[0]
        bs = batch_size if batch_size is not None else n_samples
        if not (isinstance(bs, int) and not isinstance(bs, bool) and 2 <= bs <= n_samples):
            raise ValueError("'batch_size' must be an int in [2, {}] (a Gram matrix needs at least two samples), got {}.".format(n_samples, batch_size))
        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
            raise ValueError("'epochs' must be a positive int, got {}.".format(epochs))

        rng = np.random.default_rng(random_state)
        indices = np.arange(n_samples)
        history: Dict[str, List[float]] = {'loss': []}

        for epoch in range(epochs):
            if shuffle:
                rng.shuffle(indices)

            batch_losses: List[float] = []
            for start in range(0, n_samples, bs):
                batch = indices[start:start + bs]
                x_batch, y_batch = X[batch], y[batch]
                if batch.size < 2 or np.unique(y_batch).size < 2:
                    self.skipped_batches_ += 1
                    continue

                loss_value, gradient = self._loss_and_gradient(x_batch, y_batch)
                new_params = self.optimizer.step(self.kernel.params_values, gradient)
                self.kernel.set_params_values(new_params)
                self._steps += 1
                batch_losses.append(loss_value)

            if not batch_losses:
                raise ValueError("Every batch held a single class, so no alignment could be computed -- 'y' needs at least 2 classes.")
            epoch_loss = float(np.mean(batch_losses))
            history['loss'].append(epoch_loss)
            if verbose:
                print("epoch {}/{} - loss: {:.6f}".format(epoch + 1, epochs, epoch_loss))

        self.history = history
        return history

    def evaluate(self, X: np.ndarray, y) -> float:
        """The loss of the kernel's current weights on the Gram matrix of (X, y) (no training)."""
        X = validate_X(X)
        y = validate_class_labels(y)
        if X.shape[0] != y.shape[0]:
            raise ValueError("'X' and 'y' must have the same number of samples, got {} and {}.".format(X.shape[0], y.shape[0]))
        return float(self.loss(_to_numpy(self.kernel.evaluate(X)), y))

    # ------------------------------------------------------------
    def save(self, path: str) -> None:
        """Saves the kernel's trained weights (and the training history) to a JSON file (see persistence.save_params)."""
        save_params(self.kernel.ansatz, path, extra={'history': self.history})

    def load(self, path: str, strict: bool = True) -> List[str]:
        """Loads saved weights into the kernel's ansatz and restores the history. Returns the loaded parameter names."""
        loaded = load_params(self.kernel.ansatz, path, strict=strict)
        self.history = read_params(path)['extra'].get('history', self.history)
        return loaded

    # ------------------------------------------------------------
    def _loss_and_gradient(self, x_batch: np.ndarray, y_batch):
        if self.gradient_method == 'exact':
            kernel_matrix, kernel_gradient = self.kernel.evaluate_with_gradient(x_batch)
            kernel_matrix, kernel_gradient = _to_numpy(kernel_matrix), _to_numpy(kernel_gradient)
            loss_value = float(self.loss(kernel_matrix, y_batch))
            d_loss_d_kernel = self.loss.gradient_of(kernel_matrix, y_batch)                    # (N, N)
            gradient = np.tensordot(kernel_gradient, d_loss_d_kernel, axes=([1, 2], [0, 1]))    # (P,)
            return loss_value, gradient

        def loss_function(_ansatz) -> float:               # spsa_gradient rebinds kernel.ansatz in place, which is what the kernel evaluates
            return float(self.loss(_to_numpy(self.kernel.evaluate(x_batch)), y_batch))

        c = spsa_perturbation_schedule(self._steps, c=self.spsa_c, gamma=self.spsa_gamma)
        seed = int(self._rng.integers(0, 2 ** 31 - 1))
        gradient = spsa_gradient(self.kernel.ansatz, loss_function, c=c, seed=seed)
        return loss_function(None), gradient               # one extra evaluation, at the unperturbed point, for the reported loss

    @staticmethod
    def _resolve_loss(loss: Union[str, KernelLoss]) -> KernelLoss:
        if isinstance(loss, str):
            return get_kernel_loss(loss)
        if isinstance(loss, KernelLoss):
            return loss
        raise TypeError("'loss' must be a KernelLoss instance or the name of a registered one, got {}.".format(type(loss).__name__))

    @staticmethod
    def _resolve_optimizer(optimizer: Optional[Union[str, Optimizer]]) -> Optimizer:
        if optimizer is None:
            return Adam(learning_rate=0.1)
        if isinstance(optimizer, str):
            return get_optimizer(optimizer)
        if isinstance(optimizer, Optimizer):
            return optimizer
        raise TypeError("'optimizer' must be an Optimizer instance, a registered name or None, got {}.".format(type(optimizer).__name__))
