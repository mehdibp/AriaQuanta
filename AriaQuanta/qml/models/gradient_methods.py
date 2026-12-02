from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple, Type, TYPE_CHECKING

from AriaQuanta._utils import np
from AriaQuanta.qml.gradients.spsa import spsa_gradient, spsa_perturbation_schedule
from AriaQuanta.qml.gradients.natural_gradient import natural_gradient
from AriaQuanta.qml.models.qnn import QNN
from AriaQuanta.qml.training.loss import Loss

if TYPE_CHECKING: from AriaQuanta.qml.models.vqc import OutputMap


# -------------------------------------------------------------------------------------------
# Pluggable pieces of VQC's gradient pipeline.
#
#   for every sample of a batch   GradientMethod.sample_gradient(qnn, output_map, loss, x, y)
#                                     -> d(loss)/d(theta) of that sample (and its loss value)
#   once per batch                GradientTransform(batch_gradient, qnn, X_batch)
#                                     -> the gradient actually handed to the Optimizer
#
# VQC.fit() knows nothing about *which* method or transform is in use: it calls these two
# interfaces and nothing else. A new way of computing a gradient (finite differences, adjoint
# differentiation, ...) or of reshaping it (clipping, natural gradient, ...) is therefore ONE
# new class here -- it never touches vqc.py. Same idea as the Loss / Optimizer registries in
# AriaQuanta.qml.training: subclass, decorate with @register_gradient_method('name') to make a
# method reachable as VQC(gradient_method='name'), or just pass an instance.
#
# The two interfaces take the model's *components* (qnn, output_map, loss) instead of the VQC
# itself, so this file depends on qnn.py and training.loss only -- not on vqc.py.
# -------------------------------------------------------------------------------------------


class GradientMethod(ABC):
    """
    How VQC.fit() obtains d(loss)/d(theta) for ONE sample. Stateful across calls if it needs to be
    (SPSA's decaying perturbation schedule), so one instance belongs to one training run.
    """
    name: str = ''

    def start_batch(self) -> None:
        """Called once before every optimizer step (i.e. before each batch). Hook for step-dependent state; no-op by default."""

    @abstractmethod
    def sample_gradient(self, qnn: QNN, output_map: "OutputMap", loss: Loss,
                        x: np.ndarray, y_true: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        :param x: One sample, shape (n_features,).
        :param y_true: That sample's target as a 1-D array: shape (1,) for a label / scalar target, (K,) for one-hot / multi-output.
        :return: (gradient of shape (P,), loss value at the current weights). The ansatz must be left bound to its current weights.
        """
        raise NotImplementedError


GRADIENT_METHOD_REGISTRY: Dict[str, Type[GradientMethod]] = {}

def register_gradient_method(name: str):
    def decorator(cls: Type[GradientMethod]) -> Type[GradientMethod]:
        if name in GRADIENT_METHOD_REGISTRY:
            raise ValueError("A gradient method named {!r} is already registered ({})."
                             .format(name, GRADIENT_METHOD_REGISTRY[name].__name__))
        GRADIENT_METHOD_REGISTRY[name] = cls
        cls.name = name
        return cls
    return decorator

def get_gradient_method(name: str, **kwargs) -> GradientMethod:
    """Look up a registered gradient method by name and construct it, e.g. get_gradient_method('spsa', c=0.1)."""
    if name not in GRADIENT_METHOD_REGISTRY:
        raise ValueError("Unknown gradient method {!r}; available: {}.".format(name, sorted(GRADIENT_METHOD_REGISTRY)))
    return GRADIENT_METHOD_REGISTRY[name](**kwargs)


# -------------------------------------------------------------------------------------------
@register_gradient_method('parameter_shift')
class ParameterShiftGradient(GradientMethod):
    """
    Exact chain-rule gradient, with K outputs and P parameters:

        D = d(raw)/d(theta)    = qnn.backward_sample(x)                       (K, P)   -- [1]
        J = d(output)/d(raw)   = output_map.jacobian(raw)                     (K, K)   -- [2]
        g = d(loss)/d(output)  = loss.gradient(output, y_true)                (K,)     -- [3]
        d(loss)/d(theta)       = g @ J @ D                                    (P,)

    [1] is exact via parameter-shift *only* because the QNN returns the raw observable expectation
    values (sinusoidal in each ansatz parameter) -- never the loss value itself. Composing
    loss(prediction(theta)) and parameter-shifting *that* directly is mathematically wrong (see
    AriaQuanta.qml.gradients.parameter_shift's docstring), which is why every Loss exposes gradient()
    and why this composition lives here. 2 * P + 1 circuit evaluations per sample, independent of K;
    the loss must implement gradient().
    """

    def sample_gradient(self, qnn: QNN, output_map: "OutputMap", loss: Loss,
                        x: np.ndarray, y_true: np.ndarray) -> Tuple[np.ndarray, float]:
        raw = qnn.forward_sample(x)                                             # (K,)
        d_raw_d_theta = qnn.backward_sample(x)                                  # (K, P)

        output = output_map.forward(raw)                                        # (K,)
        d_output_d_raw = output_map.jacobian(raw)                               # (K, K)

        try:
            d_loss_d_output = np.asarray(loss.gradient(output, y_true), dtype=float).reshape(-1)   # (K,)
        except NotImplementedError:
            raise NotImplementedError(
                "{} does not implement an analytic gradient(), so it cannot be used with the 'parameter_shift' gradient "
                "method -- differentiating loss(prediction) directly via parameter-shift is mathematically incorrect "
                "(see AriaQuanta.qml.gradients.parameter_shift_gradient's docstring). Choose a loss that implements "
                "gradient(), or use the 'spsa' method.".format(type(loss).__name__)
            )

        loss_value = float(loss(output, y_true))
        gradient = d_loss_d_output @ d_output_d_raw @ d_raw_d_theta             # (K,) @ (K,K) @ (K,P) -> (P,)
        return gradient, loss_value


# -------------------------------------------------------------------------------------------
@register_gradient_method('spsa')
class SPSAGradient(GradientMethod):
    """
    SPSA estimate (Spall, 1992) of the gradient of the *full* loss: perturbs every parameter
    simultaneously and evaluates the loss at theta +/- c_k * delta -- 2 evaluations per sample
    regardless of the number of parameters (plus one more to report the loss). No chain rule, so
    a Loss without gradient() works too. The price is a noisy estimate: pair it with
    qml.training.SPSA (decaying step size) and use batch_size > 1.

    The perturbation size decays across optimizer steps as c_k = c / (k + 1) ** gamma (Spall's
    schedule, see qml.gradients.spsa_perturbation_schedule); k counts start_batch() calls, so a
    second fit() on the same VQC continues the schedule.

    :param c: Starting perturbation magnitude.
    :param gamma: Decay exponent of the schedule (Spall's recommendation: 0.101).
    :param seed: Seeds the random perturbation directions (None: fresh randomness every run).
    """

    def __init__(self, c: float = 0.2, gamma: float = 0.101, seed: Optional[int] = None) -> None:
        if c <= 0:
            raise ValueError("'c' must be positive, got {}.".format(c))
        if gamma <= 0:
            raise ValueError("'gamma' must be positive, got {}.".format(gamma))
        self.c = c
        self.gamma = gamma
        self._rng = np.random.default_rng(seed)
        self._batches = 0                   # optimizer steps taken so far
        self.current_c = c                  # c_k of the batch in progress

    def start_batch(self) -> None:
        self.current_c = spsa_perturbation_schedule(self._batches, c=self.c, gamma=self.gamma)
        self._batches += 1

    def sample_gradient(self, qnn: QNN, output_map: "OutputMap", loss: Loss,
                        x: np.ndarray, y_true: np.ndarray) -> Tuple[np.ndarray, float]:

        def loss_fn(_ansatz) -> float:      # spsa_gradient rebinds qnn.ansatz in place, which is what the QNN evaluates
            output = output_map.forward(qnn.forward_sample(x))
            return float(loss(output, y_true))

        seed = int(self._rng.integers(0, 2**31 - 1))
        gradient = spsa_gradient(qnn.ansatz, loss_fn, c=self.current_c, seed=seed)
        return gradient, loss_fn(qnn.ansatz)    # one extra evaluation, at the unperturbed point, for the reported loss


# -------------------------------------------------------------------------------------------
class GradientTransform(ABC):
    """
    Reshapes a batch gradient before it reaches the Optimizer. Works with any GradientMethod,
    and several can be chained in the order given (VQC(gradient_transform=[a, b]) applies a, then b).
    """

    @abstractmethod
    def __call__(self, gradient: np.ndarray, qnn: QNN, X_batch: np.ndarray) -> np.ndarray:
        """
        :param gradient: The batch-averaged gradient, shape (P,).
        :param qnn: The model being trained, bound to its current weights.
        :param X_batch: The samples the gradient was averaged over, shape (batch_size, n_features).
        :return: The gradient to hand to the optimizer, shape (P,).
        """
        raise NotImplementedError


class NaturalGradient(GradientTransform):
    """
    Quantum natural gradient: (g + regularization * I)^{-1} grad, with g the Fubini-Study metric of the
    QNN averaged over the batch (exact, statevector based -- see qml.gradients.natural_gradient). Costs 2
    extra circuit runs per parametrized gate per sample per step, and the ansatz may only contain
    RX/RY/RZ/RXX/RYY/RZZ trainable gates. Use a plain GradientDescent optimizer for textbook QNG.

    :param regularization: Tikhonov term lambda > 0 of the solve.
    """

    def __init__(self, regularization: float = 1e-3) -> None:
        if regularization <= 0:
            raise ValueError("'regularization' must be positive, got {}.".format(regularization))
        self.regularization = regularization

    def __call__(self, gradient: np.ndarray, qnn: QNN, X_batch: np.ndarray) -> np.ndarray:
        metric = np.mean(qnn.metric(X_batch), axis=0)
        return natural_gradient(gradient, metric, regularization=self.regularization)


# -------------------------------------------------------------------------------------------
# Candidates for later (none needed by anything shipped yet -- each is one new class here,
# nothing else changes):
#   - FiniteDifferenceGradient : central differences of the full loss, 2 * P evaluations per sample.
#   - AdjointGradient          : exact statevector gradient in one forward + one backward pass.
#   - GradientClipping         : a GradientTransform clipping the batch gradient's norm.
# -------------------------------------------------------------------------------------------
