from typing import Optional, Tuple, TYPE_CHECKING

from AriaQuanta._utils import np
from AriaQuanta.qml.gradients.base import (
    GradientMethod, GradientTransform, DifferentiableModel,
    register_gradient_method, register_gradient_transform,
)
from AriaQuanta.qml.gradients.parameter_shift import parameter_shift_jacobian
from AriaQuanta.qml.gradients.spsa import spsa_gradient, spsa_perturbation_schedule
from AriaQuanta.qml.gradients.natural_gradient import fubini_study_metric, natural_gradient

if TYPE_CHECKING:       # type hints only
    from AriaQuanta.qml.models.vqc import OutputMap
    from AriaQuanta.qml.training.loss import Loss


# -------------------------------------------------------------------------------------------
# Every gradient method / transform VQC can plug in, in ONE place -- the counterpart of loss.py
# and optimizer.py. This file is only the thin plug-in layer (what VQC.fit() calls); the math each
# one relies on stays in its own estimator file, which knows nothing about models or registries:
#
#   'parameter_shift'    ParameterShiftGradient  <- parameter_shift.py (parameter_shift_jacobian)
#   'spsa'               SPSAGradient            <- spsa.py            (spsa_gradient, schedule)
#   'natural_gradient'   NaturalGradient         <- natural_gradient.py (fubini_study_metric, ...)
#
# Adding a new one: write its estimator in its own file (if it needs one), then add one registered
# class below and export it from __init__.py.
# -------------------------------------------------------------------------------------------


# model-level helpers: apply a generic estimator to a DifferentiableModel (e.g. QNN) --------------
def sample_jacobian(model: DifferentiableModel, x: np.ndarray) -> np.ndarray:
    """
    Jacobian d(model.forward_sample(x))/d(weights) of ONE sample, shape (K, P), by parameter-shift.
    2 * P circuit evaluations, independent of K. The model's ansatz is left bound to its current weights.

    Exact only because forward_sample() returns raw observable expectation values (sinusoidal in
    each ansatz parameter) -- never a loss composed with one.
    """
    return parameter_shift_jacobian(model.ansatz, lambda _ansatz: model.forward_sample(x))

def sample_metric(model: DifferentiableModel, x: np.ndarray) -> np.ndarray:
    """
    Fubini-Study metric tensor of the state a model prepares for ONE sample (feature map + ansatz),
    shape (P, P). Exact (statevector based, no shot noise); 2 circuit runs per parametrized gate.
    The model's ansatz is left bound to its current weights.
    """
    return fubini_study_metric(model.ansatz, lambda _ansatz: model.build_circuit(x).run())


# gradient methods ----------------------------------------------------------------------------------
@register_gradient_method('parameter_shift')
class ParameterShiftGradient(GradientMethod):
    """
    Exact chain-rule gradient, with K outputs and P parameters:

        D = d(raw)/d(theta)    = sample_jacobian(model, x)                    (K, P)   -- [1]
        J = d(output)/d(raw)   = output_map.jacobian(raw)                     (K, K)   -- [2]
        g = d(loss)/d(output)  = loss.gradient(output, y_true)                (K,)     -- [3]
        d(loss)/d(theta)       = g @ J @ D                                    (P,)

    [1] is exact via parameter-shift *only* because the model returns the raw observable expectation
    values (sinusoidal in each ansatz parameter) -- never the loss value itself. Composing
    loss(prediction(theta)) and parameter-shifting *that* directly is mathematically wrong (see
    parameter_shift_gradient's docstring), which is why every Loss exposes gradient() and why this
    composition lives here. 2 * P + 1 circuit evaluations per sample, independent of K; the loss
    must implement gradient().
    """

    def sample_gradient(self, model: DifferentiableModel, output_map: "OutputMap", loss: "Loss",
                        x: np.ndarray, y_true: np.ndarray) -> Tuple[np.ndarray, float]:
        raw = model.forward_sample(x)                                           # (K,)
        d_raw_d_theta = sample_jacobian(model, x)                               # (K, P)

        output = output_map.forward(raw)                                        # (K,)
        d_output_d_raw = output_map.jacobian(raw)                               # (K, K)

        try:
            d_loss_d_output = np.asarray(loss.gradient(output, y_true), dtype=float).reshape(-1)   # (K,)
        except NotImplementedError:
            raise NotImplementedError(
                "{} does not implement an analytic gradient(), so it cannot be used with the 'parameter_shift' gradient "
                "method -- differentiating loss(prediction) directly via parameter-shift is mathematically incorrect "
                "(see parameter_shift_gradient's docstring). Choose a loss that implements "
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
    schedule, see spsa_perturbation_schedule); k counts start_batch() calls, so a second fit() on
    the same VQC continues the schedule.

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

    def sample_gradient(self, model: DifferentiableModel, output_map: "OutputMap", loss: "Loss",
                        x: np.ndarray, y_true: np.ndarray) -> Tuple[np.ndarray, float]:

        def loss_fn(_ansatz) -> float:      # spsa_gradient rebinds model.ansatz in place, which is what the model evaluates
            output = output_map.forward(model.forward_sample(x))
            return float(loss(output, y_true))

        seed = int(self._rng.integers(0, 2**31 - 1))
        gradient = spsa_gradient(model.ansatz, loss_fn, c=self.current_c, seed=seed)
        return gradient, loss_fn(model.ansatz)  # one extra evaluation, at the unperturbed point, for the reported loss


# gradient transforms -------------------------------------------------------------------------------
@register_gradient_transform('natural_gradient')
class NaturalGradient(GradientTransform):
    """
    Quantum natural gradient: (g + regularization * I)^{-1} grad, with g the Fubini-Study metric of the
    model averaged over the batch (exact, statevector based). Costs 2 extra circuit runs per
    parametrized gate per sample per step, and the ansatz may only contain
    RX/RY/RZ/RXX/RYY/RZZ trainable gates. Use a plain GradientDescent optimizer for textbook QNG.

    :param regularization: Tikhonov term lambda > 0 of the solve.
    """

    def __init__(self, regularization: float = 1e-3) -> None:
        if regularization <= 0:
            raise ValueError("'regularization' must be positive, got {}.".format(regularization))
        self.regularization = regularization

    def __call__(self, gradient: np.ndarray, model: DifferentiableModel, X_batch: np.ndarray) -> np.ndarray:
        metric = np.mean([sample_metric(model, x) for x in X_batch], axis=0)
        return natural_gradient(gradient, metric, regularization=self.regularization)

