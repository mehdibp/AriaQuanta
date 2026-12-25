from typing import Callable, Optional, Sequence

from AriaQuanta._utils import np
from AriaQuanta.aqc.ansatz import Ansatz
from AriaQuanta.qml.gradients.base import (
    GradientMethod, GradientTransform,
    register_gradient_method, register_gradient_transform,
)
from AriaQuanta.qml.gradients.parameter_shift import parameter_shift_jacobian
from AriaQuanta.qml.gradients.spsa import spsa_jacobian, spsa_perturbation_schedule
from AriaQuanta.qml.gradients.natural_gradient import fubini_study_metric, natural_gradient

# -------------------------------------------------------------------------------------------
# Every gradient method / transform VQC can plug in, in ONE place -- the counterpart of loss.py
# and optimizer.py. This file is only the thin plug-in layer (what VQC.fit() calls); the math each
# one relies on stays in its own estimator file, which knows nothing about models or registries:
#
#   'parameter_shift'    ParameterShiftGradient  <- parameter_shift.py (parameter_shift_jacobian)
#   'spsa'               SPSAGradient            <- spsa.py            (spsa_jacobian, schedule)
#   'natural_gradient'   NaturalGradient         <- natural_gradient.py (fubini_study_metric, ...)
#
# Adding a new one: write its estimator in its own file (if it needs one), then add one registered
# class below and export it from __init__.py.
# -------------------------------------------------------------------------------------------


# gradient methods ----------------------------------------------------------------------------------
@register_gradient_method('parameter_shift')
class ParameterShiftGradient(GradientMethod):
    """
    Exact derivatives by the parameter-shift rule (see parameter_shift_jacobian): 2 circuit
    evaluations per parametrized gate (4 for controlled rotations), independent of the number of
    outputs K.
    """

    def jacobian(self, ansatz: Ansatz, forward_fn: Callable[[], np.ndarray]) -> np.ndarray:
        return parameter_shift_jacobian(ansatz, lambda _ansatz: forward_fn())


# -------------------------------------------------------------------------------------------
@register_gradient_method('spsa')
class SPSAGradient(GradientMethod):
    """
    SPSA estimate (Spall, 1992) of the Jacobian: perturbs every weight simultaneously, so it needs
    2 circuit evaluations per sample regardless of the number of weights. The price is a noisy
    estimate: pair it with qml.training.SPSA (decaying step size) and use batch_size > 1.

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

    def jacobian(self, ansatz: Ansatz, forward_fn: Callable[[], np.ndarray]) -> np.ndarray:
        seed = int(self._rng.integers(0, 2**31 - 1))
        return spsa_jacobian(ansatz, lambda _ansatz: forward_fn(), c=self.current_c, seed=seed)

    def start_batch(self) -> None:
        self.current_c = spsa_perturbation_schedule(self._batches, c=self.c, gamma=self.gamma)
        self._batches += 1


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

    def __call__(self, gradient: np.ndarray, ansatz: Ansatz,
                 state_fns: Sequence[Callable[[Ansatz], np.ndarray]]) -> np.ndarray:
        metric = np.mean([fubini_study_metric(ansatz, state_fn) for state_fn in state_fns], axis=0)
        return natural_gradient(gradient, metric, regularization=self.regularization)
