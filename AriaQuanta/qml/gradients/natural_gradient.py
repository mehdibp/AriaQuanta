from typing import Callable, List, Optional, Union

from AriaQuanta._utils import np
from AriaQuanta.aqc.ansatz import Ansatz
from AriaQuanta.qml.gradients.state_derivative import state_derivatives, SUPPORTED_GATES      # SUPPORTED_GATES: kept importable from here


# -------------------------------------------------------------------------------------------
# Quantum natural gradient (QNG; Stokes et al., "Quantum Natural Gradient", Quantum 2020).
#
# Plain gradient descent treats the parameter space as flat: a step of size eta moves theta by
# eta * grad, no matter how far that moves the *state* |psi(theta)>. QNG instead steps along the
# steepest-descent direction measured in state space, i.e. with respect to the Fubini-Study
# metric tensor
#
#     g_ij = Re[ <d_i psi | d_j psi>  -  <d_i psi | psi> <psi | d_j psi> ]
#
# and updates   theta <- theta - eta * g^{-1} grad(L).
#
# This module owns the two ingredients, and nothing else:
#
#   fubini_study_metric -- the metric g(theta) of the state a circuit prepares.
#   natural_gradient    -- the (regularized) preconditioning  (g + lambda I)^{-1} grad.
#
# The registered transform VQC.fit() plugs in ('natural_gradient') lives in methods.py.
#
# QNG is a gradient *transform*, not an Optimizer: it sits between a gradient estimator
# (parameter_shift, spsa, ...) and an Optimizer.step() call, and works with whichever of them
# produced the gradient.
#
# How the metric is computed here: AriaQuanta is a statevector simulator, so |d_i psi> is
# available directly. For a gate exp(-i * phi * G) whose generator G has eigenvalues +/-1/2
# (RX, RY, RZ, RXX, RYY, RZZ), the derivative of the *gate* is exactly
#
#     dU/dphi = [ U(phi + s) - U(phi - s) ] / (4 sin(s/2)),
#
# so |d psi / d phi_gate> is obtained from the two states with just that one gate shifted by
# +/- s (s = pi/2 here). A parameter used by several gates (QAOA-style) simply sums the
# contributions of its gates (product rule), which is why the shift is applied per *gate
# occurrence* (ansatz.params_gates) and not per parameter name. Total cost: 2 circuit runs
# per parametrized gate, plus O(P^2 * 2^n) for the overlaps -- exact, no shot noise. This needs
# the statevector, so it is a simulator-only construction: on hardware the metric would have to
# be estimated from overlap circuits (the P^2 circuits QNG is known for).
# -------------------------------------------------------------------------------------------


# -------------------------------------------------------------------------------------------
def fubini_study_metric(ansatz: Ansatz, state_fn: Callable[[Ansatz], np.ndarray],
                        params_values: Optional[Union[List[float], np.ndarray]] = None) -> np.ndarray:
    """
    Fubini-Study metric tensor g (shape (P, P), P = len(ansatz.params_names)) of the pure state
    prepared by a circuit, with respect to the ansatz's trainable parameters:

        g_ij = Re[ <d_i psi | d_j psi> - <d_i psi | psi> <psi | d_j psi> ]

    Real, symmetric and positive semi-definite; independent of the global phase of |psi>. For a
    single RY(theta) on |0> it is 1/4 (the quantum Fisher information is 4 g).

    :param ansatz: Ansatz whose trainable gates are differentiated. Left bound to params_values
                    (or its own current values if not given) when this returns.
    :param state_fn: Callable(ansatz) -> statevector (length 2**n) of the circuit for the CURRENT
                    parameter values. It must run a circuit that contains this ansatz's gates
                    (the same gate objects), e.g. `lambda a: a.run()` for a standalone ansatz, or
                    `lambda a: model.build_circuit(x).run()` when a feature map precedes it.
                    Called 2 * (number of parametrized gates) + 1 times.
    :param params_values: Point to evaluate the metric at. Defaults to ansatz.params_values.
    :return: Array of shape (P, P).
    """
    psi, d_psi = state_derivatives(ansatz, state_fn, params_values)       # |psi> and the rows |d_i psi>, exact

    overlap = np.conj(d_psi) @ d_psi.T                                    # <d_i psi | d_j psi>
    berry   = np.conj(d_psi) @ psi                                        # <d_i psi | psi>
    metric  = np.real(overlap - np.outer(berry, np.conj(berry)))
    return 0.5 * (metric + metric.T)                                      # remove rounding asymmetry


# -------------------------------------------------------------------------------------------
def natural_gradient(gradient: np.ndarray, metric: np.ndarray, regularization: float=1e-3) -> np.ndarray:
    """
    Quantum natural gradient direction  (g + regularization * I)^{-1} grad(L).

    The metric is singular whenever some parameters are redundant (they do not change the state),
    and a measured gradient is noisy; the Tikhonov term makes the solve well-posed and caps how
    much a noisy component along a nearly flat direction can be amplified. Feed the result to any
    Optimizer in place of the raw gradient, e.g. GradientDescent(learning_rate).step(params, qng).

    :param gradient: Gradient of the loss, shape (P,).
    :param metric: Fubini-Study metric (or a batch average of metrics), shape (P, P), symmetric.
    :param regularization: lambda >= 0 added to the diagonal. 0 needs an invertible metric.
    :return: Preconditioned gradient, shape (P,).
    """
    gradient = np.asarray(gradient, dtype=float)
    metric = np.asarray(metric, dtype=float)
    if gradient.ndim != 1:
        raise ValueError("'gradient' must be 1-D, got shape {}.".format(gradient.shape))
    if metric.shape != (gradient.size, gradient.size):
        raise ValueError("'metric' must have shape ({0}, {0}) to match the gradient, got {1}.".format(gradient.size, metric.shape))
    if regularization < 0:
        raise ValueError("'regularization' must be non-negative, got {}.".format(regularization))
    if not (np.all(np.isfinite(gradient)) and np.all(np.isfinite(metric))):
        raise ValueError("'gradient' and 'metric' must not contain NaN or Inf values.")

    return np.linalg.solve(metric + regularization * np.eye(gradient.size), gradient)
