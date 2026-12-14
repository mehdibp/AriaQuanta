from typing import Callable, List, Optional, Union

from AriaQuanta._utils import np
from AriaQuanta.aqc.ansatz import Ansatz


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


# gates exp(-i * phi * G) with G^2 = 1/4 (two eigenvalues +/- 1/2): the two-term derivative above is exact.
# Deliberately NOT included: P (generator eigenvalues 0/1), controlled rotations CRX/CRY/CRZ/CP/CNP
# (three eigenvalues -- the two-term rule is not exact for them), RXY, Ruccsd, ...
SUPPORTED_GATES = ('RX', 'RY', 'RZ', 'RXX', 'RYY', 'RZZ')

_SHIFT = np.pi / 2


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
    _check_validation(ansatz, state_fn)

    if params_values is None: base_values = np.array(ansatz.params_values, dtype=float).copy()
    else: base_values = np.asarray(params_values, dtype=float).flatten().copy()
    if base_values.size != len(ansatz.params_names):
        raise ValueError(
            "'params_values' must have length {} (= number of ansatz parameters), got {}."
            .format(len(ansatz.params_names), base_values.size)
        )
    _check_supported_gates(ansatz)

    ansatz.set_params_values(base_values)
    psi = _as_state(state_fn(ansatz))

    num_of_params = len(ansatz.params_names)
    d_psi = np.zeros((num_of_params, psi.size), dtype=complex)           # row i: |d_i psi>
    for gate, key, index in ansatz.params_gates:
        base_angle = getattr(gate, key)
        try:
            setattr(gate, key, base_angle + _SHIFT)
            gate.update_matrix()
            psi_plus = _as_state(state_fn(ansatz))

            setattr(gate, key, base_angle - _SHIFT)
            gate.update_matrix()
            psi_minus = _as_state(state_fn(ansatz))
        finally:
            setattr(gate, key, base_angle)                                # always put this gate back
            gate.update_matrix()
        d_psi[index] += gate.param_sign * (psi_plus - psi_minus) / (4.0 * np.sin(_SHIFT / 2.0))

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


# validations / helpers ----------------------------------------------------------------------
def _check_validation(ansatz: Ansatz, state_fn: Callable) -> None:
    if not isinstance(ansatz, Ansatz):
        raise TypeError("'ansatz' must be an Ansatz instance, got {}.".format(type(ansatz).__name__))
    if not callable(state_fn):
        raise TypeError("'state_fn' must be callable, got {}.".format(type(state_fn).__name__))

def _check_supported_gates(ansatz: Ansatz) -> None:
    unsupported = sorted({gate.name for gate, _, _ in ansatz.params_gates if gate.name not in SUPPORTED_GATES})
    if unsupported:
        raise NotImplementedError(
            "fubini_study_metric supports trainable gates {} only (their generators have two eigenvalues +/-1/2, "
            "so the two-term derivative is exact); this ansatz also has {}.".format(list(SUPPORTED_GATES), unsupported)
        )

def _as_state(state: np.ndarray) -> np.ndarray:
    state = np.asarray(state, dtype=complex).reshape(-1)
    if not np.isclose(np.vdot(state, state).real, 1.0, atol=1e-8):
        raise ValueError(
            "state_fn must return a normalized statevector (|psi|^2 = {:.6f}); the metric formula assumes a unitary circuit."
            .format(np.vdot(state, state).real)
        )
    return state
