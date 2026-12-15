from typing import Callable, List, Optional, Tuple, Union

from AriaQuanta._utils import np
from AriaQuanta.aqc.ansatz import Ansatz


# -------------------------------------------------------------------------------------------
# Exact derivatives of the STATE a circuit prepares with respect to its trainable parameters --
# the building block shared by everything that needs |d_i psi> rather than a measured number:
# the Fubini-Study metric of the quantum natural gradient (natural_gradient.py) and the exact
# gradient of a fidelity-kernel Gram matrix (qml.kernels.TrainableFidelityQuantumKernel).
#
# AriaQuanta is a statevector simulator, so |d psi / d theta_i> is available directly. For a gate
# exp(-i * phi * G) whose generator G has eigenvalues +/-1/2 (RX, RY, RZ, RXX, RYY, RZZ), the
# derivative of the *gate* is exactly
#
#     dU/dphi = [ U(phi + s) - U(phi - s) ] / (4 sin(s/2)),
#
# so |d psi / d phi_gate> is obtained from the two states with just that one gate shifted by
# +/- s (s = pi/2 here). A parameter used by several gates simply sums the contributions of its
# gates (product rule), which is why the shift is applied per *gate occurrence*
# (ansatz.params_gates) and not per parameter name. Cost: 2 circuit runs per parametrized gate
# plus one -- exact, no shot noise, simulator-only.
# -------------------------------------------------------------------------------------------


# gates exp(-i * phi * G) with G^2 = 1/4 (two eigenvalues +/- 1/2): the two-term derivative above is exact.
# Deliberately NOT included: P (generator eigenvalues 0/1), controlled rotations CRX/CRY/CRZ/CP/CNP
# (three eigenvalues -- the two-term rule is not exact for them), RXY, Ruccsd, ...
SUPPORTED_GATES = ('RX', 'RY', 'RZ', 'RXX', 'RYY', 'RZZ')

_SHIFT = np.pi / 2


# -------------------------------------------------------------------------------------------
def state_derivatives(ansatz: Ansatz, state_fn: Callable[[Ansatz], np.ndarray],
                      params_values: Optional[Union[List[float], np.ndarray]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    The state |psi> prepared by a circuit and its derivative |d_i psi> with respect to every
    trainable parameter of the ansatz.

    :param ansatz: Ansatz whose trainable gates are differentiated. Left bound to params_values
                    (or its own current values if not given) when this returns.
    :param state_fn: Callable(ansatz) -> statevector (length 2**n) of the circuit for the CURRENT
                    parameter values. It must run a circuit that contains this ansatz's gates
                    (the same gate objects), e.g. `lambda a: a.run()` for a standalone ansatz, or
                    `lambda a: model.build_circuit(x).run()` when a feature map precedes it.
                    Called 2 * (number of parametrized gates) + 1 times.
    :param params_values: Point to differentiate at. Defaults to ansatz.params_values.
    :return: (psi, d_psi): psi of shape (2**n,), d_psi of shape (P, 2**n) with row i = |d_i psi>
             (P = len(ansatz.params_names)). Derivatives are not projected onto the tangent space:
             <psi|d_i psi> is generally non-zero (it is purely imaginary for a normalized state).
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
        d_psi[index] += gate.param_sign * (psi_plus-psi_minus) / (4.0*np.sin(_SHIFT/2.0))

    return psi, d_psi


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
            "State derivatives support trainable gates {} only (their generators have two eigenvalues +/-1/2, "
            "so the two-term derivative is exact); this ansatz also has {}.".format(list(SUPPORTED_GATES), unsupported)
        )

def _as_state(state: np.ndarray) -> np.ndarray:
    state = np.asarray(state, dtype=complex).reshape(-1)
    if not np.isclose(np.vdot(state, state).real, 1.0, atol=1e-8):
        raise ValueError(
            "state_fn must return a normalized statevector (|psi|^2 = {:.6f}); the derivative rule assumes a unitary circuit."
            .format(np.vdot(state, state).real)
        )
    return state
