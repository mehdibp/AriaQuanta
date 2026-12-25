from typing import Callable, List, Optional, Union

from AriaQuanta._utils import np
from AriaQuanta.aqc.ansatz import Ansatz
from AriaQuanta.qml._shared import validate_parameter_shift, validate_parameter_shift_expectation


# -------------------------------------------------------------------------------------------
# Parameter-shift gradients for any AriaQuanta Ansatz -- the generic estimator only.
# Deliberately independent of Hamiltonian & find_expectation_value (it only needs
# `evaluate_fn(ansatz)`), so the same function differentiates a Hamiltonian expectation value
# (VQE/QAOA-style), a measured class probability, or any other scalar readout built on top of
# an Ansatz. Plugging it into VQC (the registered 'parameter_shift' method, which adds the chain
# rule through the output map and the loss) lives in methods.py, not here.
#
# parameter_shift_jacobian is the vector-valued version (evaluate_fn returns K numbers -- e.g. the
# K observable expectation values of a multi-class VQC) and is the single implementation of the
# rule; parameter_shift_gradient is its K = 1 special case.
# -------------------------------------------------------------------------------------------


# Which rule is exact depends on the gate's generator, i.e. on the frequencies f(phi) contains:
_FOUR_TERM_GATES = ('CRX', 'CRY', 'CRZ', 'CNRX', 'CNRY', 'CNRZ', 'RXY')    # frequencies 1/2 and 1
_GATE_FREQUENCY  = {'Ruccsd': 2.0}                                          # every other gate: frequency 1


def _needs_per_gate_rule(gates) -> bool:
    # shifting the parameter itself is only exact if it drives ONE ordinary two-eigenvalue gate
    return len(gates) > 1 or any(g.name in _FOUR_TERM_GATES or g.name in _GATE_FREQUENCY for g, _ in gates)


def _gate_derivative(ansatz: Ansatz, evaluate_fn, gate, key: str, shift: float) -> np.ndarray:
    # d f / d(gate angle), shifting only this gate (its angle is restored afterwards)
    angle = getattr(gate, key)

    def at(offset: float) -> np.ndarray:
        setattr(gate, key, angle + offset)
        gate.update_matrix()
        return np.asarray(evaluate_fn(ansatz), dtype=float).reshape(-1)

    try:
        if gate.name in _FOUR_TERM_GATES:
            plus  = (np.sqrt(2) + 1) / (4 * np.sqrt(2))
            minus = (np.sqrt(2) - 1) / (4 * np.sqrt(2))
            return plus * (at(np.pi/2) - at(-np.pi/2)) - minus * (at(3*np.pi/2) - at(-3*np.pi/2))

        frequency = _GATE_FREQUENCY.get(gate.name, 1.0)
        return frequency * (at(shift / frequency) - at(-shift / frequency)) / (2.0 * np.sin(shift))
    finally:
        setattr(gate, key, angle)
        gate.update_matrix()


# -------------------------------------------------------------------------------------------
def parameter_shift_jacobian(ansatz: Ansatz, evaluate_fn: Callable[[Ansatz], Union[List[float], np.ndarray]],
                            params_values: Optional[Union[List[float], np.ndarray]]=None, shift: float=np.pi/2,
                            indices: Optional[List[int]]=None) -> np.ndarray:
    """
    Jacobian J[k, i] = d(evaluate_fn_k)/d(θ_i) of a vector-valued readout f(θ) = (f_0, ..., f_{K-1})
    with respect to every trainable parameter in ansatz.params_names, by the parameter-shift rule:

        J[:, i] = ( f(θ_i + shift) - f(θ_i - shift) ) / (2 * sin(shift))

    Same exactness conditions as parameter_shift_gradient (every f_k must be a raw expectation
    value, sinusoidal in each rotation-gate parameter -- never a loss composed with one).

    :param ansatz: Ansatz to differentiate. Left bound to the point the Jacobian was taken at
                    (params_values, or its own current values if not given) when this returns.
    :param evaluate_fn: Callable(ansatz) -> array-like of K floats (K must be the same on every
                    call). Called 2 * len(ansatz.params_names) times in total -- independent of K,
                    so K observables measured from the same circuit run cost no more than one.
    :param params_values: Point to differentiate at. Defaults to ansatz.params_values.
    :param shift: Shift amount in radians (not a multiple of π). Default π/2.
    :param indices: Differentiate only these parameters (columns in this order). Default: all.

    A parameter that drives several gates, or a controlled rotation, is handled gate by gate
    (product rule, four-term rule for controlled rotations). For those, evaluate_fn must run a
    circuit made of this ansatz's own gate objects; `shift` does not apply to the four-term rule.
    :return: Array of shape (K, len(ansatz.params_names)) (or len(indices) columns).
    """
    if not isinstance(ansatz, Ansatz):      # checked first: base_values below reads ansatz.params_values
        raise TypeError("'ansatz' must be an Ansatz instance, got {}.".format(type(ansatz).__name__))

    if params_values is None: base_values = np.array(ansatz.params_values, dtype=float).copy()
    else: base_values = np.asarray(params_values, dtype=float).flatten().copy()

    validate_parameter_shift(ansatz, evaluate_fn, shift, base_values)

    n = len(ansatz.params_names)
    denom = 2.0 * np.sin(shift)

    columns = []
    try:
        for i in (range(n) if indices is None else indices):
            gates = [(gate, key) for gate, key, index in ansatz.params_gates if index == i]
            ansatz.set_params_values(base_values)

            if _needs_per_gate_rule(gates):
                columns.append(sum(gate.param_sign * _gate_derivative(ansatz, evaluate_fn, gate, key, shift)
                                   for gate, key in gates))
                continue

            plus_values = base_values.copy()
            plus_values[i] += shift
            ansatz.set_params_values(plus_values)
            f_plus = np.asarray(evaluate_fn(ansatz), dtype=float).reshape(-1)

            minus_values = base_values.copy()
            minus_values[i] -= shift
            ansatz.set_params_values(minus_values)
            f_minus = np.asarray(evaluate_fn(ansatz), dtype=float).reshape(-1)

            if f_plus.shape != f_minus.shape:
                raise ValueError("'evaluate_fn' must return the same number of outputs on every call, got {} and {}."
                                 .format(f_plus.size, f_minus.size))
            columns.append((f_plus - f_minus) / denom)
    finally:
        # leave the ansatz bound to the point the gradient was taken at, regardless of
        # whether evaluate_fn raised partway through the loop above
        ansatz.set_params_values(base_values)

    return np.stack(columns, axis=1)


# -------------------------------------------------------------------------------------------
def parameter_shift_gradient(ansatz: Ansatz, evaluate_fn: Callable[[Ansatz], float],
                            params_values: Optional[Union[List[float], np.ndarray]]=None, shift: float=np.pi/2) -> np.ndarray:
    """
    Estimate d(evaluate_fn)/d(θ_i) for every trainable parameter in ansatz.params_names,
    using the parameter-shift rule: ( ### evaluate_fn := f(θ) ### )

        d<f>/dθ_i = ( f(θ_i + shift) - f(θ_i - shift) ) / (2 * sin(shift))

    Exact (not a finite-difference approximation) for raw expectation values: see
    parameter_shift_jacobian for how shared parameters and controlled rotations are handled.

    :param ansatz: Ansatz to differentiate. Its parameters are repeatedly overwritten via
                    set_params_values() during evaluation, and left bound to the point the
                    gradient was taken at (params_values, or its own current values if not
                    given) when this function returns.
    :param evaluate_fn: Callable that takes `ansatz` (with parameters already bound for this
                    call) and returns a single float, e.g.:
                        lambda a: find_expectation_value(a, hamiltonian, shots)[1]
                    Called twice per parameter (2 * len(ansatz.params_names) calls total).
    :param params_values: Point to differentiate at. Defaults to ansatz.params_values
                    (whatever was last bound via set_params_values / bind_parameters).
    :param shift: Shift amount in radians. Must not be a multiple of π (sin(shift) would be
                    zero, making the estimator undefined). Default π/2.
    :return: Gradient vector, same length and order as ansatz.params_names.
    """
    def scalar_evaluate_fn(a: Ansatz) -> List[float]:
        return [float(evaluate_fn(a))]      # float() keeps the old contract: evaluate_fn must return a scalar

    return parameter_shift_jacobian(ansatz, scalar_evaluate_fn, params_values=params_values, shift=shift)[0]


# -------------------------------------------------------------------------------------------
def parameter_shift_gradient_expectation(ansatz: Ansatz, hamiltonian, num_of_iter_measure: int,
                                         params_values: Optional[Union[List[float], np.ndarray]]=None,
                                         shift: float=np.pi/2) -> np.ndarray:
    """
    Convenience wrapper for the common case of differentiating a Hamiltonian expectation
    value: <ansatz(θ)|hamiltonian|ansatz(θ)>. Bridges to
    AriaQuanta.algorithms.eigen_solver.find_expectation_value (already used by VQE/QAOA) so
    this shape of gradient doesn't need to be re-derived at each call site.

    :param ansatz: Ansatz to differentiate (see parameter_shift_gradient).
    :param hamiltonian: AriaQuanta.aqc.hamiltonian.Hamiltonian instance.
    :param num_of_iter_measure: Number of measurement shots per expectation-value estimate
                    (passed straight through to find_expectation_value -- called
                    2 * len(ansatz.params_names) times, so cost scales accordingly).
    :param params_values: See parameter_shift_gradient.
    :param shift: See parameter_shift_gradient.
    :return: Gradient of the total energy, same length/order as ansatz.params_names.
    """
    # imported lazily, here rather than at module level, so qml.gradients doesn't force a
    # circular import with AriaQuanta.algorithms merely by being imported itself
    from AriaQuanta.algorithms.eigen_solver import find_expectation_value

    validate_parameter_shift_expectation(hamiltonian, num_of_iter_measure)

    def evaluate_fn(a: Ansatz) -> float:
        _, total_energy = find_expectation_value(a, hamiltonian, num_of_iter_measure)
        return total_energy

    return parameter_shift_gradient(ansatz, evaluate_fn, params_values=params_values, shift=shift)
