from copy import deepcopy
from typing import Dict, List

from AriaQuanta._utils import np
from AriaQuanta.aqc.measure import Measure
from AriaQuanta.aqc.operations import Operations
from AriaQuanta.aqc.noise import NoiseClass
from AriaQuanta.aqc.gatelibrary import (GateBase, GateControl, GateControlN, GateCustom, Barrier,
                                        S, Sdg, Rot, CX, CZ, CS, CSX, CP, CRX, CRY, CRZ, SWAP, CSWAP,
                                        CNX, CNY, CNP, CNRX, CNRY, CNRZ, CU, CNU)

# -------------------------------------------------------------------------------------------
# Gate-level transforms: every function takes ONE operation and returns a NEW one; the input is
# never modified. The circuit-level methods (inverse, control, compose, reverse_bits, ...) live in
# Circuit and are built on top of these, so a new gate family only has to be taught here.
#
# Three attributes of GateBase carry what a transform changes, so that `name` can stay a stable
# type key (the visualizer picks its plotter by it, the metric and persistence code read it):
#   label      -- user-facing text, replacing the default text of the gate in drawings
#   dagger     -- the matrix is the adjoint of what `name` says (drawn as a dagger)
#   param_sign -- sign applied to a bound parameter value (-1 for an inverted parametrized gate)
# -------------------------------------------------------------------------------------------

_DEFAULT_LABELS = {'Xsqrt': r'$\sqrt{X}$'}


# -------------------------------------------------------------------------------------------
def inverse_gate(gate: GateBase) -> GateBase:
    """The inverse (adjoint) of one unitary gate. Symbolic (unbound) rotations stay symbolic."""
    if isinstance(gate, Barrier): return deepcopy(gate)
    _require_unitary(gate, 'inverse')
    _require_matrix (gate)

    if _is_rotation(gate): return _negated_rotation(gate)
    if gate.label is None:                              # textbook partners, so the drawing stays natural
        if isinstance(gate, S  ): return Sdg(gate.target_qubits.tolist())
        if isinstance(gate, Sdg): return S(gate.target_qubits.tolist())
        if isinstance(gate, Rot): return Rot(-gate.theta, -gate.lambda_, -gate.phi, gate.target_qubits.tolist())

    return _adjoint(gate)


# -------------------------------------------------------------------------------------------
def remap_gate(gate: GateBase, mapping: Dict[int, int]) -> GateBase:
    """A copy of the operation acting on mapping[q] wherever it acted on q (order of the qubits is preserved)."""
    new = deepcopy(gate)

    if isinstance(new, Operations):
        new.operation_gate = remap_gate(new.operation_gate, mapping)
        new.qubits = new.operation_gate.qubits

    elif isinstance(new, Barrier):
        new._target_qubits = [mapping[q] for q in gate.qubits]

    elif isinstance(new, Measure):
        if new.clbits is None:                          # freeze the default names: conditions refer to them
            new.clbits = ['c' + str(q) for q in gate.qubits]
        new.qubits = [mapping[q] for q in gate.qubits]

    elif isinstance(new, NoiseClass):
        new.target_qubits = [mapping[q] for q in gate.qubits]
        new.qubits = list(new.target_qubits)

    else:
        new.target_qubits = [mapping[int(q)] for q in gate.target_qubits]
        if isinstance(new, GateControl):
            new.control_qubits = mapping[gate.control_qubits]
        elif isinstance(new, GateControlN):
            new.control_qubits = np.array([mapping[int(q)] for q in gate.control_qubits], dtype=int)

    return new


# -------------------------------------------------------------------------------------------
def control_gate(gate: GateBase, controls: List[int]) -> GateBase:
    """
    The gate controlled by the extra qubits `controls` (all must be |1>). The gate's own qubits must
    already be distinct from `controls`. Uses the dedicated class (CX, CRY, CNP, ...) where one
    exists and CU / CNU otherwise. A Barrier is widened to include the controls.
    """
    controls = [int(q) for q in controls]
    if isinstance(gate, Barrier):
        return Barrier(target_qubits=sorted(set(controls + gate.qubits)))
    _require_unitary(gate, 'control')

    targets = [int(q) for q in gate.target_qubits]
    if isinstance(gate, GateControl):
        old_controls = [gate.control_qubits]
    elif isinstance(gate, GateControlN):
        old_controls = [int(q) for q in gate.control_qubits]
    else:
        old_controls = []
    all_controls = controls + old_controls
    single = len(all_controls) == 1
    c, t = all_controls[0], targets[0]

    # parametrized families that can stay symbolic --------------------
    name = gate.name
    if _is_rotation(gate) and not gate.dagger:
        new = None
        if name in ('P', 'CP', 'CNP'):
            new = CP(gate.phase, c, t) if single else CNP(gate.phase, all_controls, t)
        elif name in ('RX', 'RY', 'RZ', 'CRX', 'CRY', 'CRZ', 'CNRX', 'CNRY', 'CNRZ'):
            axis = name[-2:]
            if single: new = {'RX': CRX, 'RY': CRY, 'RZ': CRZ}[axis](gate.phase, c, t)
            else: new = {'RX': CNRX, 'RY': CNRY, 'RZ': CNRZ}[axis](gate.phase, all_controls, t)
        if new is not None:
            new.label = gate.label
            return _copy_binding(gate, new)

    if '_symbols' in gate.__dict__:
        raise NotImplementedError("No controlled version of the parametrized gate '{}' exists, and replacing it by "
                                  "a fixed matrix would silently drop its parameter.".format(name))
    _require_matrix(gate)

    # fixed gates with a dedicated controlled class -------------------
    if gate.label is None and not gate.dagger:
        if name in ('X', 'CX', 'CNX', 'CCX'):
            if name == 'CCX':                           # CCX is stored as one control + (control, target)
                all_controls, targets = all_controls + targets[:1], targets[1:]
            if len(all_controls) == 1: return CX(all_controls[0], targets[0])
            return CNX(all_controls, targets[0])        # not CCX: it sorts its last two qubits
        if name in ('Z', 'S', 'Xsqrt') and single and not old_controls:
            return {'Z': CZ, 'S': CS, 'Xsqrt': CSX}[name](c, t)
        if name == 'Y' and not single:
            return CNY(all_controls, t)
        if name == 'SWAP' and single and not old_controls:
            return CSWAP(c, targets[0], targets[1])

    # everything else: controlled-U of the matrix acting on the targets
    dim = 2 ** len(targets)
    base = np.asarray(gate.matrix, dtype=complex)[-dim:, -dim:]                    # controlled matrices keep U in the last block
    new = CU(base, c, targets) if single else CNU(base, all_controls, targets)

    if gate.label is not None:
        new.label = gate.label
    else:
        inner = name
        if isinstance(gate, (GateControl, GateControlN)):
            inner = {'CX': 'X', 'CNX': 'X', 'CCX': 'X', 'CZ': 'Z', 'CNZ': 'Z', 'CNY': 'Y',
                     'CS': 'S', 'CSX': 'Xsqrt', 'CSWAP': 'SWAP'}.get(name, name.lstrip('C').lstrip('N'))
        new.label = _DEFAULT_LABELS.get(inner, inner)
    new.dagger = gate.dagger
    return new


# helpers -----------------------------------------------------------------------------------
def _require_unitary(gate, what: str) -> None:
    if isinstance(gate, (Measure, Operations, NoiseClass)):
        raise ValueError("'{}' is not unitary (measurement, classical control or noise channel), so {}() is undefined."
                         .format(gate.name, what))

def _require_matrix(gate: GateBase) -> None:
    if gate.matrix is None:
        raise ValueError("Gate '{}' has a symbolic parameter and therefore no numeric matrix. "
                         "Bind it to a numeric value first.".format(gate.name))

def _is_rotation(gate: GateBase) -> bool:
    # every _AxisRotationGate stores its angle in _phase and rebuilds its matrix in update_matrix();
    # Custom gates are excluded because their names/attributes are user-chosen
    return not isinstance(gate, GateCustom) and hasattr(gate, '_phase') and hasattr(gate, 'update_matrix')

def _copy_binding(source: GateBase, new: GateBase) -> GateBase:
    new.param_sign = source.param_sign
    if '_symbols' in source.__dict__:
        new._symbols = dict(source._symbols)
    return new

def _negated_rotation(gate: GateBase) -> GateBase:
    new = deepcopy(gate)
    new.param_sign = -gate.param_sign
    if not isinstance(gate._phase, str):                # a symbolic angle only records the sign
        new._phase = -gate._phase
        new.update_matrix()
    return new

def _adjoint(gate: GateBase) -> GateBase:
    new = deepcopy(gate)
    matrix = gate.matrix
    if np.allclose(matrix, matrix.conj().T, atol=1e-12):        # Hermitian + unitary: its own inverse
        return new

    new.matrix = matrix.conj().T
    base = getattr(new, 'base_matrix', None)
    if base is not None and getattr(base, 'ndim', 0) == 2 and base.dtype != object:
        new.base_matrix = base.conj().T
    new.dagger = not gate.dagger
    return new
