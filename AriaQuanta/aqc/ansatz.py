from copy import copy, deepcopy
from typing import List, Dict, Optional, Tuple, Union

from AriaQuanta._utils import np
from AriaQuanta.aqc.circuit import Circuit
from AriaQuanta.aqc.qubit import Qubit
from AriaQuanta.aqc.measure import Measure, MeasureQubit
from AriaQuanta.aqc.gatelibrary import GateBase, GateSingleQubit, CX, CRX, RXX, RYY, Barrier


# parametrized circuit ----------------------------------------------------------------------
class Ansatz(Circuit):
    """
    Parametrized circuit with two kinds of symbolic parameters (same split as Qiskit's
    QNN `weight_params` / `input_params`):

      - params_names : trainable weights. This is what optimizers and gradients (parameter-shift, SPSA) see.
      - input_names  : data inputs (optional). Bound per sample with set_input_values(); they are
                       never part of params_names, so no gradient is ever taken w.r.t. them.

    The circuit is built once; weights/inputs are just (re)bound before every evaluation.
    """
    def __init__(self, num_of_qubits: int, params_names: List[str], num_of_clbits: int=0,
                 num_of_ancilla: int=0, list_of_qubits: Optional[List[Qubit]]=None,
                 input_names: Optional[List[str]]=None) -> None:

        input_names = [] if input_names is None else list(input_names)
        self.check_validation(params_names, input_names)

        #  ansatz = Ansatz(2, ['theta1'])
        #  ansatz | H(1) | RX('theta1',0) | H(0) | CX(0,1)
        self.params_names: List[str] = list(params_names)                   # ['theta1']
        self.params_values: np.ndarray = np.zeros(len(self.params_names))   # bound numeric values (0.0 until set)
        self.params_gates: List[Tuple[GateBase, str, int]] = []             # [(gate, attribute_name, params_names index), ...]

        self.input_names: List[str] = input_names                           # ['x0', 'x1']  (data, not trained)
        self.input_values: np.ndarray = np.zeros(len(self.input_names))
        self.input_gates: List[Tuple[GateBase, str, int]] = []              # same layout as params_gates, for input_names

        super().__init__(num_of_qubits, num_of_clbits, num_of_ancilla, list_of_qubits)


    # ------------------------------------------------------------
    def set_params_values(self, params_values: Union[List[float], np.ndarray]) -> None:
        params_values = np.asarray(params_values, dtype=float).flatten()
        if params_values.size != len(self.params_names):
            raise ValueError(
                "Expected {} parameter value(s) for {}, got {}."
                .format(len(self.params_names), self.params_names, params_values.size) 
            )

        self.params_values = params_values
        for gate_i, key_i, index_i in self.params_gates:
            value_i = gate_i.param_sign * params_values[index_i]
            setattr(gate_i, key_i, value_i)
            gate_i.update_matrix()

    # ------------------------------------------------------------
    def set_input_values(self, input_values: Union[List[float], np.ndarray]) -> None:
        """Bind the data inputs (one value per entry of self.input_names, in that order)."""
        if not self.input_names:
            raise ValueError("This Ansatz has no input parameters (input_names is empty).")

        input_values = np.asarray(input_values, dtype=float).flatten()
        if input_values.size != len(self.input_names):
            raise ValueError(
                "Expected {} input value(s) for {}, got {}."
                .format(len(self.input_names), self.input_names, input_values.size)
            )

        self.input_values = input_values
        for gate_i, key_i, index_i in self.input_gates:
            setattr(gate_i, key_i, gate_i.param_sign * input_values[index_i])
            gate_i.update_matrix()

    # ------------------------------------------------------------
    def bind_parameters(self, param_values: Dict[str, float]) -> None:
        """
        Bind a subset (or all) of this Ansatz's trainable parameters by name, e.g.
        ansatz.bind_parameters({'theta_l0_q0_RY': 1.2, 'theta_l0_q1_RY': 0.5}).
 
        This is the by-name counterpart to set_params_values() (which takes a flat,
        positional array in self.params_names order) -- handy for manual/debugging runs
        where you want to plug in specific numeric values without having to reconstruct
        the exact params_names order yourself. Any parameter name not present in
        param_values keeps its current value (0.0 until something has bound it).
 
        :param param_values: {parameter_name: numeric_value}; every key must be one of self.params_names.
        """
        unknown = set(param_values) - set(self.params_names)
        if unknown:
            raise ValueError(
                "Unknown parameter name(s) {}; must be a subset of self.params_names ({})."
                .format(sorted(unknown), self.params_names)
            )
 
        values = np.array(self.params_values, dtype=float, copy=True)
        for name, value in param_values.items():
            index = self.params_names.index(name)
            values[index] = value
        self.set_params_values(values)

    # ------------------------------------------------------------
    def _register_params(self, gate: GateBase) -> None:
        # which attribute holds which parameter is remembered on the gate itself (_symbols): after binding,
        # the string is gone, and transformed copies of the gate must still know their parameter
        symbols = gate.__dict__.get('_symbols')
        if symbols is None:
            names = set(self.params_names) | set(self.input_names)
            symbols = {key: value for key, value in gate.__dict__.items()
                       if key not in ('name', 'label') and isinstance(value, str) and value in names}
            if not symbols:
                return
            gate._symbols = symbols

        for key, symbol in symbols.items():
            if symbol in self.params_names:
                self.params_gates.append((gate, key, self.params_names.index(symbol)))
            elif symbol in self.input_names:
                self.input_gates.append((gate, key, self.input_names.index(symbol)))

    # ------------------------------------------------------------
    def _append(self, gate: GateBase) -> None:
        if any(g is gate for g in self.gates):      # the same object added twice: keep the two independent
            gate = deepcopy(gate)
        self._register_params(gate)
        super()._append(gate)

    def _clear_gates(self) -> None:
        super()._clear_gates()
        self.params_gates = []          # new lists: the shallow copy must not share them with the source
        self.input_gates = []

    # ------------------------------------------------------------
    def _compose_template(self, other: Circuit, share_params: bool) -> Circuit:
        if not isinstance(other, Ansatz):
            return self

        common = set(self.params_names) & set(other.params_names)
        if common and not share_params:
            raise ValueError("Both circuits use the parameter name(s) {}. Rename them, or pass share_params=True "
                             "to make each one a single shared parameter.".format(sorted(common)))
        if self.input_names and other.input_names and type(self) is not type(other):
            raise ValueError("Cannot compose two different Ansatz classes that both take inputs.")

        # inputs may be preprocessed by the subclass (e.g. DataReUploadingAnsatz.scale), so its class wins
        template = copy(other if other.input_names and not self.input_names else self)
        params = dict(zip(other.params_names, other.params_values))
        params.update(zip(self.params_names, self.params_values))      # self wins for shared names
        inputs = dict(zip(other.input_names, other.input_values))
        inputs.update(zip(self.input_names, self.input_values))

        template.params_names = list(dict.fromkeys(self.params_names + other.params_names))
        template.input_names = list(dict.fromkeys(self.input_names + other.input_names))
        self.check_validation(template.params_names, template.input_names)
        template.params_values = np.array([params[n] for n in template.params_names], dtype=float)
        template.input_values = np.array([inputs[n] for n in template.input_names], dtype=float)
        return template

    # ------------------------------------------------------------
    def add_gate(self, gate: GateBase) -> None:
        if isinstance(gate, Barrier): gate = gate._resolved_for(self.num_of_qubits)

        if max(gate.qubits) >= self.num_of_qubits:
            raise ValueError("{} is out-of-range for the qubit ID. The valid ID is between 0 to {}"
                             .format(max(gate.qubits),self.num_of_qubits-1)) 

        if isinstance(gate, (GateSingleQubit, MeasureQubit)):
            attr_name = 'target_qubits' if isinstance(gate, GateSingleQubit) else 'qubits'
            qubit_list = getattr(gate, attr_name)

            for i, q in enumerate(qubit_list):
                gate_copy = deepcopy(gate)
                setattr(gate_copy, attr_name, [q])

                if hasattr(gate_copy, 'clbits') and gate_copy.clbits is not None:
                    if i < len(gate_copy.clbits):
                        gate_copy.clbits = [gate_copy.clbits[i]]

                self._append(gate_copy)
        else:
            self._append(gate)

    # ------------------------------------------------------------
    def run(self) -> np.ndarray:
        self.statevector = self.initial_state
        return super().run()


    # ------------------------------------------------------------
    @staticmethod
    def check_validation(params_names: List[str], input_names: Optional[List[str]]):
        overlap = set(input_names) & set(params_names)
        if len(params_names) == 0:
            raise ValueError("'params_names' must contain at least one parameter name.")
        if len(set(params_names)) != len(params_names):
            raise ValueError("'params_names' must not contain duplicate names, got {}.".format(params_names))
        if len(set(input_names)) != len(input_names):
            raise ValueError("'input_names' must not contain duplicate names, got {}.".format(input_names))
        if overlap:
            raise ValueError("'input_names' and 'params_names' must be disjoint, both contain {}.".format(sorted(overlap)))


# -------------------------------------------------------------------------------------------
class H2Ansatz(Ansatz):
    def __init__(self) -> None:
        super().__init__(4, ['theta0', 'theta1', 'theta2'])

        self.add_gate(CRX('theta0', 0, 1))
        self.add_gate(CRX('theta1', 2, 3))

        self.add_gate(RXX('theta2', 0, 2))
        self.add_gate(RYY('theta2', 1, 3))

        self.add_gate(CX(0, 1))
        self.add_gate(CX(2, 3))
        self.add_gate(CX(1, 2))
