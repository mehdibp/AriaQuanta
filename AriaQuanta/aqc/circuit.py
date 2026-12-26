from copy import copy, deepcopy
import matplotlib.pyplot as plt
from scipy.linalg import schur
from typing import Dict, List, Optional, Sequence

from AriaQuanta._utils import np, reorder_state
from AriaQuanta.aqc.qubit import Qubit, MultiQubit
from AriaQuanta.aqc.measure import Measure, MeasureQubit
from AriaQuanta.aqc.operations import Operations
from AriaQuanta.aqc.gatelibrary import GateBase, GateSingleQubit, Custom, Barrier
from AriaQuanta.aqc.transforms import inverse_gate, remap_gate, control_gate


# -------------------------------------------------------------------------------------------
class Circuit:
    def __init__(self, 
                 num_of_qubits: int, 
                 num_of_clbits: int=0, 
                 num_of_ancilla: int=0, 
                 list_of_qubits: Optional[List[Qubit]] = None) -> None:
        
        self.num_of_qubits  = num_of_qubits
        self.num_of_clbits  = num_of_clbits
        self.num_of_ancilla = num_of_ancilla

        # result of the measurement
        self.measurequbit_values: Dict[str, str] = {}       # {'q0': '1', 'q1': '0'}
        self.gates: List[GateBase] = []
        self.width: int = num_of_qubits + num_of_clbits     # number of wires
            

        if list_of_qubits is None: multiqubit = MultiQubit(num_of_qubits)
        else: multiqubit = MultiQubit(num_of_qubits, list_of_qubits)
        initial_state = multiqubit.multistate
        
        self.initial_state = initial_state
        self.statevector   = initial_state


    # ------------------------------------------------------------
    def __or__(self, gate: GateBase) -> "Circuit":
        self.add_gate(gate)
        return self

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
    def _append(self, gate: GateBase) -> None:
        # the single place a gate enters the list -- Ansatz extends it to track parameters
        self.gates.append(gate)

    # ------------------------------------------------------------
    def run(self) -> np.ndarray:
        self.statevector = self.initial_state       # always start fresh, so run() is safe to call more
        state = self.statevector

        measurequbit_values: Dict[str, str] = {}
        clbit_values_dict  : Dict[str, str] = {}    # populated by Measure; read by any classically-controlled Operations
        for gate in self.gates:
            if isinstance(gate, Measure):
                state = gate.apply(self.num_of_qubits, self.statevector)
                clbit_values_dict.update(gate.clbit_values_dict)
                qubit_values_dict = gate.qubit_values_dict
                
                measurequbit_values.update(qubit_values_dict)    # modifies z with keys and values of y

            elif isinstance(gate, Operations):
                # If_cbit / Else_cbit / ClassicalControl now own their condition check internally
                state = gate.apply(self.num_of_qubits, self.statevector, clbit_values_dict)
            else:
                state = gate.apply(self.num_of_qubits, self.statevector)
            self.statevector = state

        
        # if the dictionary is empty. put all the qubits as the keys:
        if not measurequbit_values:
            for i in range(self.num_of_qubits):
                measurequbit_values['q'+str(i)] = ''
        
        measurequbit_values = dict(sorted(measurequbit_values.items())) # sort the dictionary
        self.measurequbit_values = measurequbit_values                  # save as the circuit's property

        return state

    # ------------------------------------------------------------
    def run_density(self) -> np.ndarray:
        # the density-matrix counterpart to run() -- every Gate already implements apply_density()
        for gate in self.gates:
            if isinstance(gate, (Measure, Operations)):
                raise NotImplementedError(
                    "run_density() doesn't support mid-circuit Measure/If_cbit/Else_cbit/ ClassicalControl yet -- "
                    "density-matrix simulation currently only covers circuits made of unitary (or Kraus-channel) gates. " 
                    "Run the measurement/classical-control part with run() instead, or drop it for a density-matrix run."
                )

        density_matrix = self.initial_state @ np.conj(self.initial_state.T)
        for gate in self.gates:
            density_matrix = gate.apply_density(self.num_of_qubits, density_matrix)

        return density_matrix
        
    # ------------------------------------------------------------
    def measure_all(self):
        # only measurement (not changing the statevector)
        num_of_qubits  = self.num_of_qubits
        num_of_ancilla = self.num_of_ancilla
        num_of_remaining_qubits = num_of_qubits - num_of_ancilla
        num_of_remaining_states = 2**num_of_remaining_qubits

        bin_format = '#0' + str(num_of_remaining_qubits + 2) + 'b'
        all_states = [format(x, bin_format)[2:] for x in range(num_of_remaining_states)]
        #all_states = [x[::-1] for x in all_states]


        state_reorder = reorder_state(self.statevector)

        for _ in range(num_of_ancilla):
            size_state_reorder = int(np.shape(state_reorder)[0]/2)
            state_reorder = state_reorder[:size_state_reorder]

        state_remaining = reorder_state(state_reorder)

        probabilities = np.abs(state_remaining) ** 2
        probabilities = probabilities / np.sum(probabilities)  # Normalize probabilities to sum to 1
        probabilities = probabilities.flatten()


        measurement_index = np.random.choice(len(state_remaining), p=probabilities)
        measurement_state = all_states[measurement_index]
        measurement = '|' + measurement_state + '>'      

        return measurement

    # ------------------------------------------------------------
    def copy(self) -> "Circuit": 
        qc_copy = deepcopy(self)
        return qc_copy

    # ------------------------------------------------------------
    # Transforms. All of them return a NEW circuit of the same class (an Ansatz stays an Ansatz,
    # with its parameters); self is never modified. Gate-level logic lives in aqc/transforms.py.
    # ------------------------------------------------------------
    def inverse(self) -> "Circuit":
        """U^dagger: the gates reversed, each one inverted."""
        self._require_default_state('inverse')
        return self._with_gates([inverse_gate(g) for g in reversed(self.gates)])

    # ------------------------------------------------------------
    def reverse_ops(self) -> "Circuit":
        """The same operations in reverse order (NOT inverted)."""
        return self._with_gates([deepcopy(g) for g in reversed(self.gates)])

    # ------------------------------------------------------------
    def reverse_bits(self) -> "Circuit":
        """Mirrors the qubit order (q -> n-1-q), initial state included. Classical bit names are kept."""
        mapping = {q: self.num_of_qubits - 1 - q for q in range(self.num_of_qubits)}
        new = self._with_gates([remap_gate(g, mapping) for g in self.gates])
        new.initial_state = new.statevector = reorder_state(self.initial_state)
        new.num_of_ancilla = 0          # ancillas are by convention the LAST qubits, which is no longer true
        return new

    # ------------------------------------------------------------
    def repeat(self, reps: int) -> "Circuit":
        """
        The circuit's gates `reps` times in a row (reps=0 gives an empty circuit).
        On an Ansatz the copies SHARE parameters; parameter_shift_gradient handles
        that gate by gate.
        """
        if not isinstance(reps, int) or isinstance(reps, bool) or reps < 0:
            raise ValueError("'reps' must be a non-negative int, got {!r}.".format(reps))
        return self._with_gates([deepcopy(g) for _ in range(reps) for g in self.gates])

    # ------------------------------------------------------------
    def power(self, exponent: float, label: Optional[str]=None) -> "Circuit":
        """
        U^exponent. An integer exponent keeps the gate structure (repeat, or inverse().repeat for
        negative values). A fractional one merges the circuit into a single Custom gate (principal
        branch of the matrix power), which needs a numeric, unitary circuit without parameters.
        """
        if float(exponent).is_integer():
            exponent = int(exponent)
            return self.repeat(exponent) if exponent >= 0 else self.inverse().repeat(-exponent)

        self._require_default_state('power')
        if any(g.__dict__.get('_symbols') for g in self.gates):
            raise ValueError("A fractional power would merge the gates and lose the circuit's parameters.")

        n = self.num_of_qubits
        unitary = np.identity(2 ** n, dtype=complex)
        for gate in self.operations:
            if isinstance(gate, (Measure, Operations)) or not isinstance(gate, GateBase):
                raise ValueError("'{}' is not a unitary gate, so power() is undefined.".format(gate.name))
            unitary = gate.apply(n, unitary)

        matrix = _fractional_unitary_power(unitary, exponent)
        merged = Custom(matrix=matrix, target_qubits=list(range(n)), name='Power')
        merged.label = label if label is not None else 'U^{:g}'.format(exponent)
        return Circuit(n, self.num_of_clbits, self.num_of_ancilla) | merged

    # ------------------------------------------------------------
    def control(self, num_of_controls: int=1) -> "Circuit":
        """
        Controlled-U. The new control qubits come FIRST (0 .. num_of_controls-1) and the original
        qubits are shifted up by num_of_controls, as in Qiskit. All controls must be |1>.
        """
        if not isinstance(num_of_controls, int) or isinstance(num_of_controls, bool) or num_of_controls < 1:
            raise ValueError("'num_of_controls' must be a positive int, got {!r}.".format(num_of_controls))
        self._require_default_state('control')

        controls = list(range(num_of_controls))
        mapping = {q: q + num_of_controls for q in range(self.num_of_qubits)}
        gates = [control_gate(remap_gate(g, mapping), controls) for g in self.gates]
        return self._with_gates(gates, self.num_of_qubits + num_of_controls)

    # ------------------------------------------------------------
    def compose(self, other: "Circuit", qubits: Optional[Sequence[int]]=None, front: bool=False, 
                share_params: bool=False) -> "Circuit":
        """
        self followed by other (other followed by self if front=True).

        :param other: A circuit with at most as many qubits as self.
        :param qubits: qubits[i] is the qubit of self that receives qubit i of other (default: 0, 1, ...).
        :param front: Put other BEFORE self.
        :param share_params: Two Ansatz circuits with a common parameter name raise by default,
                             because the name would silently become one shared parameter.
        :return: A new circuit; an Ansatz if either side is one.
        """
        if not isinstance(other, Circuit):
            raise TypeError("'other' must be a Circuit, got {}.".format(type(other).__name__))
        qubits = list(range(other.num_of_qubits)) if qubits is None else [int(q) for q in qubits]
        if (len(qubits) != other.num_of_qubits or len(set(qubits)) != len(qubits)
                or any(not 0 <= q < self.num_of_qubits for q in qubits)):
            raise ValueError("'qubits' must list {} distinct qubits of self (0..{}), got {}."
                             .format(other.num_of_qubits, self.num_of_qubits - 1, qubits))
        other._require_default_state('compose')

        mapping = dict(enumerate(qubits))
        mine   = [deepcopy(g) for g in self.gates]
        theirs = [remap_gate(g, mapping) for g in other.gates]
        gates  = theirs + mine if front else mine + theirs

        template = self._compose_template(other, share_params)
        new = template._with_gates(gates, self.num_of_qubits)
        new.num_of_clbits  = max(self.num_of_clbits, other.num_of_clbits)
        new.num_of_ancilla = self.num_of_ancilla
        new.width = new.num_of_qubits + new.num_of_clbits
        new.initial_state = new.statevector = self.initial_state
        return new

    # ------------------------------------------------------------
    def _compose_template(self, other: "Circuit", share_params: bool) -> "Circuit":
        # whose class (and parameter lists) the result takes; Ansatz overrides this
        if type(other)._compose_template is Circuit._compose_template:
            return self
        return other

    # ------------------------------------------------------------
    def _with_gates(self, gates: List[GateBase], num_of_qubits: Optional[int] = None) -> "Circuit":
        new = copy(self)                        # shallow: keeps the subclass and its settings
        if num_of_qubits is not None and num_of_qubits != self.num_of_qubits:
            new.num_of_qubits = num_of_qubits
            new.width = num_of_qubits + new.num_of_clbits
            new.initial_state = MultiQubit(num_of_qubits).multistate
        new.statevector = new.initial_state
        new.measurequbit_values = {}
        new._clear_gates()
        for gate in gates:
            new._append(gate)
        return new

    def _clear_gates(self) -> None:
        self.gates = []

    # ------------------------------------------------------------
    def _require_default_state(self, what: str) -> None:
        zero = MultiQubit(self.num_of_qubits).multistate
        if not np.allclose(self.initial_state, zero):
            raise ValueError("{}() is undefined for a circuit with a custom initial state (e.g. amplitude_encoding): "
                             "the preparation of that state is not made of gates.".format(what))

    # ------------------------------------------------------------
    def get_depth(self) -> int:
        levels = [0] * self.num_of_qubits   # The last layer in which each qubit was involved
        for gate in self.operations:
            qubits = gate.qubits
            level = max(levels[q] for q in qubits) + 1
            for q in qubits:
                levels[q] = level
        return max(levels, default=0)    

    # ------------------------------------------------------------
    def reset(self) -> "Circuit":
        self.statevector = self.initial_state
        self.gates = []
        self.measurequbit_values = {}
        return self

    # ------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"Circuit(num_of_qubits={self.num_of_qubits}, "
            f"num_of_clbits={self.num_of_clbits}, "
            f"num_of_ancilla={self.num_of_ancilla}, "
            f"gates={self.size}, depth={self.depth})"
        )


    # ------------------------------------------------------------
    @property   # show statevector as in Qiskit ------------------
    def statevector_reorder(self) -> np.ndarray:
        return reorder_state(self.statevector)

    @property
    def operations(self) -> List[GateBase]:
        """Real operations only (gates, measurements, classical control); directives like Barrier are excluded."""
        return [g for g in self.gates if not getattr(g, 'is_directive', False)]

    @property
    def is_deterministic(self) -> bool:
        """
        True if every run() gives the same final state: only gates and barriers, no measurement,
        classical control or noise channel. Such a circuit needs to be run once, whatever the number of shots.
        """
        return all(isinstance(g, (GateBase, Barrier)) for g in self.gates)

    @property
    def size(self) -> int:
        return len(self.operations)

    @property   # Type and number of gates used in the circuit ---
    def gatesinfo(self) -> Dict[str, int]:
        gatesinfo_dict: Dict[str, int] = {}

        for gate in self.operations:
            key = gate.name + ('\u2020' if getattr(gate, 'dagger', False) else '')
            gatesinfo_dict[key] = gatesinfo_dict.get(key, 0) + 1
        return gatesinfo_dict

    @property
    def density_matrix(self) -> np.ndarray:
        this_state = self.statevector
        density_matrix = this_state @ this_state.conj().T
        return density_matrix

    @property
    def density_matrix_reorder(self) -> np.ndarray:
        this_state = self.statevector_reorder
        density_matrix_reorder = this_state @ this_state.conj().T
        return density_matrix_reorder
    
    @property
    def depth(self) -> int:
        return self.get_depth()


# -------------------------------------------------------------------------------------------
def _fractional_unitary_power(unitary: np.ndarray, exponent: float) -> np.ndarray:
    # a unitary matrix is normal, so its complex Schur form is diagonal (stable for repeated eigenvalues)
    triangular, vectors = schur(unitary, output='complex')
    angles = np.angle(np.diag(triangular))
    angles = np.where(angles < -np.pi + 1e-9, np.pi, angles)     # -1 always takes the +pi branch
    return (vectors * np.exp(1j * exponent * angles)) @ vectors.conj().T


# -------------------------------------------------------------------------------------------
def sv_to_probabilty(statevector: np.ndarray, plot: bool=True) -> Dict[str, float]:
    plt.rc('font', family='sans-serif')
    plt.rcParams['font.size'] = 14
    plt.rcParams['axes.linewidth'] = 1.5

    num_of_qubits = int(np.log2(statevector.shape[0]))
    num_of_states = 2**num_of_qubits
    bin_format = '#0' + str(num_of_qubits + 2) + 'b'

    probabilities = np.abs(statevector)**2
    probabilities /= np.sum(probabilities)  # Normalize probabilities to sum to 1
    probabilities = probabilities.flatten()

    bin_format = '#0' + str(num_of_qubits + 2) + 'b'
    all_states = [format(x, bin_format)[2:] for x in range(num_of_states)]
    
    xtickes = all_states  

    probabilities_dict = {}
    for i in range(num_of_states):
        probabilities_dict[all_states[i]] = probabilities[i]   

    if plot==True:
        fig, ax = plt.subplots()
        xx = np.arange(np.shape(probabilities)[0])
        ax.bar(xx, probabilities)
        plt.xticks(xx, xtickes, rotation=45)
        ax.set_ylabel('Probability')

    return probabilities_dict

# quantum circuit ---------------------------------------------------------------------------  
def to_gate(qc: Circuit, name: str='Circuit_gate'):

    num_of_qubits = qc.num_of_qubits

    this_qc = Circuit(num_of_qubits)
    this_qc.gates = qc.gates

    state_0 = this_qc.statevector
    state_1 = this_qc.run()
 
    state_0_norm = state_0 / np.linalg.norm(state_0)    # normalize initial state
    state_1_norm = state_1 / np.linalg.norm(state_1)    # normalized last state

    v = state_1_norm - state_0_norm
    v = np.reshape(v, (v.size, 1))
    v_dagger = np.reshape(v, (1, v.size))

    V_Vdagger = v @ v_dagger
    Vdagger_V = v_dagger @ v
    I = np.eye(2 ** num_of_qubits)

    A = I - 2 * V_Vdagger / Vdagger_V
    
    circuit_gate = Custom(matrix=A, target_qubits=list(range(0, num_of_qubits)))
    circuit_gate.matrix = A
    circuit_gate.name = name

    return circuit_gate
