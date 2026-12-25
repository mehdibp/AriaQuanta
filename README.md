# AriaQuanta

**A Python-based quantum computing and quantum machine learning framework.**

AriaQuanta is an open-source Python library designed to explore quantum computation and quantum machine learning through a modular, NumPy-based architecture. It provides tools for constructing and simulating quantum circuits, implementing quantum algorithms, modeling quantum noise, and developing variational quantum machine learning models and quantum kernel methods.

The project aims to provide a flexible foundation for quantum computing research and experimentation, with an emphasis on modularity, extensibility, and clarity.

## ✨ Features

### Quantum Computing

- **Qubits and Quantum States:** Create and manipulate individual and multi-qubit quantum states.
- **Quantum Gates:** A collection of single-qubit, multi-qubit, controlled, and custom quantum gates.
- **Quantum Circuits:** Build and execute quantum circuits using an intuitive circuit interface.
- **Circuit Transforms:** Qiskit-like `inverse`, `reverse_ops`, `reverse_bits`, `repeat`, `power`, `control` and `compose`.
- **Statevector Simulation:** Simulate quantum circuits and obtain measurement statistics.
- **Density Matrix Simulation:** Support for density-matrix representations and quantum noise channels.
- **Noise Models:** Built-in bit-flip, phase-flip, and depolarizing noise models.
- **Visualization:** Visualize quantum circuits and measurement results.

### Quantum Algorithms

AriaQuanta includes implementations of several fundamental and variational quantum algorithms:

- Deutsch–Jozsa Algorithm
- Grover's Search Algorithm
- Quantum Fourier Transform (QFT) and Inverse QFT
- Quantum Phase Estimation (QPE)
- Variational Quantum Eigensolver (VQE)
- Quantum Approximate Optimization Algorithm (QAOA)
- Hamiltonian-based operations and expectation-value calculations

### Quantum Machine Learning

The QML module provides building blocks for designing and training parameterized quantum circuits (PQCs), hybrid quantum-classical models, and quantum kernel methods.

- **Data Encoding:** Basis, amplitude, angle, Hamiltonian, uniform superposition, and QRAM-based encoding.
- **Quantum Feature Maps:** Pauli, Z, ZZ, and IQP feature maps.
- **Parameterized Circuits:** Hardware-efficient and data re-uploading ansätze.
- **Gradient Estimation:** Parameter-shift rule, Simultaneous Perturbation Stochastic Approximation (SPSA), and the quantum natural gradient.
- **Optimization:** Gradient Descent, Adagrad, RMSProp, Adam, and SPSA optimizers.
- **Loss Functions:** MSE, MAE, Hinge, Binary Cross-Entropy, and Categorical Cross-Entropy.
- **Quantum Models:** Variational Quantum Classifier (VQC) with configurable output mappings.
- **Diagnostics:** Gradient statistics and barren plateau analysis.

### Quantum Kernels and Quantum Support Vector Machines

- **Quantum Kernels:** Fidelity kernel (statevector shortcut), compute–uncompute kernel (the circuit a QPU would run), projected quantum kernel (Huang et al., 2021), and a trainable fidelity kernel — all with optional finite-shot noise.
- **Kernel Machines:** `QSVC` and `QSVR` (scikit-learn SVMs on a precomputed quantum Gram matrix, with probability calibration) and `PegasosQSVC` (a pure-NumPy kernelized Pegasos solver).
- **Kernel Training:** `KernelTrainer` optimizes the weights of a trainable kernel against kernel-target alignment (plain or centered), with an exact Gram-matrix gradient or SPSA.
- **Kernel Diagnostics:** Exponential-concentration scans, effective dimension, model complexity, and the geometric difference of Huang et al. against classical reference kernels.

See the [quantum kernels guide](docs/quantum_kernels.md) and the runnable [examples](docs/examples).

## 🏗️ Project Structure

The codebase is organized into independent modules:

```text
AriaQuanta/
│
├── algorithms/             # Quantum algorithms
│
├── aqc/                    # Core quantum computing framework
│   ├── gatelibrary/        # Quantum gate implementations
│   ├── circuit.py          # Quantum circuit construction and execution
│   ├── transforms.py       # Gate-level transforms behind Circuit.inverse / control / compose ...
│   ├── qubit.py            # Qubit and multi-qubit states
│   ├── noise.py            # Quantum noise models
│   ├── measure.py          # Measurement operations
│   ├── hamiltonian.py
│   └── visualization.py
│
├── backend/                # Simulation backend
│   ├── simulator.py
│   ├── job.py
│   └── result.py
│
├── qml/                    # Quantum machine learning
│   ├── encoding/
│   ├── feature_map/
│   ├── kernels/            # Quantum kernels (fidelity, compute-uncompute, projected, trainable)
│   ├── ansatz/
│   ├── gradients/
│   ├── training/           # Losses (incl. kernel-target alignment) and optimizers
│   ├── models/             # QNN, VQC, QSVC, QSVR, PegasosQSVC, KernelTrainer
│   └── diagnostics/        # Barren plateaus and kernel diagnostics
│
├── config.py               # Runtime and computation settings
└── _utils.py               # Shared utilities

docs/                       # Guides
examples/                   # Runnable example scripts
tests/                      # Test suite (pytest)
```

## 🚀 Getting Started

### Requirements

- Python 3.9+
- NumPy
- SciPy
- Matplotlib

Optional dependencies:

- scikit-learn for `QSVC` and `QSVR` (their SVM solver). `PegasosQSVC` and everything else do not need it.
- CuPy for GPU acceleration.
- tqdm for simulation progress bars.
- Qiskit, only to run the cross-checks of the test suite (`pytest -m qiskit`).

### Installation

Clone the repository:

```bash
git clone https://github.com/mehdibp/AriaQuanta.git
cd AriaQuanta
```

Install the required dependencies:

```bash
pip install numpy scipy matplotlib
pip install scikit-learn   # optional: QSVC / QSVR
```

For GPU acceleration, install a CuPy version compatible with your CUDA environment.

> Note: The repository currently provides the source code rather than a published pip package. Import AriaQuanta from its parent directory after making the source package available on your Python path.

### Example: Building and Simulating a Quantum Circuit

The following example creates a two-qubit Bell state using a Hadamard gate and a controlled-X gate, then simulates its measurement statistics.

```python
from AriaQuanta.aqc import Circuit
from AriaQuanta.aqc.gatelibrary import H, CX
from AriaQuanta.backend import Simulator

# Create a two-qubit circuit
qc = Circuit(2)

# Prepare a Bell state
qc | H(0) | CX(0, 1)

# Run the simulation
simulator = Simulator()
result = simulator.simulate(
    circuit=qc,
    iterations=1000
)

# Obtain measurement statistics
counts, probabilities = result.count()

print("Counts:", counts)
print("Probabilities:", probabilities)
```

The expected measurement outcomes are approximately:

```text
|00> : 50%
|11> : 50%
|01> :  0%
|10> :  0%
```

## ⚙️ Computational Configuration

AriaQuanta supports configurable CPU/GPU execution through its configuration module.

```python
from AriaQuanta.config import Config

# Enable GPU acceleration when CuPy is available
Config.set_use_gpu(True)

# Check GPU availability and status
print(Config.gpu_info())
```

CPU execution is available by default. GPU acceleration requires a compatible CuPy installation.

The simulator currently supports local execution. HPC, Cloud, and QPU hardware configurations are declared but are not yet implemented.

## 🧪 Tests

```bash
pip install pytest
pytest                 # whole suite
pytest -m "not slow"   # skip the long-running tests
```

The examples in `docs/examples` are smoke-tested by `tests/test_examples.py`.

## 🔬 Project Status

AriaQuanta is an actively evolving research and development project. Its core quantum computing framework and several quantum algorithms are implemented, while the quantum machine learning module continues to expand.

Some advanced capabilities, particularly large-scale simulation and hardware integration, remain areas for further development.

Contributions, suggestions, and discussions are welcome.

## 📄 License

AriaQuanta is released under the GNU General Public License v3.0 — see [LICENSE.txt](LICENSE.txt).

## 👨‍💻 Authors

**Mehdi Bakhshipoor** ----- [@mehdibp](https://github.com/mehdibp)
