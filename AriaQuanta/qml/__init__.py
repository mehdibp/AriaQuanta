# init, AriaQuanta.qml
#
# Layout, and where things go as QML support keeps growing (see the project progress
# report for the underlying math):
#
#   qml/
#     _shared.py        <- Items shared between other files and folders, such as validations and 
#                          Pauli matrices and the resolve_qubit_subsets function in Connectivity
#     encoding/         <- plain classical->quantum data maps, NO trainable parameters
#                          (basis, amplitude, angle, hamiltonian)
#     feature_map/      <- Havlicek-style structured encodings (Pauli/Z/ZZ/IQP), still data-only/no trainable 
#                          parameters, but distinguished by their specific "repeated H + diagonal Pauli evolution" 
#                          structure and their usual purpose (quantum kernels)
#     kernels/          <- quantum kernels k(x, y) built on a feature map (base.py: QuantumKernel,
#                          fidelity.py: FidelityQuantumKernel, compute_uncompute.py:
#                          ComputeUncomputeKernel). Data-only, nothing trainable here
#     ansatz/           <- trainable/variational circuits (hardware-efficient, data
#                          re-uploading -- the latter is a hybrid: data AND weights)
#     gradients/        <- everything about differentiating a model, in the same shape as training/:
#                          base.py (GradientMethod / GradientTransform + registries), and one file per
#                          method: parameter_shift.py, spsa.py, natural_gradient.py
#     training/         <- loss functions and optimizers (registries)
#     models/           <- QNN (forward only) and VQC (QNN + output map + loss + optimizer + gradients),
#                          plus the kernel machines (QuantumKernel + a Gram-matrix solver, shared logic in
#                          kernel_machine.py): QSVC / QSVR on scikit-learn, PegasosQSVC in pure numpy
#     circuits/         <- general PQC infrastructure                           (not yet implemented)
#
# Dependency direction:   models  -->  gradients / training / kernels / feature_map / ansatz  -->  aqc
#
# Each future sub-package gets its own __init__.py exporting its public names, mirroring how
# AriaQuanta.aqc / AriaQuanta.algorithms / AriaQuanta.backend are already organized.

from .encoding import (
    basis_encoding,
    amplitude_encoding,
    angle_encoding,
    hamiltonian_encoding,
    hamiltonian_matrix,
    uniform_superposition,
    qram_encoding,
)

from .feature_map import (
    pauli_feature_map,
    z_feature_map,
    zz_feature_map,
    iqp_feature_map,
)

from .kernels import (
    QuantumKernel,
    FidelityQuantumKernel,
    ComputeUncomputeKernel,
    ProjectedQuantumKernel,
    bloch_vectors,
    make_psd,
)

from .ansatz import (
    HardwareEfficientAnsatz,
    DataReUploadingAnsatz,
    EfficientSU2Ansatz,
)

from .gradients import (
    DifferentiableModel,

    GradientMethod,
    ParameterShiftGradient,
    SPSAGradient,
    GRADIENT_METHOD_REGISTRY,
    register_gradient_method,
    get_gradient_method,

    GradientTransform,
    NaturalGradient,
    GRADIENT_TRANSFORM_REGISTRY,
    register_gradient_transform,
    get_gradient_transform,

    parameter_shift_gradient,
    parameter_shift_jacobian,
    parameter_shift_gradient_expectation,
    spsa_gradient,
    spsa_perturbation_schedule,
    fubini_study_metric,
    natural_gradient,
)

from .training import (
    Loss,
    MSELoss,
    MAELoss,
    HingeLoss,
    BinaryCrossEntropyLoss,
    CategoricalCrossEntropyLoss,
    mse_loss,
    mae_loss,
    hinge_loss,
    binary_crossentropy_loss,
    categorical_crossentropy_loss,
    get_loss,

    Optimizer,
    GradientDescent,
    Adagrad,
    RMSProp,
    Adam,
    SPSA,
    get_optimizer,
)

from .models import (
    QNN,

    VQC,
    OutputMap,
    IdentityOutputMap,
    ZToProbabilityOutputMap,
    SoftmaxOutputMap,

    KernelMachine,
    SklearnSVMMachine,
    QSVC,
    QSVR,
    PegasosQSVC,

    save_params,
    load_params,
    read_params
)

from .diagnostics import (
    exact_expectation,
    local_z_hamiltonian,
    global_z_hamiltonian,
    GradientStatistics,
    gradient_statistics,
    BarrenPlateauScan,
    barren_plateau_scan,
    plot_barren_plateau,
)
