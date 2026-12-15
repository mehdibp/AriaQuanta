# init, AriaQuanta.qml.gradients
#
# Same idea as qml.training (loss.py / optimizer.py):
#   base.py             -- GradientMethod / GradientTransform interfaces, registries, get_*/resolve_*
#   methods.py          -- every registered plug-in in one place:
#                          'parameter_shift', 'spsa' (methods), 'natural_gradient' (transform)
#   parameter_shift.py  -- generic estimators the plug-ins are built on (also usable on their own,
#   spsa.py                e.g. by VQE/QAOA): no models, no registries
#   natural_gradient.py
#   state_derivative.py -- exact |d_i psi> of a circuit's state (shared by the metric above and by
#                          the exact Gram-matrix gradient of qml.kernels.TrainableFidelityQuantumKernel)
# Importing methods.py is what registers them.

from .base import (
    DifferentiableModel,

    GradientMethod,
    GRADIENT_METHOD_REGISTRY,
    register_gradient_method,
    get_gradient_method,
    resolve_gradient_method,

    GradientTransform,
    GRADIENT_TRANSFORM_REGISTRY,
    register_gradient_transform,
    get_gradient_transform,
    resolve_gradient_transforms,
)

from .parameter_shift import (
    parameter_shift_gradient,
    parameter_shift_jacobian,
    parameter_shift_gradient_expectation,
)

from .spsa import (
    spsa_gradient,
    spsa_perturbation_schedule,
)

from .state_derivative import (
    state_derivatives,
)

from .natural_gradient import (
    fubini_study_metric,
    natural_gradient,
)

from .gradients import (
    ParameterShiftGradient,
    SPSAGradient,
    NaturalGradient,
    sample_jacobian,
    sample_metric,
)
