from .parameter_shift import (
    parameter_shift_gradient,
    parameter_shift_jacobian,
    parameter_shift_gradient_expectation,
)

from .spsa import (
    spsa_gradient,
    spsa_perturbation_schedule,
)

from .natural_gradient import (
    fubini_study_metric,
    natural_gradient,
)
