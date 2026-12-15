from .loss import (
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
    LOSS_REGISTRY,
    register_loss,
    get_loss,
)


from .optimizer import (
    Optimizer,
    GradientDescent,
    Adagrad,
    RMSProp,
    Adam,
    SPSA,
    OPTIMIZER_REGISTRY,
    register_optimizer,
    get_optimizer,
)

from .kernel_loss import (
    KernelLoss,
    KernelTargetAlignment,
    kernel_target_alignment,
    target_kernel,
    KERNEL_LOSS_REGISTRY,
    register_kernel_loss,
    get_kernel_loss,
)
