from abc import ABC, abstractmethod
from typing import Dict, Type

from AriaQuanta.config import npnumpy


# -------------------------------------------------------------------------------------------
# Loss functions for TRAINING A KERNEL (qml.models.KernelTrainer) -- the counterpart of loss.py
# for models: a kernel loss is a function of a whole Gram matrix K and the labels y, not of
# per-sample predictions, so it lives in its own registry (same pattern as loss.py / optimizer.py:
# subclass, implement forward() and gradient(), decorate with @register_kernel_loss('name'),
# reach it with get_kernel_loss('name', **kwargs) / KERNEL_LOSS_REGISTRY).
#
# gradient() is the analytic d(loss)/d(K) (an N x N matrix). The trainer chains it with the
# derivative of the Gram matrix with respect to the kernel's parameters,
#     d(loss)/d(theta_i) = sum_jk  d(loss)/dK_jk * dK_jk/d(theta_i),
# so a kernel loss never needs to know how K depends on theta -- the same split as
# Loss.gradient() / the model Jacobian in VQC.
#
# Kernel-target alignment (Cristianini, Shawe-Taylor, Elisseeff & Kandola 2001; the centered
# version: Cortes, Mohri & Rostamizadeh 2012) measures how well a kernel's similarity structure
# matches the labels: A(K, y) = <K, Y>_F / (||K||_F ||Y||_F), with the "ideal kernel" Y_jk = +1 if
# samples j and k have the same label and -1 otherwise (for two classes exactly y y^T with
# y in {-1, +1}). A = 1 means K is proportional to the ideal kernel; no SVM is trained, which is
# what makes it a cheap, solver-free objective for kernel learning.
# -------------------------------------------------------------------------------------------


def target_kernel(y) -> npnumpy.ndarray:
    """The ideal kernel Y of a label vector: +1 where two samples share a label, -1 where they do not. Shape (N, N)."""
    y = _validate_labels(y)
    return npnumpy.where(y[:, None] == y[None, :], 1.0, -1.0)


# -------------------------------------------------------------------------------------------
class KernelLoss(ABC):
    """
    Base class of every kernel loss. A KernelLoss instance is callable: `my_loss(K, y) -> float`,
    the value to MINIMIZE. Subclasses implement forward() and gradient().
    """
    name: str = ''

    def __call__(self, kernel_matrix, y) -> float:
        kernel_matrix, y = self._validate(kernel_matrix, y)
        return self.forward(kernel_matrix, y)

    def gradient_of(self, kernel_matrix, y) -> npnumpy.ndarray:
        """Validated d(loss)/d(K), shape (N, N) -- what the trainer calls."""
        kernel_matrix, y = self._validate(kernel_matrix, y)
        return self.gradient(kernel_matrix, y)

    @abstractmethod
    def forward(self, kernel_matrix: npnumpy.ndarray, y: npnumpy.ndarray) -> float:
        """The scalar loss of a Gram matrix K (N x N, symmetric) against labels y (N,)."""
        raise NotImplementedError

    @abstractmethod
    def gradient(self, kernel_matrix: npnumpy.ndarray, y: npnumpy.ndarray) -> npnumpy.ndarray:
        """Analytic d(loss)/d(K), same shape as K."""
        raise NotImplementedError

    @staticmethod
    def _validate(kernel_matrix, y):
        kernel_matrix = npnumpy.asarray(kernel_matrix, dtype=float)
        if kernel_matrix.ndim != 2 or kernel_matrix.shape[0] != kernel_matrix.shape[1]:
            raise ValueError("'kernel_matrix' must be a square matrix, got shape {}.".format(kernel_matrix.shape))
        if not npnumpy.all(npnumpy.isfinite(kernel_matrix)):
            raise ValueError("'kernel_matrix' contains NaN or Inf values.")
        y = _validate_labels(y)
        if y.shape[0] != kernel_matrix.shape[0]:
            raise ValueError("'y' must have one label per row of the kernel matrix ({}), got {}.".format(kernel_matrix.shape[0], y.shape[0]))
        return kernel_matrix, y


KERNEL_LOSS_REGISTRY: Dict[str, Type[KernelLoss]] = {}

def register_kernel_loss(name: str):
    def decorator(cls: Type[KernelLoss]) -> Type[KernelLoss]:
        if name in KERNEL_LOSS_REGISTRY:
            raise ValueError("A kernel loss named {!r} is already registered ({}).".format(name, KERNEL_LOSS_REGISTRY[name].__name__))
        KERNEL_LOSS_REGISTRY[name] = cls
        cls.name = name
        return cls
    return decorator

def get_kernel_loss(name: str, **kwargs) -> KernelLoss:
    """Look up a registered kernel loss by name and construct it, e.g. get_kernel_loss('target_alignment', centered=True)."""
    if name not in KERNEL_LOSS_REGISTRY:
        raise ValueError("Unknown kernel loss {!r}; available: {}.".format(name, sorted(KERNEL_LOSS_REGISTRY)))
    return KERNEL_LOSS_REGISTRY[name](**kwargs)


# -------------------------------------------------------------------------------------------
@register_kernel_loss('target_alignment')
class KernelTargetAlignment(KernelLoss):
    """
    Negative kernel-target alignment, loss = -A(K, y), A = <K, Y>_F / (||K||_F ||Y||_F) in [-1, 1]
    (Y = target_kernel(y)). Minimizing it makes the kernel agree with the labels.

    :param centered: If True, use the centered alignment of Cortes et al. (2012): K and Y are
                    replaced by H K H and H Y H with H = I - 11^T / N, which removes the constant
                    component that dominates a kernel whose entries are all large and is the
                    version with better theoretical guarantees. Undefined (ValueError) for a
                    constant kernel matrix, whose centered version is zero.

    The labels must contain at least two different classes (with a single class, Y is constant and
    the centered target is zero).
    """

    def __init__(self, centered: bool = False) -> None:
        self.centered = bool(centered)

    def forward(self, kernel_matrix: npnumpy.ndarray, y: npnumpy.ndarray) -> float:
        return -self._alignment_and_gradient(kernel_matrix, y, need_gradient=False)[0]

    def gradient(self, kernel_matrix: npnumpy.ndarray, y: npnumpy.ndarray) -> npnumpy.ndarray:
        return -self._alignment_and_gradient(kernel_matrix, y, need_gradient=True)[1]

    # ------------------------------------------------------------
    def _alignment_and_gradient(self, kernel_matrix, y, need_gradient):
        _check_two_classes(y)
        n = kernel_matrix.shape[0]
        target = target_kernel(y)
        projector = None
        if self.centered:
            projector = npnumpy.eye(n) - 1.0 / n                                 # H, symmetric and idempotent
            kernel_matrix = projector @ kernel_matrix @ projector
            target = projector @ target @ projector

        kernel_norm = float(npnumpy.linalg.norm(kernel_matrix))
        target_norm = float(npnumpy.linalg.norm(target))
        if kernel_norm < 1e-12 or target_norm < 1e-12:
            raise ValueError("The kernel-target alignment is undefined: the (centered) kernel matrix is constant (norm {:.3g}).".format(kernel_norm))

        inner = float(npnumpy.sum(kernel_matrix * target))
        alignment = inner / (kernel_norm * target_norm)
        if not need_gradient:
            return alignment, None

        # dA/dK = Y / (||K|| ||Y||) - A K / ||K||^2  ;  through the centering: H (dA/dK_c) H
        gradient = target / (kernel_norm * target_norm) - alignment * kernel_matrix / kernel_norm ** 2
        if projector is not None:
            gradient = projector @ gradient @ projector
        return alignment, gradient


# -------------------------------------------------------------------------------------------
def kernel_target_alignment(kernel_matrix, y, centered: bool = False) -> float:
    """The alignment A(K, y) itself, in [-1, 1] -- larger is better (the trainer minimizes -A). A convenience metric."""
    loss = KernelTargetAlignment(centered=centered)
    return -loss(kernel_matrix, y)


# helpers ------------------------------------------------------------------------------------
def _validate_labels(y) -> npnumpy.ndarray:
    y = npnumpy.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.reshape(-1)
    if y.ndim != 1:
        raise ValueError("'y' must be a 1-D array of labels, got shape {}.".format(y.shape))
    if y.size == 0:
        raise ValueError("'y' must contain at least one label.")
    return y

def _check_two_classes(y) -> None:
    if npnumpy.unique(y).size < 2:
        raise ValueError("Kernel-target alignment needs at least 2 different classes in 'y', got only {!r}.".format(y[0]))
