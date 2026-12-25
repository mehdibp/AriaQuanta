from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Type, Union

from AriaQuanta._utils import np
from AriaQuanta.aqc.ansatz import Ansatz


# -------------------------------------------------------------------------------------------
# The common interface of everything in AriaQuanta.qml.gradients that VQC.fit() can plug in --
# the same pattern as qml.training.loss (Loss) and qml.training.optimizer (Optimizer):
#
#   GradientMethod     how d(raw outputs)/d(theta) of ONE sample is obtained
#                      ('parameter_shift', 'spsa', ...)
#   GradientTransform  how a batch gradient is reshaped before the optimizer sees it
#                      ('natural_gradient', ...)
#
# Each concrete method/transform lives in its own file of this package (parameter_shift.py,
# spsa.py, natural_gradient.py), registers itself with @register_gradient_method /
# @register_gradient_transform, and is reachable by name through get_gradient_method(...) /
# get_gradient_transform(...) and the two registries below.
#
# Dependency direction:   models (QNN, VQC)  -->  gradients  -->  aqc
# This package knows nothing about models. What it receives is the trainable Ansatz plus plain
# callables that run whatever circuit the caller built around it.
#
# Adding a new method/transform: ONE new class (usually in its own file here), decorated with the
# matching register_* decorator, and exported from __init__.py. Nothing else changes -- no `if`
# on the method name anywhere (VQC just calls the interface).
# -------------------------------------------------------------------------------------------


# -------------------------------------------------------------------------------------------
class GradientMethod(ABC):
    """
    How the raw outputs of a circuit are differentiated with respect to its weights. It knows nothing
    about models or losses: VQC applies the chain rule to jacobian(), and backward() returns it.
    Stateful across calls if it needs to be (SPSA's decaying perturbation schedule), so one instance
    belongs to one training run.
    """
    name: str = ''

    def start_batch(self) -> None:
        """Called once before every optimizer step (i.e. before each batch). Hook for step-dependent state; no-op by default."""

    @abstractmethod
    def jacobian(self, ansatz: Ansatz, forward_fn: Callable[[], np.ndarray]) -> np.ndarray:
        """
        d(raw)/d(theta) of ONE sample, shape (K, P), obtained the way this method obtains derivatives.
        This is what QNN.backward / VQC.backward return.

        :param ansatz: The trainable circuit, bound to its current weights (and left that way).
        :param forward_fn: Callable() -> raw outputs (K,) at the ansatz's current parameters.
        """
        raise NotImplementedError


# -------------------------------------------------------------------------------------------
class GradientTransform(ABC):
    """
    Reshapes a batch gradient before it reaches the Optimizer. Works with any GradientMethod,
    and several can be chained in the order given (VQC(gradient_transform=[a, b]) applies a, then b).
    """
    name: str = ''

    @abstractmethod
    def __call__(self, gradient: np.ndarray, ansatz: Ansatz,
                 state_fns: Sequence[Callable[[Ansatz], np.ndarray]]) -> np.ndarray:
        """
        :param gradient: The batch-averaged gradient, shape (P,).
        :param ansatz: The trainable circuit, bound to its current weights.
        :param state_fns: One callable per sample of the batch, state_fn(ansatz) -> statevector of that sample's circuit.
        :return: The gradient to hand to the optimizer, shape (P,).
        """
        raise NotImplementedError


# -------------------------------------------------------------------------------------------
GRADIENT_METHOD_REGISTRY: Dict[str, Type[GradientMethod]] = {}

def register_gradient_method(name: str):
    def decorator(cls: Type[GradientMethod]) -> Type[GradientMethod]:
        if name in GRADIENT_METHOD_REGISTRY:
            raise ValueError("A gradient method named {!r} is already registered ({}).".format(name, GRADIENT_METHOD_REGISTRY[name].__name__))
        GRADIENT_METHOD_REGISTRY[name] = cls
        cls.name = name
        return cls
    return decorator

def get_gradient_method(name: str, **kwargs) -> GradientMethod:
    """Look up a registered gradient method by name and construct it, e.g. get_gradient_method('spsa', c=0.1)."""
    if name not in GRADIENT_METHOD_REGISTRY:
        raise ValueError("Unknown gradient method {!r}; available: {}.".format(name, sorted(GRADIENT_METHOD_REGISTRY)))
    return GRADIENT_METHOD_REGISTRY[name](**kwargs)


# -------------------------------------------------------------------------------------------
GRADIENT_TRANSFORM_REGISTRY: Dict[str, Type[GradientTransform]] = {}

def register_gradient_transform(name: str):
    def decorator(cls: Type[GradientTransform]) -> Type[GradientTransform]:
        if name in GRADIENT_TRANSFORM_REGISTRY:
            raise ValueError("A gradient transform named {!r} is already registered ({}).".format(name, GRADIENT_TRANSFORM_REGISTRY[name].__name__))
        GRADIENT_TRANSFORM_REGISTRY[name] = cls
        cls.name = name
        return cls
    return decorator

def get_gradient_transform(name: str, **kwargs) -> GradientTransform:
    """Look up a registered gradient transform by name and construct it, e.g. get_gradient_transform('natural_gradient', regularization=1e-2)."""
    if name not in GRADIENT_TRANSFORM_REGISTRY:
        raise ValueError("Unknown gradient transform {!r}; available: {}.".format(name, sorted(GRADIENT_TRANSFORM_REGISTRY)))
    return GRADIENT_TRANSFORM_REGISTRY[name](**kwargs)


# -------------------------------------------------------------------------------------------
# Used by VQC (and anything else that accepts "a name or an instance") -- so the name/instance/list
# handling lives here, next to the registries, not in the model.
# -------------------------------------------------------------------------------------------
def resolve_gradient_method(gradient_method: Union[str, GradientMethod]) -> GradientMethod:
    if isinstance(gradient_method, str):
        return get_gradient_method(gradient_method)
    if isinstance(gradient_method, GradientMethod):
        return gradient_method
    raise TypeError("'gradient_method' must be a GradientMethod instance or the name of a registered one, got {}.".format(type(gradient_method).__name__))

def resolve_gradient_transforms(gradient_transform: Optional[Union[str, GradientTransform, Sequence[Union[str, GradientTransform]]]]) -> List[GradientTransform]:
    if gradient_transform is None:
        return []

    items = [gradient_transform] if isinstance(gradient_transform, (str, GradientTransform)) else gradient_transform
    if not isinstance(items, (list, tuple)):
        raise TypeError("'gradient_transform' must be a GradientTransform, a registered name, or a list of them, got {}.".format(type(gradient_transform).__name__))

    transforms: List[GradientTransform] = []
    for item in items:
        if isinstance(item, str):
            transforms.append(get_gradient_transform(item))
        elif isinstance(item, GradientTransform):
            transforms.append(item)
        else:
            raise TypeError("'gradient_transform' entries must be GradientTransform instances or registered names, got {}.".format(type(item).__name__))
    return transforms
