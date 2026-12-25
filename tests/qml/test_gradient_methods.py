import numpy as np
import pytest

from AriaQuanta.qml.gradients import (
    GradientMethod, ParameterShiftGradient, SPSAGradient, GradientTransform, NaturalGradient,
    GRADIENT_METHOD_REGISTRY, GRADIENT_TRANSFORM_REGISTRY,
    register_gradient_method, register_gradient_transform,
    get_gradient_method, get_gradient_transform,
)
from AriaQuanta.qml.gradients.spsa import spsa_perturbation_schedule
from AriaQuanta.qml.models.vqc import VQC, SoftmaxOutputMap
from AriaQuanta.qml.training.loss import CategoricalCrossEntropyLoss
from AriaQuanta.qml.training.optimizer import GradientDescent

N, REPS = 3, 2


@pytest.fixture
def toy_data():
    X = np.random.default_rng(7).uniform(0, np.pi, (6, N))
    return X, np.argmax(X, axis=1)

def make_vqc(ry_cx_ansatz, ry_feature_map, three_observables, **kwargs):
    kwargs.setdefault('optimizer', GradientDescent(learning_rate=0.1))
    return VQC(ry_feature_map(N), ry_cx_ansatz(N, REPS), three_observables, CategoricalCrossEntropyLoss(),
               output_map=SoftmaxOutputMap(2.5), random_state=0, num_of_iter_measure=10, **kwargs)


# registries --------------------------------------------------------------------------------------------------
def test_get_gradient_method_by_name_passes_keyword_arguments():
    assert isinstance(get_gradient_method('parameter_shift'), ParameterShiftGradient)
    method = get_gradient_method('spsa', c=0.1, gamma=0.2)
    assert isinstance(method, SPSAGradient) and method.c == 0.1 and method.gamma == 0.2

def test_get_gradient_method_unknown_name_raises():
    with pytest.raises(ValueError):
        get_gradient_method('nope')

def test_register_gradient_method_rejects_duplicate_names():
    with pytest.raises(ValueError):
        @register_gradient_method('spsa')
        class Another(GradientMethod):
            def jacobian(self, ansatz, forward_fn):
                return np.zeros((1, 1))

def test_all_shipped_methods_are_registered_and_are_gradient_methods():
    assert {'parameter_shift', 'spsa'} <= set(GRADIENT_METHOD_REGISTRY)
    assert all(issubclass(cls, GradientMethod) for cls in GRADIENT_METHOD_REGISTRY.values())

def test_get_gradient_transform_by_name_passes_keyword_arguments():
    transform = get_gradient_transform('natural_gradient', regularization=0.5)
    assert isinstance(transform, NaturalGradient) and transform.regularization == 0.5

def test_get_gradient_transform_unknown_name_raises():
    with pytest.raises(ValueError):
        get_gradient_transform('nope')

def test_register_gradient_transform_rejects_duplicate_names():
    with pytest.raises(ValueError):
        @register_gradient_transform('natural_gradient')
        class Another(GradientTransform):
            def __call__(self, gradient, ansatz, state_fns):
                return gradient

def test_all_shipped_transforms_are_registered_and_are_gradient_transforms():
    assert {'natural_gradient'} <= set(GRADIENT_TRANSFORM_REGISTRY)
    assert all(issubclass(cls, GradientTransform) for cls in GRADIENT_TRANSFORM_REGISTRY.values())


# the point of the design: a new method needs no change in VQC ----------------------------------------------------------
def test_a_new_gradient_method_plugs_into_vqc_without_touching_it(ry_cx_ansatz, ry_feature_map, three_observables, toy_data, exact_measurements):
    class OnesJacobian(GradientMethod):
        def __init__(self):
            self.batches = 0
            self.samples = 0
        def start_batch(self):
            self.batches += 1
        def jacobian(self, ansatz, forward_fn):
            self.samples += 1
            return np.ones((3, len(ansatz.params_names)))

    X, y = toy_data
    method = OnesJacobian()
    vqc = make_vqc(ry_cx_ansatz, ry_feature_map, three_observables, gradient_method=method)
    history = vqc.fit(X, y, epochs=2, batch_size=3, shuffle=False)
    assert method.batches == 2 * 2 and method.samples == 2 * 6                 # one start_batch per optimizer step, one call per sample
    assert len(history['loss']) == 2 and np.all(np.isfinite(history['loss']))

def test_vqc_gradient_is_the_chain_rule_on_the_method_jacobian(ry_cx_ansatz, ry_feature_map, three_observables, toy_data, exact_measurements):
    X, y = toy_data
    vqc = make_vqc(ry_cx_ansatz, ry_feature_map, three_observables)
    raw = vqc.qnn.forward_sample(X[0])
    d_loss = vqc.loss.gradient(vqc.output_map.forward(raw), np.array([y[0]], dtype=float)).reshape(-1)
    D = ParameterShiftGradient().jacobian(vqc.ansatz, lambda: vqc.qnn.forward_sample(X[0]))
    np.testing.assert_allclose(vqc._gradient_for_sample(X[0], y[0])[0], d_loss @ vqc.output_map.jacobian(raw) @ D, atol=1e-14)

def test_backward_has_shape_samples_by_outputs_by_params_and_leaves_weights_untouched(ry_cx_ansatz, ry_feature_map, three_observables, toy_data, exact_measurements):
    X, _ = toy_data
    vqc = make_vqc(ry_cx_ansatz, ry_feature_map, three_observables)
    theta = vqc.ansatz.params_values.copy()
    assert vqc.backward(X[:2]).shape == (2, 3, N * REPS)
    np.testing.assert_allclose(vqc.ansatz.params_values, theta)


# SPSAGradient ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('kwargs', [dict(c=0.0), dict(c=-1.0), dict(gamma=0.0), dict(gamma=-0.5)])
def test_spsa_gradient_validates_its_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        SPSAGradient(**kwargs)

def test_spsa_gradient_is_reproducible_with_a_seed(ry_cx_ansatz, ry_feature_map, three_observables, toy_data, exact_measurements):
    X, y = toy_data
    def one_run(seed):
        vqc = make_vqc(ry_cx_ansatz, ry_feature_map, three_observables, gradient_method=SPSAGradient(seed=seed))
        return vqc._gradient_for_sample(X[0], y[0])[0]
    np.testing.assert_array_equal(one_run(3), one_run(3))
    assert not np.allclose(one_run(3), one_run(4))

def test_spsa_perturbation_schedule_advances_once_per_batch(ry_cx_ansatz, ry_feature_map, three_observables, toy_data, exact_measurements):
    X, y = toy_data
    method = SPSAGradient(c=0.3, gamma=0.2, seed=0)
    assert method.current_c == 0.3                                             # usable before any start_batch()
    vqc = make_vqc(ry_cx_ansatz, ry_feature_map, three_observables, gradient_method=method)
    vqc.fit(X, y, epochs=1, batch_size=2, shuffle=False)                        # 3 batches
    assert method.current_c == pytest.approx(spsa_perturbation_schedule(2, c=0.3, gamma=0.2))
    vqc.fit(X, y, epochs=1, batch_size=2, shuffle=False)                        # warm start: the schedule keeps counting
    assert method.current_c == pytest.approx(spsa_perturbation_schedule(5, c=0.3, gamma=0.2))


# gradient transforms ------------------------------------------------------------------------------------------------------------
def test_transforms_are_applied_in_order_to_the_batch_gradient(ry_cx_ansatz, ry_feature_map, three_observables, toy_data, exact_measurements):
    class Scale(GradientTransform):
        def __init__(self, factor): self.factor = factor
        def __call__(self, gradient, ansatz, state_fns): return self.factor * gradient
    class Shift(GradientTransform):
        def __call__(self, gradient, ansatz, state_fns): return gradient + 1.0

    X, y = toy_data
    lr = 0.1
    reference = make_vqc(ry_cx_ansatz, ry_feature_map, three_observables)
    theta = reference.ansatz.params_values.copy()
    gradient = np.mean([reference._gradient_for_sample(x, label)[0] for x, label in zip(X, y)], axis=0)

    for transforms, expected_gradient in (([Scale(2.0), Shift()], 2.0 * gradient + 1.0), ([Shift(), Scale(2.0)], 2.0 * (gradient + 1.0))):
        vqc = make_vqc(ry_cx_ansatz, ry_feature_map, three_observables, gradient_transform=transforms)
        vqc.fit(X, y, epochs=1, shuffle=False)
        np.testing.assert_allclose(vqc.ansatz.params_values, theta - lr * expected_gradient, atol=1e-10)

def test_a_single_transform_does_not_need_a_list(ry_cx_ansatz, ry_feature_map, three_observables):
    vqc = make_vqc(ry_cx_ansatz, ry_feature_map, three_observables, gradient_transform=NaturalGradient())
    assert len(vqc.gradient_transforms) == 1 and isinstance(vqc.gradient_transforms[0], NaturalGradient)
    assert make_vqc(ry_cx_ansatz, ry_feature_map, three_observables).gradient_transforms == []

def test_transforms_can_be_given_by_registered_name(ry_cx_ansatz, ry_feature_map, three_observables):
    vqc = make_vqc(ry_cx_ansatz, ry_feature_map, three_observables, gradient_transform='natural_gradient')
    assert [type(t) for t in vqc.gradient_transforms] == [NaturalGradient]
    vqc = make_vqc(ry_cx_ansatz, ry_feature_map, three_observables, gradient_transform=['natural_gradient', NaturalGradient(0.5)])
    assert [type(t) for t in vqc.gradient_transforms] == [NaturalGradient, NaturalGradient]
    assert vqc.gradient_transforms[1].regularization == 0.5

def test_transform_receives_one_state_fn_per_batch_sample(ry_cx_ansatz, ry_feature_map, three_observables, toy_data, exact_measurements):
    seen = []
    class Recorder(GradientTransform):
        def __call__(self, gradient, ansatz, state_fns):
            seen.append([np.array(f(ansatz)) for f in state_fns])
            return gradient
    X, y = toy_data
    vqc = make_vqc(ry_cx_ansatz, ry_feature_map, three_observables, gradient_transform=Recorder(),
                   optimizer=GradientDescent(learning_rate=1e-12))
    vqc.fit(X, y, epochs=1, batch_size=4, shuffle=False)
    assert [len(b) for b in seen] == [4, 2]
    for state, x in zip(seen[0] + seen[1], X):                     # each callable is bound to its own sample
        np.testing.assert_allclose(state, vqc.qnn.build_circuit(x).run(), atol=1e-8)
