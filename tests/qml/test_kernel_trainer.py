import numpy as np
import pytest

from AriaQuanta.qml.ansatz import DataReUploadingAnsatz
from AriaQuanta.qml.kernels import TrainableFidelityQuantumKernel
from AriaQuanta.qml.models.kernel_trainer import KernelTrainer
from AriaQuanta.qml.training import Adam, GradientDescent, SPSA, KernelLoss, KernelTargetAlignment, kernel_target_alignment


@pytest.fixture
def data():
    X = np.random.default_rng(0).uniform(0, np.pi, (16, 2))
    return X, (X[:, 0] + X[:, 1] > np.pi).astype(int)

def make_kernel(seed=0, reps=2):
    return TrainableFidelityQuantumKernel(DataReUploadingAnsatz(n_features=2, reps=reps), random_state=seed)


# the gradient the trainer follows ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('centered', [False, True])
def test_exact_gradient_matches_finite_differences_of_the_loss(data, centered):
    X, y = data
    kernel, loss = make_kernel(1), KernelTargetAlignment(centered=centered)
    trainer = KernelTrainer(kernel, loss=loss)
    value, gradient = trainer._loss_and_gradient(X[:10], y[:10])
    assert value == pytest.approx(loss(kernel.evaluate(X[:10]), y[:10]))

    theta, h = kernel.params_values, 1e-6
    for i in range(theta.size):
        plus, minus = theta.copy(), theta.copy()
        plus[i] += h
        minus[i] -= h
        kernel.set_params_values(plus)
        loss_plus = loss(kernel.evaluate(X[:10]), y[:10])
        kernel.set_params_values(minus)
        loss_minus = loss(kernel.evaluate(X[:10]), y[:10])
        assert gradient[i] == pytest.approx((loss_plus - loss_minus) / (2 * h), abs=1e-7)

def test_the_gradient_step_leaves_the_kernel_at_the_stepped_weights(data):
    X, y = data
    kernel = make_kernel(1)
    trainer = KernelTrainer(kernel, optimizer=GradientDescent(learning_rate=0.1))
    theta = kernel.params_values
    _, gradient = trainer._loss_and_gradient(X, y)
    trainer.fit(X, y, epochs=1, shuffle=False)                           # one full-batch step
    np.testing.assert_allclose(kernel.params_values, theta - 0.1 * gradient, atol=1e-12)


# training ----------------------------------------------------------------------------------------------------------------------------------------
def test_exact_training_improves_the_alignment(data):
    X, y = data
    kernel = make_kernel(0)
    before = kernel_target_alignment(kernel.evaluate(X), y)
    history = KernelTrainer(kernel, optimizer=Adam(learning_rate=0.1)).fit(X, y, epochs=12, batch_size=8, random_state=0)
    after = kernel_target_alignment(kernel.evaluate(X), y)
    assert len(history['loss']) == 12
    assert after > before + 0.1
    assert history['loss'][-1] < history['loss'][0]

def test_centered_alignment_training_improves_the_centered_alignment(data):
    X, y = data
    kernel = make_kernel(3)
    before = kernel_target_alignment(kernel.evaluate(X), y, centered=True)
    KernelTrainer(kernel, loss=KernelTargetAlignment(centered=True)).fit(X, y, epochs=12, batch_size=8, random_state=0)
    assert kernel_target_alignment(kernel.evaluate(X), y, centered=True) > before + 0.1

def test_spsa_training_improves_the_alignment(data):
    X, y = data
    kernel = make_kernel(0)
    before = kernel_target_alignment(kernel.evaluate(X), y)
    trainer = KernelTrainer(kernel, optimizer=SPSA(a=0.5, A=5), gradient_method='spsa', random_state=0)
    trainer.fit(X, y, epochs=25, batch_size=8, random_state=0)
    assert kernel_target_alignment(kernel.evaluate(X), y) > before + 0.02

def test_spsa_with_a_shot_noise_kernel_runs(data):
    X, y = data
    kernel = TrainableFidelityQuantumKernel(DataReUploadingAnsatz(n_features=2, reps=2), shots=200, random_state=0)
    history = KernelTrainer(kernel, optimizer=SPSA(a=0.5, A=5), gradient_method='spsa', random_state=0).fit(X, y, epochs=3, batch_size=8, random_state=0)
    assert np.all(np.isfinite(history['loss']))

def test_training_is_reproducible_with_seeds(data):
    X, y = data
    def run():
        kernel = make_kernel(2)
        KernelTrainer(kernel, random_state=1).fit(X, y, epochs=3, batch_size=8, random_state=5)
        return kernel.params_values
    np.testing.assert_allclose(run(), run())

def test_fit_is_a_warm_start_and_stores_the_history(data):
    X, y = data
    trainer = KernelTrainer(make_kernel(0))
    first = trainer.fit(X, y, epochs=2, batch_size=8, random_state=0)
    second = trainer.fit(X, y, epochs=2, batch_size=8, random_state=0)
    assert trainer.history is second
    assert second['loss'][0] < first['loss'][0]                           # continues from the trained weights, not from scratch

def test_the_trained_kernel_feeds_a_qsvc(data):
    pytest.importorskip('sklearn')
    from AriaQuanta.qml.models.qsvc import QSVC
    X, y = data
    kernel = make_kernel(0)
    KernelTrainer(kernel).fit(X, y, epochs=12, batch_size=8, random_state=0)
    qsvc = QSVC(kernel, C=10.0).fit(X, y)
    assert qsvc.score(X, y) > 0.8

def test_single_class_batches_are_skipped_and_counted(data):
    X, _ = data
    y = np.array([0] * 12 + [1] * 4)                                      # unshuffled batches of 8: the first is a single class, the second mixed
    trainer = KernelTrainer(make_kernel(0))
    history = trainer.fit(X, y, epochs=2, batch_size=8, shuffle=False)
    assert trainer.skipped_batches_ == 2
    assert len(history['loss']) == 2 and np.all(np.isfinite(history['loss']))

def test_all_batches_single_class_raises(data):
    X, _ = data
    y = np.array([0] * 8 + [1] * 8)                                       # unshuffled batches of 8: both batches are a single class
    with pytest.raises(ValueError):
        KernelTrainer(make_kernel(0)).fit(X, y, epochs=1, batch_size=8, shuffle=False)

def test_one_class_data_raises(data):
    X, _ = data
    with pytest.raises(ValueError):
        KernelTrainer(make_kernel(0)).fit(X, np.zeros(16), epochs=1)


# loss / optimizer / persistence --------------------------------------------------------------------------------------------------------------------
def test_loss_and_optimizer_can_be_given_by_name_or_defaulted():
    trainer = KernelTrainer(make_kernel(0), loss='target_alignment', optimizer='sgd')
    assert isinstance(trainer.loss, KernelTargetAlignment) and isinstance(trainer.optimizer, GradientDescent)
    default = KernelTrainer(make_kernel(0))
    assert isinstance(default.optimizer, Adam) and default.optimizer.learning_rate == 0.1

def test_evaluate_is_the_loss_of_the_current_weights(data):
    X, y = data
    kernel = make_kernel(0)
    assert KernelTrainer(kernel).evaluate(X, y) == pytest.approx(-kernel_target_alignment(kernel.evaluate(X), y))

def test_save_and_load_restore_the_weights_and_history(data, tmp_path):
    X, y = data
    trainer = KernelTrainer(make_kernel(0))
    trainer.fit(X, y, epochs=2, batch_size=8, random_state=0)
    path = tmp_path / 'kernel.json'
    trainer.save(path)

    fresh = KernelTrainer(make_kernel(9))
    fresh.load(path)
    np.testing.assert_array_equal(fresh.kernel.params_values, trainer.kernel.params_values)
    assert fresh.history['loss'] == trainer.history['loss']
    np.testing.assert_allclose(fresh.kernel.evaluate(X[:4]), trainer.kernel.evaluate(X[:4]))


# validation ------------------------------------------------------------------------------------------------------------------------------------------
def test_constructor_validation():
    kernel = make_kernel(0)
    with pytest.raises(TypeError):
        KernelTrainer('kernel')
    with pytest.raises(ValueError):
        KernelTrainer(kernel, gradient_method='adjoint')
    with pytest.raises(ValueError):
        KernelTrainer(kernel, spsa_c=0.0)
    with pytest.raises(ValueError):
        KernelTrainer(kernel, loss='nope')
    with pytest.raises(TypeError):
        KernelTrainer(kernel, loss=3)
    with pytest.raises(TypeError):
        KernelTrainer(kernel, optimizer=3)

def test_fit_input_validation(data):
    X, y = data
    trainer = KernelTrainer(make_kernel(0))
    with pytest.raises(ValueError):
        trainer.fit(X[0], y)                       # X must be 2-D
    with pytest.raises(ValueError):
        trainer.fit(X, y[:-1])
    with pytest.raises(ValueError):
        trainer.fit(X, y, batch_size=1)            # a Gram matrix needs two samples
    with pytest.raises(ValueError):
        trainer.fit(X, y, batch_size=17)
    with pytest.raises(ValueError):
        trainer.fit(X, y, epochs=0)
