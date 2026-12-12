import json

import numpy as np
import pytest

from AriaQuanta.qml.encoding import angle_encoding
from AriaQuanta.qml.kernels import FidelityQuantumKernel
from AriaQuanta.qml.models.pegasos import PegasosQSVC


def make_kernel(**kwargs):
    return FidelityQuantumKernel(lambda x: angle_encoding(x), **kwargs)

@pytest.fixture
def blobs():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0.5, 0.15, (10, 2)), rng.normal(2.6, 0.15, (10, 2))])
    y = np.array([0] * 10 + [1] * 10)
    order = rng.permutation(20)
    return X[order], y[order]


# the algorithm ---------------------------------------------------------------------------------------------
def test_alphas_follow_the_kernelized_pegasos_update(blobs):
    # re-implementation of the pseudocode, driven by the same random stream
    X, y = blobs
    kernel, C, steps, seed = make_kernel(), 3.0, 200, 5
    model = PegasosQSVC(kernel, C=C, num_steps=steps, random_state=seed).fit(X, y)

    gram, labels, m = kernel.evaluate(X), np.where(y == 1, 1.0, -1.0), len(y)
    lam, rng, alphas = 1.0 / (C * m), np.random.default_rng(seed), np.zeros(m)
    for t in range(1, steps + 1):
        i = int(rng.integers(m))
        if labels[i] * np.sum(alphas * labels * gram[i]) / (lam * t) < 1:
            alphas[i] += 1
    np.testing.assert_array_equal(model.alphas_, alphas)
    np.testing.assert_allclose(model.coef_, alphas * labels / (lam * steps))

def test_decision_function_is_the_kernel_expansion(blobs):
    X, y = blobs
    kernel = make_kernel()
    model = PegasosQSVC(kernel, C=10.0, random_state=0).fit(X[:14], y[:14])
    np.testing.assert_allclose(model.decision_function(X[14:]), kernel.evaluate(X[14:], X[:14]) @ model.coef_)

def test_separates_easy_clusters(blobs):
    X, y = blobs
    model = PegasosQSVC(make_kernel(), C=10.0, random_state=0).fit(X[:14], y[:14])
    assert model.score(X[14:], y[14:]) == pytest.approx(1.0)
    np.testing.assert_array_equal(model.predict(X[14:]), y[14:])
    assert np.all(np.sign(model.decision_function(X[14:])) == np.where(y[14:] == 1, 1, -1))

def test_string_labels_and_class_order(blobs):
    X, y = blobs
    names = np.array(['low', 'high'])[y]                                      # classes_ sorted: ['high', 'low']
    model = PegasosQSVC(make_kernel(), C=10.0, random_state=0).fit(X, names)
    assert list(model.classes_) == ['high', 'low']
    np.testing.assert_array_equal(model.predict(X), names)

def test_reproducible_with_random_state(blobs):
    X, y = blobs
    make = lambda seed: PegasosQSVC(make_kernel(), num_steps=300, random_state=seed).fit(X, y).alphas_
    np.testing.assert_array_equal(make(1), make(1))
    assert not np.array_equal(make(1), make(2))

def test_support_are_the_samples_that_violated_the_margin(blobs):
    X, y = blobs
    model = PegasosQSVC(make_kernel(), C=10.0, random_state=0).fit(X, y)
    np.testing.assert_array_equal(model.support_, np.flatnonzero(model.alphas_ > 0))
    assert model.alphas_.sum() <= model.svm_params['num_steps']


# save / load -----------------------------------------------------------------------------------------------
def test_save_and_load_restore_the_model_exactly(blobs, tmp_path):
    X, y = blobs
    make = lambda: PegasosQSVC(make_kernel(), C=10.0, num_steps=400, random_state=1)
    model = make().fit(X[:14], y[:14])
    model.save(tmp_path / 'pegasos.json')
    fresh = make().load(tmp_path / 'pegasos.json')
    np.testing.assert_array_equal(fresh.alphas_, model.alphas_)
    np.testing.assert_allclose(fresh.decision_function(X[14:]), model.decision_function(X[14:]))

def test_strict_load_rejects_different_hyperparameters(blobs, tmp_path):
    X, y = blobs
    PegasosQSVC(make_kernel(), num_steps=100, random_state=0).fit(X, y).save(tmp_path / 'p.json')
    with pytest.raises(ValueError):
        PegasosQSVC(make_kernel(), num_steps=200, random_state=0).load(tmp_path / 'p.json')

def test_a_file_of_another_machine_type_is_rejected(blobs, tmp_path):
    pytest.importorskip('sklearn')
    from AriaQuanta.qml.models.qsvc import QSVC
    X, y = blobs
    QSVC(make_kernel()).fit(X, y).save(tmp_path / 'q.json')
    with pytest.raises(ValueError):
        PegasosQSVC(make_kernel()).load(tmp_path / 'q.json')


# validation --------------------------------------------------------------------------------------------------
def test_needs_exactly_two_classes(blobs):
    X, _ = blobs
    with pytest.raises(ValueError):
        PegasosQSVC(make_kernel()).fit(X, np.zeros(20))
    with pytest.raises(ValueError):
        PegasosQSVC(make_kernel()).fit(X, np.arange(20) % 3)

@pytest.mark.parametrize('kwargs, error', [(dict(num_steps=0), ValueError), (dict(num_steps=2.5), TypeError),
                                            (dict(num_steps=True), TypeError), (dict(C=0.0), ValueError)])
def test_invalid_hyperparameters_raise(kwargs, error):
    with pytest.raises(error):
        PegasosQSVC(make_kernel(), **kwargs)

def test_kernel_must_be_a_quantum_kernel():
    with pytest.raises(TypeError):
        PegasosQSVC(lambda x, y: x @ y.T)

def test_not_fitted_and_shape_errors(blobs):
    X, y = blobs
    with pytest.raises(RuntimeError):
        PegasosQSVC(make_kernel()).predict(X)
    with pytest.raises(RuntimeError):
        _ = PegasosQSVC(make_kernel()).alphas_
    fitted = PegasosQSVC(make_kernel(), random_state=0).fit(X, y)
    with pytest.raises(ValueError):
        fitted.predict(X[:, :1])
    with pytest.raises(ValueError):
        fitted.fit(X, y[:-1])
