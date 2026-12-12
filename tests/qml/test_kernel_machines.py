import json
import warnings

import numpy as np
import pytest

pytest.importorskip('sklearn')
from sklearn.svm import SVC, SVR

from AriaQuanta.qml.encoding import angle_encoding
from AriaQuanta.qml.feature_map import zz_feature_map
from AriaQuanta.qml.kernels import FidelityQuantumKernel
from AriaQuanta.qml.models.kernel_machine import KernelMachine
from AriaQuanta.qml.models.qsvc import QSVC
from AriaQuanta.qml.models.qsvr import QSVR


def make_kernel(**kwargs):
    return FidelityQuantumKernel(lambda x: angle_encoding(x), **kwargs)


@pytest.fixture
def blobs():
    """Two well-separated clusters in [0, pi]^2."""
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0.5, 0.15, (10, 2)), rng.normal(2.6, 0.15, (10, 2))])
    y = np.array([0] * 10 + [1] * 10)
    order = rng.permutation(20)
    return X[order], y[order]

@pytest.fixture
def blobs3():
    rng = np.random.default_rng(1)
    centers = np.array([[0.4, 0.4], [2.7, 0.4], [1.5, 2.7]])
    X = np.vstack([rng.normal(c, 0.12, (6, 2)) for c in centers])
    y = np.repeat([0, 1, 2], 6)
    return X, y


# QSVC ----------------------------------------------------------------------------------------------
def test_qsvc_matches_sklearn_svc_on_the_same_gram_matrix(blobs):
    X, y = blobs
    kernel = make_kernel()
    qsvc = QSVC(kernel, C=10.0).fit(X[:14], y[:14])
    reference = SVC(kernel='precomputed', C=10.0).fit(kernel.evaluate(X[:14]), y[:14])
    np.testing.assert_array_equal(qsvc.predict(X[14:]), reference.predict(kernel.evaluate(X[14:], X[:14])))
    np.testing.assert_allclose(qsvc.decision_function(X[14:]), reference.decision_function(kernel.evaluate(X[14:], X[:14])))

def test_qsvc_separates_easy_clusters(blobs):
    X, y = blobs
    qsvc = QSVC(make_kernel(), C=10.0).fit(X[:14], y[:14])
    assert qsvc.score(X[14:], y[14:]) == pytest.approx(1.0)
    assert qsvc.score(X[14:], y[14:]) == pytest.approx(np.mean(qsvc.predict(X[14:]) == y[14:]))

def test_qsvc_multiclass_and_string_labels(blobs3):
    X, y = blobs3
    names = np.array(['a', 'b', 'c'])[y]
    qsvc = QSVC(make_kernel(), C=10.0).fit(X, names)
    assert list(qsvc.classes_) == ['a', 'b', 'c']
    assert qsvc.score(X, names) == pytest.approx(1.0)
    assert qsvc.decision_function(X).shape[0] == X.shape[0]

def test_qsvc_binary_probabilities(blobs):
    X, y = blobs
    qsvc = QSVC(make_kernel(), C=10.0, probability=True, random_state=0).fit(X[:14], y[:14])
    proba = qsvc.predict_proba(X[14:])
    assert proba.shape == (6, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert np.all(proba >= 0) and np.all(proba <= 1)
    np.testing.assert_array_equal(qsvc.classes_[np.argmax(proba, axis=1)], qsvc.predict(X[14:]))     # columns follow classes_

def test_qsvc_multiclass_probabilities(blobs3):
    X, y = blobs3
    qsvc = QSVC(make_kernel(), C=10.0, probability=True, random_state=0).fit(X, y)
    proba = qsvc.predict_proba(X)
    assert proba.shape == (18, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    np.testing.assert_array_equal(np.argmax(proba, axis=1), qsvc.predict(X))

def test_probability_calibration_is_reproducible_with_random_state(blobs):
    X, y = blobs
    make = lambda seed: QSVC(make_kernel(), C=10.0, probability=True, random_state=seed).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(make(3), make(3))

def test_probability_does_not_trigger_scikit_learn_deprecation_warnings(blobs):
    # scikit-learn >= 1.9 deprecates SVC(probability=...): QSVC must not pass it on, with or without calibration
    X, y = blobs
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        QSVC(make_kernel(), C=10.0).fit(X, y)
        QSVC(make_kernel(), C=10.0, probability=True, random_state=0).fit(X, y).predict_proba(X)

def test_probability_needs_two_samples_per_class(blobs):
    X, y = blobs
    y_rare = y.copy()
    y_rare[np.flatnonzero(y == 1)[1:]] = 0                                   # a single sample of class 1 left
    with pytest.raises(ValueError):
        QSVC(make_kernel(), probability=True).fit(X, y_rare)

def test_probability_validation():
    with pytest.raises(ValueError):
        QSVC(make_kernel(), calibration_folds=1)
    with pytest.raises(ValueError):
        QSVC(make_kernel(), probability=True, decision_function_shape='ovo')

def test_predict_proba_needs_probability_true(blobs):
    X, y = blobs
    with pytest.raises(ValueError):
        QSVC(make_kernel()).fit(X, y).predict_proba(X)

def test_fitted_attributes_and_shapes(blobs):
    X, y = blobs
    qsvc = QSVC(make_kernel(), C=10.0).fit(X, y)
    assert qsvc.gram_matrix_.shape == (20, 20)
    assert qsvc.n_features_in_ == 2
    assert qsvc.support_.size == qsvc.n_support_.sum()
    assert qsvc.predict(X[:3]).shape == (3,)

def test_shot_noise_kernel_can_still_train(blobs):
    X, y = blobs
    qsvc = QSVC(make_kernel(shots=50, random_state=0), C=10.0).fit(X, y)
    assert qsvc.score(X, y) >= 0.9


# QSVR ---------------------------------------------------------------------------------------------------
def test_qsvr_fits_a_function_in_the_kernels_feature_space():
    # one RY-encoded feature: k(x, y) = (1 + cos(x - y)) / 2, whose feature space contains cos(x) exactly
    X = np.linspace(0, np.pi, 25).reshape(-1, 1)
    y = np.cos(X[:, 0])
    qsvr = QSVR(make_kernel(), C=1000.0, epsilon=1e-3).fit(X, y)
    X_new = np.linspace(0.1, 3.0, 9).reshape(-1, 1)
    np.testing.assert_allclose(qsvr.predict(X_new), np.cos(X_new[:, 0]), atol=0.02)
    assert qsvr.score(X_new, np.cos(X_new[:, 0])) > 0.99

def test_qsvr_matches_sklearn_svr_on_the_same_gram_matrix():
    X = np.linspace(0, 3, 12).reshape(-1, 1)
    y = np.sin(X[:, 0])
    kernel = make_kernel()
    qsvr = QSVR(kernel, C=5.0, epsilon=0.05).fit(X, y)
    reference = SVR(kernel='precomputed', C=5.0, epsilon=0.05).fit(kernel.evaluate(X), y)
    X_new = np.array([[0.3], [1.7]])
    np.testing.assert_allclose(qsvr.predict(X_new), reference.predict(kernel.evaluate(X_new, X)))


# save / load -----------------------------------------------------------------------------------------------
def test_save_and_load_restore_the_model_bit_for_bit(blobs, tmp_path):
    X, y = blobs
    model = QSVC(make_kernel(), C=10.0).fit(X[:14], y[:14])
    path = tmp_path / 'sub' / 'qsvc.json'
    model.save(path)

    fresh = QSVC(make_kernel(), C=10.0)
    assert fresh.load(path) is fresh
    np.testing.assert_array_equal(fresh.gram_matrix_, model.gram_matrix_)
    np.testing.assert_array_equal(fresh.predict(X[14:]), model.predict(X[14:]))
    np.testing.assert_allclose(fresh.decision_function(X[14:]), model.decision_function(X[14:]))

def test_save_and_load_restore_the_probability_calibration(blobs, tmp_path):
    X, y = blobs
    make = lambda: QSVC(make_kernel(), C=10.0, probability=True, random_state=2)
    model = make().fit(X[:14], y[:14])
    model.save(tmp_path / 'p.json')
    np.testing.assert_allclose(make().load(tmp_path / 'p.json').predict_proba(X[14:]), model.predict_proba(X[14:]))

def test_qsvr_save_and_load(tmp_path):
    X = np.linspace(0, 3, 10).reshape(-1, 1)
    model = QSVR(make_kernel(), C=5.0, epsilon=0.05).fit(X, np.sin(X[:, 0]))
    model.save(tmp_path / 'qsvr.json')
    fresh = QSVR(make_kernel(), C=5.0, epsilon=0.05).load(tmp_path / 'qsvr.json')
    np.testing.assert_allclose(fresh.predict([[1.1]]), model.predict([[1.1]]))

def test_strict_load_rejects_different_hyperparameters_and_non_strict_refits(blobs, tmp_path):
    X, y = blobs
    QSVC(make_kernel(), C=10.0).fit(X, y).save(tmp_path / 'm.json')
    with pytest.raises(ValueError):
        QSVC(make_kernel(), C=1.0).load(tmp_path / 'm.json')
    other = QSVC(make_kernel(), C=1.0).load(tmp_path / 'm.json', strict=False)
    assert other.svm_params['C'] == 1.0 and other.is_fitted

def test_load_rejects_foreign_wrong_model_and_corrupted_files(blobs, tmp_path):
    X, y = blobs
    foreign = tmp_path / 'foreign.json'
    foreign.write_text(json.dumps({'hello': 'world'}))
    with pytest.raises(ValueError):
        QSVC(make_kernel()).load(foreign)

    path = tmp_path / 'm.json'
    QSVC(make_kernel()).fit(X, y).save(path)
    with pytest.raises(ValueError):
        QSVR(make_kernel()).load(path)                                       # a QSVC file into a QSVR

    payload = json.loads(path.read_text())
    payload['gram_matrix'] = payload['gram_matrix'][:-1]
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        QSVC(make_kernel()).load(path)

def test_save_before_fit_raises(tmp_path):
    with pytest.raises(RuntimeError):
        QSVC(make_kernel()).save(tmp_path / 'm.json')


# validation ------------------------------------------------------------------------------------------------------
def test_kernel_machine_is_abstract():
    with pytest.raises(TypeError):
        KernelMachine(make_kernel())

def test_kernel_must_be_a_quantum_kernel():
    with pytest.raises(TypeError):
        QSVC(lambda x, y: x @ y.T)

@pytest.mark.parametrize('make', [lambda: QSVC(make_kernel(), C=0.0), lambda: QSVC(make_kernel(), C=-1.0),
                                  lambda: QSVR(make_kernel(), epsilon=-0.1)])
def test_invalid_hyperparameters_raise(make):
    with pytest.raises(ValueError):
        make()

def test_predict_before_fit_raises(blobs):
    with pytest.raises(RuntimeError):
        QSVC(make_kernel()).predict(blobs[0])
    with pytest.raises(RuntimeError):
        _ = QSVC(make_kernel()).support_

def test_input_validation(blobs):
    X, y = blobs
    with pytest.raises(ValueError):
        QSVC(make_kernel()).fit(X, y[:-1])                                   # different number of samples
    with pytest.raises(ValueError):
        QSVC(make_kernel()).fit(X, np.zeros(20))                             # a single class
    with pytest.raises(ValueError):
        QSVC(make_kernel()).fit(X, np.eye(20))                               # y must be 1-D
    with pytest.raises(ValueError):
        QSVR(make_kernel()).fit(X, np.full(20, np.nan))
    fitted = QSVC(make_kernel()).fit(X, y)
    with pytest.raises(ValueError):
        fitted.predict(X[:, :1])                                             # wrong number of features
    with pytest.raises(ValueError):
        fitted.score(X, y[:-1])
