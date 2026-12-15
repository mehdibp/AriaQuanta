import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest
from scipy.linalg import sqrtm

from AriaQuanta.qml.encoding import angle_encoding
from AriaQuanta.qml.feature_map import zz_feature_map
from AriaQuanta.qml.kernels import FidelityQuantumKernel, ProjectedQuantumKernel
from AriaQuanta.qml.diagnostics import (
    normalize_kernel, gram_matrix_statistics, KernelConcentrationStatistics, kernel_concentration_statistics,
    KernelConcentrationScan, kernel_concentration_scan, plot_kernel_concentration, kernel_target_alignment,
    kernel_dimension, model_complexity, geometric_difference, geometric_training_error,
    regularized_geometric_difference, rbf_gram_matrix, classical_geometric_difference, engineered_labels,
)


def random_psd(n, seed, rank=None):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, rank or n))
    k = a @ a.T + (0.05 * np.eye(n) if rank is None else 0.0)
    return normalize_kernel(k)

def sqrt_psd(k):
    return np.real(sqrtm(k))

def spectral_norm(m):
    return np.linalg.norm(m, 2)


# normalization / statistics --------------------------------------------------------------------------------------------
def test_normalize_kernel_sets_the_trace_to_n():
    k = normalize_kernel(3.7 * random_psd(6, 0))
    assert np.trace(k) == pytest.approx(6.0)

def test_gram_matrix_statistics_use_only_the_off_diagonal():
    k = np.array([[1.0, 0.2, 0.4], [0.2, 1.0, 0.6], [0.4, 0.6, 1.0]])
    stats = gram_matrix_statistics(k)
    assert stats['num_of_pairs'] == 3 and stats['mean'] == pytest.approx(0.4)
    assert stats['variance'] == pytest.approx(np.var([0.2, 0.4, 0.6], ddof=1))
    assert (stats['min'], stats['max']) == pytest.approx((0.2, 0.6))
    assert stats['shots_to_resolve'] == pytest.approx(0.4 * 0.6 / stats['variance'])
    assert gram_matrix_statistics(np.full((3, 3), 0.5))['shots_to_resolve'] == float('inf')


# dimension -----------------------------------------------------------------------------------------------------------------------
def test_dimension_of_the_extreme_kernels():
    n = 7
    assert kernel_dimension(np.ones((n, n))) == pytest.approx(1.0)                    # rank one
    assert kernel_dimension(np.eye(n)) == pytest.approx(n)                            # all points orthogonal
    assert kernel_dimension(np.ones((n, n)), method='rank') == 1
    assert kernel_dimension(np.eye(n), method='rank') == n

@pytest.mark.parametrize('seed', range(4))
def test_spectral_dimension_stays_between_one_and_n(seed):
    d = kernel_dimension(random_psd(10, seed))
    assert 1.0 <= d <= 10.0

def test_a_flatter_spectrum_means_a_larger_dimension():
    n = 8
    steep = normalize_kernel(np.diag([8.0 ** -k for k in range(n)]))
    flat = normalize_kernel(np.diag([0.7 ** k for k in range(n)]))
    assert kernel_dimension(steep) < kernel_dimension(flat) < n

def test_rank_and_truncation_dimension_of_a_low_rank_kernel():
    k = random_psd(12, 1, rank=3)
    assert kernel_dimension(k, method='rank') == 3
    assert kernel_dimension(k, method='truncation', epsilon=1e-6) == 3
    assert kernel_dimension(np.eye(5), method='truncation', epsilon=0.01) == 5

def test_dimension_validation():
    with pytest.raises(ValueError):
        kernel_dimension(np.eye(3), method='nope')
    with pytest.raises(ValueError):
        kernel_dimension(np.eye(3), method='truncation', epsilon=1.5)


# model complexity ------------------------------------------------------------------------------------------------------------------
def test_model_complexity_matches_its_definition():
    k, y = random_psd(8, 0), np.random.default_rng(1).normal(size=8)
    assert model_complexity(k, y) == pytest.approx(y @ np.linalg.inv(k) @ y)
    lam = 0.3
    inverse = np.linalg.inv(k + lam * np.eye(8))
    assert model_complexity(k, y, regularization=lam) == pytest.approx(y @ inverse @ k @ inverse @ y)

def test_model_complexity_normalizes_the_kernel_first():
    k, y = random_psd(6, 2), np.random.default_rng(3).normal(size=6)
    assert model_complexity(5.0 * k, y) == pytest.approx(model_complexity(k, y))

def test_a_label_in_the_span_of_one_eigenvector_has_complexity_one_over_its_eigenvalue():
    k = random_psd(6, 4)
    w, v = np.linalg.eigh(k)
    assert model_complexity(k, v[:, 2]) == pytest.approx(1.0 / w[2])

def test_model_complexity_needs_regularization_for_a_singular_kernel():
    k = random_psd(8, 5, rank=3)
    y = np.random.default_rng(0).normal(size=8)
    with pytest.raises(ValueError):
        model_complexity(k, y)
    assert np.isfinite(model_complexity(k, y, regularization=0.1))

def test_regularization_lowers_the_complexity():
    k, y = random_psd(8, 6), np.random.default_rng(1).normal(size=8)
    assert model_complexity(k, y, regularization=0.5) < model_complexity(k, y)


# geometric difference -----------------------------------------------------------------------------------------------------------------
def test_geometric_difference_of_a_kernel_with_itself_is_one():
    k = random_psd(7, 0)
    assert geometric_difference(k, k) == pytest.approx(1.0)

def test_geometric_difference_matches_its_definition():
    k1, k2 = random_psd(7, 1), random_psd(7, 2)
    expected = np.sqrt(spectral_norm(sqrt_psd(k2) @ np.linalg.inv(k1) @ sqrt_psd(k2)))
    assert geometric_difference(k1, k2) == pytest.approx(expected)

def test_geometric_difference_against_the_identity_kernel():
    k = random_psd(7, 3)
    w = np.linalg.eigvalsh(k)
    assert geometric_difference(np.eye(7), k) == pytest.approx(np.sqrt(w.max()))        # g(I || K) = sqrt(||K||)
    assert geometric_difference(k, np.eye(7)) == pytest.approx(1.0 / np.sqrt(w.min()))  # g(K || I) = sqrt(||K^-1||)

def test_geometric_difference_is_not_symmetric():
    k1, k2 = random_psd(7, 1), random_psd(7, 2)
    assert geometric_difference(k1, k2) != pytest.approx(geometric_difference(k2, k1))

@pytest.mark.parametrize('seed', range(3))
def test_complexity_inequality_holds_for_every_label_vector(seed):
    # s_K1 <= g(K1 || K2)^2 * s_K2
    k1, k2 = random_psd(8, seed), random_psd(8, seed + 10)
    g2 = geometric_difference(k1, k2) ** 2
    for y in np.random.default_rng(seed).normal(size=(5, 8)):
        assert model_complexity(k1, y) <= g2 * model_complexity(k2, y) * (1 + 1e-9)

def test_regularized_formulas_match_their_definitions():
    k1, k2, lam = random_psd(7, 1), random_psd(7, 2), 0.2
    s2 = sqrt_psd(k2)
    inverse_square = np.linalg.inv((k1 + lam * np.eye(7)) @ (k1 + lam * np.eye(7)))
    assert geometric_difference(k1, k2, lam) == pytest.approx(np.sqrt(spectral_norm(s2 @ k1 @ inverse_square @ s2)))
    assert geometric_training_error(k1, k2, lam) == pytest.approx(lam * np.sqrt(spectral_norm(s2 @ inverse_square @ s2)))

def test_regularization_shrinks_the_geometric_difference_and_costs_training_error():
    k1, k2 = random_psd(8, 1), random_psd(8, 2)
    assert geometric_difference(k1, k2, 0.5) < geometric_difference(k1, k2, 0.0)
    assert geometric_training_error(k1, k2, 0.5) > geometric_training_error(k1, k2, 0.01) > 0

def test_regularized_geometric_difference_picks_the_largest_admissible_lambda():
    k1, k2 = random_psd(8, 1), random_psd(8, 2)
    result = regularized_geometric_difference(k1, k2, max_training_error=0.1)
    assert result['training_error'] <= 0.1
    assert result['g'] == pytest.approx(geometric_difference(k1, k2, result['regularization']))
    larger = [lam for lam in np.logspace(-9, 2, 80) if lam > result['regularization']]
    assert all(geometric_training_error(k1, k2, lam) > 0.1 for lam in larger)

def test_regularized_geometric_difference_without_an_admissible_lambda_raises():
    with pytest.raises(ValueError):
        regularized_geometric_difference(random_psd(6, 1), random_psd(6, 2), max_training_error=1e-12, regularizations=[1.0])

def test_geometric_difference_needs_an_invertible_first_kernel_or_regularization():
    singular = random_psd(8, 5, rank=3)
    with pytest.raises(ValueError):
        geometric_difference(singular, random_psd(8, 1))
    assert np.isfinite(geometric_difference(singular, random_psd(8, 1), regularization=0.1))


# engineered labels (Appendix G) ----------------------------------------------------------------------------------------------------------
def test_engineered_labels_saturate_the_geometric_difference():
    k_classical, k_quantum = random_psd(8, 1), random_psd(8, 2)
    y = engineered_labels(k_classical, k_quantum)
    g2 = geometric_difference(k_classical, k_quantum) ** 2
    assert model_complexity(k_quantum, y) == pytest.approx(1.0)
    assert model_complexity(k_classical, y) == pytest.approx(g2)

def test_engineered_labels_with_regularization():
    k_classical, k_quantum, lam = random_psd(8, 1), random_psd(8, 2), 0.1
    y = engineered_labels(k_classical, k_quantum, regularization=lam)
    assert model_complexity(k_quantum, y) == pytest.approx(1.0)
    assert model_complexity(k_classical, y, regularization=lam) == pytest.approx(geometric_difference(k_classical, k_quantum, lam) ** 2)

def test_binary_engineered_labels_split_at_the_median():
    y = engineered_labels(random_psd(9, 1), random_psd(9, 2), binary=True)
    assert set(np.unique(y)) <= {-1.0, 1.0} and abs(np.sum(y)) <= 1


# classical references ----------------------------------------------------------------------------------------------------------------------
def test_rbf_gram_matrix():
    X = np.random.default_rng(0).normal(size=(5, 3))
    K = rbf_gram_matrix(X, 0.7)
    np.testing.assert_allclose(np.diag(K), 1.0)
    assert K[0, 1] == pytest.approx(np.exp(-0.7 * np.sum((X[0] - X[1]) ** 2)))
    with pytest.raises(ValueError):
        rbf_gram_matrix(X, 0.0)

def test_classical_geometric_difference_returns_the_best_bandwidth():
    X = np.random.default_rng(0).uniform(0, 2 * np.pi, (20, 3))
    K_quantum = ProjectedQuantumKernel(lambda x: zz_feature_map(x, reps=2), gamma=1.0).evaluate(X)
    result = classical_geometric_difference(K_quantum, X)
    valid = [g for g in result['g'] if g == g]
    assert result['best_g'] == pytest.approx(min(valid)) and result['best_gamma'] in result['gammas']
    assert len(result['gammas']) == len(result['g']) == len(result['regularization']) == 9

def test_classical_geometric_difference_validation():
    X = np.random.default_rng(0).normal(size=(6, 2))
    with pytest.raises(ValueError):
        classical_geometric_difference(np.eye(5), X)
    with pytest.raises(ValueError):
        classical_geometric_difference(np.eye(6), X, gammas=[])


# the paper's picture on real kernels ----------------------------------------------------------------------------------------------------------
def test_a_fidelity_kernel_fills_its_space_while_the_projected_one_stays_low_dimensional():
    fm = lambda x: zz_feature_map(x, reps=2)
    X = np.random.default_rng(0).uniform(0, 2 * np.pi, (24, 7))
    d_fidelity = kernel_dimension(FidelityQuantumKernel(fm).evaluate(X))
    d_projected = kernel_dimension(ProjectedQuantumKernel(fm, gamma=1.0).evaluate(X))
    assert d_fidelity > 0.8 * 24 and d_projected < 0.3 * 24


# concentration -------------------------------------------------------------------------------------------------------------------------------------
def test_concentration_statistics_of_one_sample_set():
    X = np.random.default_rng(0).uniform(0, 2 * np.pi, (10, 3))
    kernel = FidelityQuantumKernel(lambda x: angle_encoding(x))
    stats = kernel_concentration_statistics(kernel, X, scan_value=3)
    assert isinstance(stats, KernelConcentrationStatistics) and stats.entries.size == 45
    K = kernel.evaluate(X)
    assert stats.mean == pytest.approx(np.mean(K[np.triu_indices(10, 1)]))
    assert stats.variance == pytest.approx(np.var(K[np.triu_indices(10, 1)], ddof=1))

def test_product_state_kernel_concentrates_at_the_analytic_rate():
    # k = prod_i cos^2((x_i - y_i) / 2) with x, y uniform on [0, 2 pi): E[k] = 2^-n, E[k^2] = (3/8)^n
    scan = kernel_concentration_scan(lambda n: FidelityQuantumKernel(lambda x: angle_encoding(x)), [2, 3, 4, 5, 6],
                                     num_of_samples=60, seed=0, label='angle')
    expected = np.array([(3 / 8) ** n - 4.0 ** -n for n in [2, 3, 4, 5, 6]])
    assert np.all(scan.variances / expected < 1.6) and np.all(scan.variances / expected > 1 / 1.6)
    fit = scan.fit_exponential_decay()
    assert 0.6 < fit['rate'] < 1.3 and fit['r_squared'] > 0.95
    assert abs(scan.means[-1] - 2.0 ** -6) < 0.01

def test_a_projected_kernel_does_not_concentrate_where_the_fidelity_kernel_does():
    fm = lambda x: zz_feature_map(x, reps=2)
    qubits = [2, 3, 4, 5, 6]
    fidelity = kernel_concentration_scan(lambda n: FidelityQuantumKernel(fm), qubits, num_of_samples=30, seed=1)
    projected = kernel_concentration_scan(lambda n: ProjectedQuantumKernel(fm, gamma=1.0), qubits, num_of_samples=30, seed=1)
    assert fidelity.fit_exponential_decay()['rate'] > 0.7
    assert projected.fit_exponential_decay()['rate'] < 0.3

def test_scan_is_reproducible_and_uses_a_custom_sampler():
    make = lambda seed: kernel_concentration_scan(lambda n: FidelityQuantumKernel(lambda x: angle_encoding(x)), [2, 3],
                                                  num_of_samples=10, seed=seed).variances
    np.testing.assert_array_equal(make(3), make(3))
    assert not np.allclose(make(3), make(4))
    scan = kernel_concentration_scan(lambda n: FidelityQuantumKernel(lambda x: angle_encoding(x)), [2],
                                     num_of_samples=5, data_sampler=lambda value, m, rng: np.zeros((m, value)) + rng.uniform(0, 1e-3, (m, 1)))
    assert scan.means[0] > 0.99                                       # nearly identical samples: every kernel value ~ 1

def test_fit_summary_and_plot():
    stats = [KernelConcentrationStatistics(n, 5, np.array([a, b, c])) for n, (a, b, c) in zip([1, 2, 3], [(0.2, 0.4, 0.6), (0.3, 0.4, 0.5), (0.35, 0.4, 0.45)])]
    scan = KernelConcentrationScan([1, 2, 3], stats, label='toy')
    assert scan.fit_exponential_decay()['rate'] > 0                   # the variance shrinks 4x per step
    assert scan.fit_exponential_decay()['base'] == pytest.approx(4.0)
    assert 'fit:' in scan.summary() and 'toy' in scan.summary()
    fig, ax = plot_kernel_concentration({'toy': scan})
    assert ax.get_ylabel()
    constant = KernelConcentrationScan([1, 2], [KernelConcentrationStatistics(n, 3, np.full(3, 0.5)) for n in (1, 2)])
    with pytest.raises(ValueError):
        constant.fit_exponential_decay()
    assert 'unavailable' in constant.summary()
    plot_kernel_concentration(constant)                                # all-zero variances: plots without raising

def test_alignment_is_reexported_from_the_diagnostics():
    from AriaQuanta.qml.training import kernel_target_alignment as original
    assert kernel_target_alignment is original


# validation --------------------------------------------------------------------------------------------------------------------------------------------
def test_validation():
    with pytest.raises(TypeError):
        kernel_concentration_scan('factory', [2])
    with pytest.raises(ValueError):
        kernel_concentration_scan(lambda n: FidelityQuantumKernel(lambda x: angle_encoding(x)), [])
    with pytest.raises(ValueError):
        kernel_concentration_scan(lambda n: FidelityQuantumKernel(lambda x: angle_encoding(x)), [2], num_of_samples=2)
    with pytest.raises(ValueError):
        kernel_concentration_scan(lambda n: FidelityQuantumKernel(lambda x: angle_encoding(x)), [2], data_range=(1.0, 0.0))
    with pytest.raises(TypeError):
        kernel_concentration_statistics('kernel', np.zeros((4, 2)))
    with pytest.raises(ValueError):
        kernel_concentration_statistics(FidelityQuantumKernel(lambda x: angle_encoding(x)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        normalize_kernel(np.zeros((3, 3)))
    with pytest.raises(ValueError):
        model_complexity(np.eye(3), np.zeros(4))
    with pytest.raises(ValueError):
        model_complexity(np.eye(3), np.zeros(3), regularization=-1.0)
    with pytest.raises(ValueError):
        geometric_difference(np.eye(3), np.eye(4))
    with pytest.raises(ValueError):
        kernel_dimension(np.array([[1.0, 2.0], [0.0, 1.0]]))            # not symmetric
