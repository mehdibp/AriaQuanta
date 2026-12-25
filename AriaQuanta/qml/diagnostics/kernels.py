from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from AriaQuanta.config import npnumpy as np
from AriaQuanta.qml.kernels.base import QuantumKernel
from AriaQuanta.qml.training.kernel_loss import kernel_target_alignment


# -------------------------------------------------------------------------------------------
# Diagnostics for quantum kernels in AriaQuanta.qml -- the kernel counterpart of barren_plateau.py.
# Everything here works on Gram matrices (plain numpy), so it applies to any kernel of
# AriaQuanta.qml.kernels -- or to a Gram matrix that came from somewhere else.
#
#   Is the kernel usable at all?
#     kernel_concentration_scan   -- do the kernel values collapse to a constant as the system grows?
#                                    (exponential concentration: Thanasilp et al., "Exponential
#                                    concentration in quantum kernel methods", arXiv 2022, Nat. Commun. 15, 5200 (2024))
#     gram_matrix_statistics      -- one Gram matrix summarised (off-diagonal mean/variance/range)
#     kernel_target_alignment     -- does it agree with the labels? (re-exported from qml.training)
#
#   Could a quantum kernel beat a classical one, and on which labels? (Huang, Broughton, Mohseni,
#   Babbush, Boixo, Neven & McClean, "Power of data in quantum machine learning", Nat. Commun. 12, 2631 (2021))
#     kernel_dimension            -- the effective dimension d of the data in the kernel's feature space
#     model_complexity            -- s_K(N) = y^T K^-1 y, the quantity the prediction-error bound is built on
#     geometric_difference        -- g(K1 || K2), the label-independent pre-screening test
#     regularized_geometric_difference / classical_geometric_difference / engineered_labels
#
# Every Gram-matrix quantity from that paper assumes the normalization Tr(K) = N and normalizes
# its inputs itself (normalize_kernel); the fidelity and projected kernels already have unit diagonal.
# Like the barren-plateau tools, these are exact statevector-simulator analyses of a Gram matrix.
# -------------------------------------------------------------------------------------------


# -------------------------------------------------------------------------------------------
# Gram-matrix basics
# -------------------------------------------------------------------------------------------
def normalize_kernel(kernel_matrix: np.ndarray) -> np.ndarray:
    """Rescales a Gram matrix so that Tr(K) = N (the normalization every quantity of Huang et al. assumes)."""
    kernel_matrix = _validate_gram(kernel_matrix)
    trace = float(np.trace(kernel_matrix))
    if trace <= 0:
        raise ValueError("A kernel matrix with a non-positive trace cannot be normalized, got Tr(K) = {}.".format(trace))
    return kernel_matrix * (kernel_matrix.shape[0] / trace)


def gram_matrix_statistics(kernel_matrix: np.ndarray) -> Dict[str, float]:
    """
    Summary of a Gram matrix's OFF-diagonal entries (the diagonal is 1 for a fidelity/projected kernel and
    says nothing): mean, variance, std, min, max, and 'shots_to_resolve' -- the number of shots at which the
    shot noise sqrt(m (1 - m) / shots) of an entry of size m = mean falls to the spread std of the entries,
    a heuristic for how expensive it is to tell entries apart on hardware (inf for a constant matrix).
    """
    entries = _off_diagonal(_validate_gram(kernel_matrix))
    mean, variance = float(np.mean(entries)), float(np.var(entries, ddof=1))
    return {
        'num_of_pairs': int(entries.size), 'mean': mean, 'variance': variance, 'std': variance ** 0.5,
        'min': float(entries.min()), 'max': float(entries.max()), 'shots_to_resolve': _shots_to_resolve(mean, variance),
    }


# -------------------------------------------------------------------------------------------
# Exponential concentration
# -------------------------------------------------------------------------------------------
@dataclass
class KernelConcentrationStatistics:
    """
    Result of kernel_concentration_statistics(): the off-diagonal entries of a Gram matrix of random data.

    :ivar scan_value: the knob this was measured at (qubit count in a default scan).
    :ivar entries: the num_of_samples * (num_of_samples - 1) / 2 off-diagonal kernel values. They come
                   from pairs of ONE sample set, so they are not independent; with a few dozen samples that is
                   enough for the exponential trend this tool is for.
    """
    scan_value: float
    num_of_samples: int
    entries: np.ndarray

    @property
    def mean(self) -> float:
        return float(np.mean(self.entries))

    @property
    def variance(self) -> float:
        return float(np.var(self.entries, ddof=1))

    @property
    def shots_to_resolve(self) -> float:
        return _shots_to_resolve(self.mean, self.variance)

    def __repr__(self) -> str:
        return ("KernelConcentrationStatistics(scan_value={}, num_of_samples={}, mean={:.3e}, variance={:.3e})"
                .format(self.scan_value, self.num_of_samples, self.mean, self.variance))


def kernel_concentration_statistics(kernel: QuantumKernel, X: np.ndarray, scan_value: float = 0.0) -> KernelConcentrationStatistics:
    """Off-diagonal statistics of kernel.evaluate(X) for one sample set X (n_samples >= 3, shape (n_samples, n_features))."""
    if not isinstance(kernel, QuantumKernel):
        raise TypeError("'kernel' must be a QuantumKernel instance, got {}.".format(type(kernel).__name__))
    X = _to_numpy(X)
    if X.ndim != 2 or X.shape[0] < 3:
        raise ValueError("'X' must be 2-D with at least 3 samples (3 pairs are the minimum for a variance), got shape {}.".format(X.shape))
    entries = _off_diagonal(_validate_gram(_to_numpy(kernel.evaluate(X))))
    return KernelConcentrationStatistics(scan_value=scan_value, num_of_samples=X.shape[0], entries=entries)


class KernelConcentrationScan:
    """
    Kernel statistics collected while one knob (`scan_name`: qubit count by default) is swept.
    Exponential concentration (Thanasilp et al., Nat. Commun. 15, 5200 (2024)) is the regime where, for random data, the
    off-diagonal kernel values concentrate around a constant with a variance that shrinks
    EXPONENTIALLY with the system size -- Var[k] ~ exp(-rate * n). Distinguishing two data points
    then needs exponentially many shots, and the Gram matrix of any training set approaches a
    constant matrix (fidelity kernels: the identity), so nothing can be learned from it.

    :ivar scan_values: the swept values (e.g. [2, 3, 4, ...]).
    :ivar stats: one KernelConcentrationStatistics per scan value.
    """

    def __init__(self, scan_values: Sequence[float], stats: Sequence[KernelConcentrationStatistics],
                 label: str = '', scan_name: str = 'num_of_qubits') -> None:
        self.scan_values = np.asarray(scan_values, dtype=float)
        self.stats = list(stats)
        self.label = label
        self.scan_name = scan_name

    @property
    def variances(self) -> np.ndarray:
        return np.array([s.variance for s in self.stats])

    @property
    def means(self) -> np.ndarray:
        return np.array([s.mean for s in self.stats])

    def fit_exponential_decay(self) -> Dict[str, float]:
        """
        Least-squares fit of  ln(Var) = ln(A) - rate * x  over the scan:  Var ~ A * exp(-rate * x).
        Returns {'rate', 'prefactor', 'base', 'r_squared'}, base = exp(rate): a variance halving with every added qubit is
        rate ~ 0.69 (base 2). A rate near 0 (or negative) means no exponential decay over the scanned range.
        Scan values whose variance is exactly 0 are dropped; at least two are needed.
        """
        x, v = self.scan_values, self.variances
        keep = v > 0
        if np.count_nonzero(keep) < 2:
            raise ValueError("Need at least two scan values with non-zero variance to fit a decay, got {}.".format(int(np.count_nonzero(keep))))
        x, y = x[keep], np.log(v[keep])
        slope, intercept = np.polyfit(x, y, 1)
        predicted = slope * x + intercept
        ss_res = float(np.sum((y - predicted) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
        rate = float(-slope)
        return {'rate': rate, 'prefactor': float(np.exp(intercept)), 'base': float(np.exp(rate)), 'r_squared': float(r_squared)}

    def summary(self) -> str:
        """A printable table plus the fitted decay -- the text version of plot_kernel_concentration."""
        lines = ["Kernel-concentration scan{} (off-diagonal Gram entries of {} random samples)".format(
            ' "{}"'.format(self.label) if self.label else '', self.stats[0].num_of_samples if self.stats else 0)]
        lines.append("{:>16s} {:>12s} {:>12s} {:>16s}".format(self.scan_name, 'mean k', 'Var k', 'shots to resolve'))
        for x, s in zip(self.scan_values, self.stats):
            lines.append("{:>16g} {:>12.3e} {:>12.3e} {:>16.3e}".format(x, s.mean, s.variance, s.shots_to_resolve))
        try:
            fit = self.fit_exponential_decay()
            lines.append("fit: Var ~ {:.3g} * exp(-{:.3f} * {})   [base {:.2f}^-x, R^2 = {:.3f}]".format(
                fit['prefactor'], fit['rate'], self.scan_name, fit['base'], fit['r_squared']))
        except ValueError as error:
            lines.append("fit unavailable: {}".format(error))
        return "\n".join(lines)

    def __repr__(self) -> str:
        return "KernelConcentrationScan(label={!r}, {}={}, variances={})".format(
            self.label, self.scan_name, self.scan_values.tolist(), np.array2string(self.variances, precision=3))


def kernel_concentration_scan(kernel_factory: Callable[[int], QuantumKernel], scan_values: Sequence[int],
                              num_of_samples: int = 30, data_sampler: Optional[Callable] = None,
                              data_range: Tuple[float, float] = (0.0, 2.0 * np.pi), seed: Optional[int] = None,
                              label: str = '', scan_name: str = 'num_of_qubits', verbose: bool = False) -> KernelConcentrationScan:
    """
    Builds a fresh kernel for every scan value, evaluates it on random data and records the off-diagonal statistics.

    Typical use -- how does the ZZ-feature-map fidelity kernel behave as qubits are added (one feature per qubit)?
        scan = kernel_concentration_scan(
            kernel_factory = lambda n: FidelityQuantumKernel(lambda x: zz_feature_map(x, reps=2)),
            scan_values    = [2, 3, 4, 5, 6, 7, 8])
        print(scan.summary())
    and the projected kernel for comparison:  ProjectedQuantumKernel(lambda x: zz_feature_map(x, reps=2), gamma=...).

    :param kernel_factory: Callable(scan value) -> QuantumKernel.
    :param scan_values: The values to scan, e.g. qubit counts.
    :param num_of_samples: Random samples per scan value (>= 3); its pairs are the kernel values studied. The
                    cost is num_of_samples^2 / 2 kernel entries per scan value.
    :param data_sampler: Callable(scan_value, num_of_samples, rng) -> array (num_of_samples, n_features). Default:
                    uniform in data_range with scan_value features (one per qubit) -- the usual setting of the
                    concentration results. Supply your own when the scanned knob is not the feature count.
    :param data_range: (low, high) of the default sampler. Default (0, 2 pi).
    :param seed: Seeds everything (an independent stream per scan value).
    """
    if not callable(kernel_factory):
        raise TypeError("'kernel_factory' must be callable, got {}.".format(type(kernel_factory).__name__))
    scan_values = list(scan_values)
    if len(scan_values) == 0:
        raise ValueError("'scan_values' must contain at least one value.")
    if not isinstance(num_of_samples, int) or isinstance(num_of_samples, bool) or num_of_samples < 3:
        raise ValueError("'num_of_samples' must be an int >= 3, got {}.".format(num_of_samples))
    if len(data_range) != 2 or not data_range[0] < data_range[1]:
        raise ValueError("'data_range' must be (low, high) with low < high, got {}.".format(data_range))
    if data_sampler is None:
        low, high = data_range
        data_sampler = lambda value, count, rng: rng.uniform(low, high, size=(count, int(value)))
    elif not callable(data_sampler):
        raise TypeError("'data_sampler' must be callable, got {}.".format(type(data_sampler).__name__))

    seeds = np.random.SeedSequence(seed).spawn(len(scan_values))
    stats: List[KernelConcentrationStatistics] = []
    for value, child in zip(scan_values, seeds):
        rng = np.random.default_rng(child)
        s = kernel_concentration_statistics(kernel_factory(value), data_sampler(value, num_of_samples, rng), scan_value=value)
        stats.append(s)
        if verbose:
            print("{}={}: mean k = {:.3e}, Var k = {:.3e}".format(scan_name, value, s.mean, s.variance))
    return KernelConcentrationScan(scan_values, stats, label=label, scan_name=scan_name)


def plot_kernel_concentration(scans: Union[KernelConcentrationScan, Sequence[KernelConcentrationScan], Dict[str, KernelConcentrationScan]],
                              ax: Optional[Axes] = None, show_fit: bool = True, reference_base: Optional[float] = 2.0,
                              title: Optional[str] = None, figsize: Tuple[float, float] = (7, 5)) -> Tuple[Figure, Axes]:
    """
    Semilog plot of the variance of the off-diagonal kernel values versus the scanned knob, one curve per scan
    (compare e.g. a fidelity and a projected kernel). A straight line IS exponential decay; its slope is the fitted rate.

    :param scans: one KernelConcentrationScan, a list of them, or a {label: scan} dict.
    :param show_fit: also draw each scan's fitted exponential as a dashed line.
    :param reference_base: if given, a dotted guide base^-x anchored at the first scan's first point. None to omit.
    """
    if isinstance(scans, KernelConcentrationScan):
        scan_list = [scans]
    elif isinstance(scans, dict):
        scan_list = []
        for name, scan in scans.items():
            scan.label = scan.label or name
            scan_list.append(scan)
    else:
        scan_list = list(scans)
    if not scan_list:
        raise ValueError("'scans' must contain at least one KernelConcentrationScan.")

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    for scan in scan_list:
        positive = scan.variances > 0
        line, = ax.semilogy(scan.scan_values[positive], scan.variances[positive], marker='o', label=scan.label or None)
        if show_fit:
            try:
                fit = scan.fit_exponential_decay()
                xs = np.linspace(scan.scan_values.min(), scan.scan_values.max(), 100)
                ax.semilogy(xs, fit['prefactor'] * np.exp(-fit['rate'] * xs), linestyle='--', color=line.get_color(), alpha=0.6,
                            label='fit: rate {:.2f}'.format(fit['rate']))
            except ValueError:
                pass

    if reference_base is not None:
        first = scan_list[0]
        x0, y0 = first.scan_values[0], first.variances[0]
        if y0 > 0:
            xs = np.linspace(first.scan_values.min(), first.scan_values.max(), 100)
            ax.semilogy(xs, y0 * float(reference_base) ** (-(xs - x0)), linestyle=':', color='gray', label='{:g}^-x guide'.format(reference_base))

    ax.set_xlabel(scan_list[0].scan_name)
    ax.set_ylabel('Var[k(x, y)]')
    ax.set_title(title or 'Kernel-concentration scan: variance of the kernel values')
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    ax.grid(True, which='both', alpha=0.25)
    return fig, ax


# -------------------------------------------------------------------------------------------
# Huang et al.: dimension d, model complexity s, geometric difference g
# -------------------------------------------------------------------------------------------
def kernel_dimension(kernel_matrix: np.ndarray, method: str = 'spectral', epsilon: float = 0.01, rank_tolerance: Optional[float] = None) -> float:
    """
    The effective dimension d of the training data in the kernel's feature space (Huang et al., Appendix F 2):
    how many independent directions the N training points really span. d <= N; a small d means the
    kernel method generalizes from few samples, d ~ N means all points look far apart (a fidelity kernel at
    many qubits: K ~ identity).

    :param method: 'spectral' (default; the hyperparameter-free measure used in the paper's numerics): with
                    t_1 >= ... >= t_N the eigenvalues of the normalized Gram matrix (Tr K = N),
                        d = sum_{k=1..N} mean(t_k, ..., t_N)    (the mean of the N-k+1 smallest eigenvalues).
                    This lies in [1, N], is 1 for a rank-one matrix and N for the identity (its bounds are
                    checked by the tests). The paper prints the denominator as N - k; with that indexing the
                    k = N term is undefined, so the index-shifted form above is used here.
                    'rank': the numerical rank of K, d = rank(K_Q) of the paper's Eq. (7).
                    'truncation': the smallest k such that the discarded eigenvalues carry less than `epsilon`
                    of the trace (sum_{l>k} t_l / N < epsilon).
    :param epsilon: Truncation threshold of method='truncation'.
    :param rank_tolerance: Eigenvalues below this (relative to the largest) count as zero for method='rank'.
                    Default N * machine epsilon.
    """
    kernel_matrix = normalize_kernel(kernel_matrix)
    n = kernel_matrix.shape[0]
    eigenvalues = np.clip(np.linalg.eigvalsh(kernel_matrix)[::-1], 0.0, None)          # t_1 >= ... >= t_N

    if method == 'spectral':
        tails = np.cumsum(eigenvalues[::-1])[::-1]                                     # tails[k-1] = t_k + ... + t_N
        return float(np.sum(tails / np.arange(n, 0, -1)))
    if method == 'rank':
        tolerance = rank_tolerance if rank_tolerance is not None else n * np.finfo(float).eps
        return float(np.count_nonzero(eigenvalues > tolerance * eigenvalues[0]))
    if method == 'truncation':
        if not (0.0 < epsilon < 1.0):
            raise ValueError("'epsilon' must be in (0, 1), got {}.".format(epsilon))
        discarded = 1.0 - np.cumsum(eigenvalues) / n                                   # fraction of the trace left after keeping k components
        return float(1 + np.argmax(discarded < epsilon)) if np.any(discarded < epsilon) else float(n)
    raise ValueError("method must be 'spectral', 'rank' or 'truncation', got {!r}.".format(method))


def model_complexity(kernel_matrix: np.ndarray, y: np.ndarray, regularization: float = 0.0) -> float:
    """
    The model complexity s_K(N) of the function with values y at the training points (Huang et al., Eq. (4) and (F1)):

        s_K = y^T K^-1 y                                    (regularization = 0)
        s_K = y^T (K + lambda I)^-1 K (K + lambda I)^-1 y   (regularization = lambda > 0)

    The prediction error of a kernel method is bounded by c * sqrt(s_K / N): a label vector with s_K << N is
    easy to learn with this kernel, one with s_K ~ N is not. K is normalized to Tr(K) = N first, as the
    bound assumes. For classification pass y = +-1.

    :param y: Real values at the N training points, shape (N,).
    :param regularization: lambda >= 0. With 0 the Gram matrix must be invertible (ValueError otherwise,
                    e.g. a low-rank kernel) -- use a small lambda > 0 there.
    """
    kernel_matrix = normalize_kernel(kernel_matrix)
    y = _validate_values(y, kernel_matrix.shape[0])
    _check_regularization(regularization)
    eigenvalues, eigenvectors = np.linalg.eigh(kernel_matrix)
    projections = eigenvectors.T @ y
    if regularization == 0.0:
        _require_invertible(eigenvalues, 'model_complexity')
        return float(np.sum(projections ** 2 / eigenvalues))
    return float(np.sum(eigenvalues / (eigenvalues + regularization) ** 2 * projections ** 2))


def geometric_difference(kernel_1: np.ndarray, kernel_2: np.ndarray, regularization: float = 0.0) -> float:
    """
    The geometric difference g(K1 || K2) (Huang et al., Eq. (5)):

        g = sqrt( || sqrt(K2) K1^-1 sqrt(K2) ||_inf )            (regularization = 0)

    a label-independent number with s_K1 <= g^2 * s_K2 for EVERY label vector: whatever function K2 learns with
    complexity s, K1 learns it with complexity at most g^2 s. So with K1 a classical kernel and K2 a quantum one,
    g(K_C || K_Q) small (~1) means a classical model is guaranteed to do about as well as the quantum kernel;
    g large (up to sqrt(N)) is the necessary condition for a quantum advantage on some labels. Not
    symmetric in its arguments. Both matrices are normalized to Tr = N first.

    With regularization lambda > 0 (Appendix F 3, the roles of K1/K2 as in Eq. (5)):

        g_gen = sqrt( || sqrt(K2) K1 (K1 + lambda I)^-2 sqrt(K2) ||_inf )

    which is smaller; it comes with a training-error cost, geometric_training_error(). Use
    regularized_geometric_difference() to pick lambda the way the paper does.

    :param kernel_1: The matrix inverted -- the one whose complexity is bounded (typically the classical kernel). Must be
                    invertible when regularization = 0.
    :param kernel_2: The reference kernel (typically the quantum one).
    """
    kernel_1, kernel_2 = _normalized_pair(kernel_1, kernel_2)
    _check_regularization(regularization)
    return float(np.sqrt(_spectral_norm(_geometric_matrix(kernel_1, kernel_2, regularization))))


def geometric_training_error(kernel_1: np.ndarray, kernel_2: np.ndarray, regularization: float) -> float:
    """
    g_tra = lambda * sqrt( || sqrt(K2) (K1 + lambda I)^-2 sqrt(K2) ||_inf ) (Huang et al., Eq. (F20), same roles as
    geometric_difference): the factor bounding the training error that the regularization of the K1 model costs.
    """
    kernel_1, kernel_2 = _normalized_pair(kernel_1, kernel_2)
    _check_regularization(regularization)
    if regularization == 0.0:
        raise ValueError("The training-error factor is defined for regularization > 0 (it is lambda times a norm).")
    eigenvalues, eigenvectors = np.linalg.eigh(kernel_1)
    inverse_square = (eigenvectors / (np.clip(eigenvalues, 0.0, None) + regularization) ** 2) @ eigenvectors.T
    sqrt_2 = _sqrtm_psd(kernel_2)
    return float(regularization * np.sqrt(_spectral_norm(sqrt_2 @ inverse_square @ sqrt_2)))


def regularized_geometric_difference(kernel_1: np.ndarray, kernel_2: np.ndarray, max_training_error: float = 0.045,
                                     regularizations: Optional[Sequence[float]] = None) -> Dict[str, float]:
    """
    The paper's recipe for a regularized geometric difference: the g_gen at the LARGEST lambda whose training-error
    factor geometric_training_error() stays <= max_training_error (0.045 in the paper's numerics). This is
    what to use when K1 is ill-conditioned (a Gaussian kernel at small bandwidth, a low-rank kernel).

    :param regularizations: Candidate lambdas. Default: 80 values log-spaced in [1e-9, 1e2].
    :return: {'g': ..., 'regularization': lambda, 'training_error': g_tra}. ValueError if no candidate meets the bound.
    """
    if not (max_training_error > 0):
        raise ValueError("'max_training_error' must be positive, got {}.".format(max_training_error))
    candidates = np.logspace(-9, 2, 80) if regularizations is None else np.asarray(regularizations, dtype=float)
    for regularization in sorted(candidates, reverse=True):
        training_error = geometric_training_error(kernel_1, kernel_2, float(regularization))
        if training_error <= max_training_error:
            return {'g': geometric_difference(kernel_1, kernel_2, float(regularization)),
                    'regularization': float(regularization), 'training_error': training_error}
    raise ValueError("No candidate regularization keeps the training-error factor below {}; try a larger max_training_error.".format(max_training_error))


def rbf_gram_matrix(X: np.ndarray, gamma: float) -> np.ndarray:
    """The Gaussian (RBF) Gram matrix exp(-gamma * ||x_i - x_j||^2) -- the standard classical reference kernel."""
    X = _to_numpy(X)
    if X.ndim != 2:
        raise ValueError("'X' must be 2-D (n_samples, n_features), got shape {}.".format(X.shape))
    if not (gamma > 0):
        raise ValueError("'gamma' must be positive, got {}.".format(gamma))
    squared = np.sum(X ** 2, axis=1)[:, None] + np.sum(X ** 2, axis=1)[None, :] - 2.0 * X @ X.T
    return np.exp(-gamma * np.maximum(squared, 0.0))


def classical_geometric_difference(kernel_quantum: np.ndarray, X: np.ndarray, gammas: Optional[Sequence[float]] = None,
                                   max_training_error: float = 0.045) -> Dict[str, object]:
    """
    g(K_C || K_Q) against a suite of classical references -- Gaussian kernels of several bandwidths on the SAME data
    X -- and the minimum over them. The paper stresses that the relevant number is the minimum over a suite of
    optimized classical models: one badly tuned classical kernel proves nothing. Each g is the regularized one
    (regularized_geometric_difference).

    :param kernel_quantum: The quantum Gram matrix of X (N x N), e.g. kernel.evaluate(X).
    :param X: The samples the Gram matrix was computed on, shape (N, n_features).
    :param gammas: RBF bandwidths. Default: scikit-learn's 'scale' value 1 / (n_features * Var(X)) times
                    9 log-spaced factors in [1e-2, 1e2].
    :return: {'gammas': [...], 'g': [...], 'regularization': [...], 'best_gamma', 'best_g'} (best = the smallest g;
             bandwidths for which no regularization meets the training-error bound get g = nan and are skipped).
    """
    kernel_quantum = _validate_gram(kernel_quantum)
    X = _to_numpy(X)
    if X.ndim != 2 or X.shape[0] != kernel_quantum.shape[0]:
        raise ValueError("'X' must be 2-D with one row per row of the kernel matrix ({}), got shape {}.".format(kernel_quantum.shape[0], X.shape))
    if gammas is None:
        variance = float(np.var(X))
        base = 1.0 / (X.shape[1] * variance) if variance > 0 else 1.0
        gammas = base * np.logspace(-2, 2, 9)
    gammas = [float(g) for g in gammas]
    if len(gammas) == 0:
        raise ValueError("'gammas' must contain at least one bandwidth.")

    g_values, lambdas = [], []
    for gamma in gammas:
        try:
            result = regularized_geometric_difference(rbf_gram_matrix(X, gamma), kernel_quantum, max_training_error=max_training_error)
            g_values.append(result['g'])
            lambdas.append(result['regularization'])
        except ValueError:
            g_values.append(float('nan'))
            lambdas.append(float('nan'))
    valid = [i for i, g in enumerate(g_values) if g == g]
    if not valid:
        raise ValueError("No RBF bandwidth admits a regularization within the training-error bound {}.".format(max_training_error))
    best = min(valid, key=lambda i: g_values[i])
    return {'gammas': gammas, 'g': g_values, 'regularization': lambdas, 'best_gamma': gammas[best], 'best_g': g_values[best]}


def engineered_labels(kernel_classical: np.ndarray, kernel_quantum: np.ndarray, regularization: float = 0.0, binary: bool = False) -> np.ndarray:
    """
    Labels that maximally separate a quantum kernel from a classical one on this data (Huang et al., Appendix G):
    y = sqrt(K_Q) v with v the top eigenvector of sqrt(K_Q) K_C (K_C + lambda I)^-2 sqrt(K_Q) (for lambda = 0:
    sqrt(K_Q) K_C^-1 sqrt(K_Q)). Then s_Q(y) = 1 while s_C(y) = g(K_C || K_Q)^2 -- the largest gap the geometric difference
    allows: the best possible dataset for showing a quantum advantage with this kernel, and the benchmark to try
    when g is large. Both matrices are normalized to Tr = N first; the returned y belongs to the normalized K_Q.

    :param binary: Turn the real labels into a classification task: +1 above the median, -1 otherwise (as the paper does).
    """
    kernel_classical, kernel_quantum = _normalized_pair(kernel_classical, kernel_quantum)
    _check_regularization(regularization)
    matrix = _geometric_matrix(kernel_classical, kernel_quantum, regularization)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    top = eigenvectors[:, -1]
    y = _sqrtm_psd(kernel_quantum) @ top
    if binary:
        return np.where(y > np.median(y), 1.0, -1.0)
    return y


# helpers ------------------------------------------------------------------------------------
def _shots_to_resolve(mean: float, variance: float) -> float:
    return float(max(mean * (1.0 - mean), 0.0) / variance) if variance > 0 else float('inf')

def _to_numpy(array):
    array = array.get() if hasattr(array, 'get') else array         # cupy -> numpy
    return np.asarray(array, dtype=float)

def _validate_gram(kernel_matrix) -> np.ndarray:
    kernel_matrix = _to_numpy(kernel_matrix)
    if kernel_matrix.ndim != 2 or kernel_matrix.shape[0] != kernel_matrix.shape[1]:
        raise ValueError("A kernel matrix must be square, got shape {}.".format(kernel_matrix.shape))
    if kernel_matrix.shape[0] < 2:
        raise ValueError("A kernel matrix needs at least 2 samples.")
    if not np.all(np.isfinite(kernel_matrix)):
        raise ValueError("The kernel matrix contains NaN or Inf values.")
    if not np.allclose(kernel_matrix, kernel_matrix.T, atol=1e-8):
        raise ValueError("The kernel matrix must be symmetric.")
    return 0.5 * (kernel_matrix + kernel_matrix.T)

def _validate_values(y, n: int) -> np.ndarray:
    y = _to_numpy(y)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.reshape(-1)
    if y.ndim != 1 or y.shape[0] != n:
        raise ValueError("'y' must be a 1-D array with one value per row of the kernel matrix ({}), got shape {}.".format(n, y.shape))
    if not np.all(np.isfinite(y)):
        raise ValueError("'y' contains NaN or Inf values.")
    return y

def _off_diagonal(kernel_matrix: np.ndarray) -> np.ndarray:
    return kernel_matrix[np.triu_indices(kernel_matrix.shape[0], k=1)]

def _check_regularization(regularization: float) -> None:
    if not (regularization >= 0) or not np.isfinite(regularization):
        raise ValueError("'regularization' must be a non-negative finite number, got {}.".format(regularization))

def _require_invertible(eigenvalues: np.ndarray, name: str) -> None:
    if eigenvalues.min() <= 1e-10 * eigenvalues.max():
        raise ValueError("{} with regularization = 0 needs an invertible Gram matrix, but its smallest eigenvalue is {:.3g} "
                         "(largest {:.3g}); pass a small regularization > 0.".format(name, eigenvalues.min(), eigenvalues.max()))

def _normalized_pair(kernel_1, kernel_2):
    kernel_1, kernel_2 = normalize_kernel(kernel_1), normalize_kernel(kernel_2)
    if kernel_1.shape != kernel_2.shape:
        raise ValueError("The two kernel matrices must have the same shape, got {} and {}.".format(kernel_1.shape, kernel_2.shape))
    return kernel_1, kernel_2

def _sqrtm_psd(kernel_matrix: np.ndarray) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh(kernel_matrix)
    return (eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))) @ eigenvectors.T

def _spectral_norm(symmetric_matrix: np.ndarray) -> float:
    return float(np.linalg.eigvalsh(0.5 * (symmetric_matrix + symmetric_matrix.T)).max())

def _geometric_matrix(kernel_1: np.ndarray, kernel_2: np.ndarray, regularization: float) -> np.ndarray:
    # sqrt(K2) f(K1) sqrt(K2) with f = K^-1 (lambda = 0) or K (K + lambda)^-2 (lambda > 0)
    eigenvalues, eigenvectors = np.linalg.eigh(kernel_1)
    if regularization == 0.0:
        _require_invertible(eigenvalues, 'geometric_difference')
        weights = 1.0 / eigenvalues
    else:
        eigenvalues = np.clip(eigenvalues, 0.0, None)
        weights = eigenvalues / (eigenvalues + regularization) ** 2
    function_of_k1 = (eigenvectors * weights) @ eigenvectors.T
    sqrt_2 = _sqrtm_psd(kernel_2)
    return sqrt_2 @ function_of_k1 @ sqrt_2
