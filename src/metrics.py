import numpy as np


def subspace_distance(V1, V2):
    """
    Operator sin-theta distance between two q-dimensional subspaces.
    Returns sqrt(1 - sigma_min^2).
    """
    V1 = np.asarray(V1, dtype=float)
    V2 = np.asarray(V2, dtype=float)

    s = np.linalg.svd(V1.T @ V2, compute_uv=False)
    s_min = np.min(np.clip(s, 0.0, 1.0))
    return float(np.sqrt(max(0.0, 1.0 - s_min**2)))



def pairwise_u_jackknife_ci(pair_records, confidence=0.95):
    """
    Mean pairwise distance and delete-one-realization jackknife interval.

    Parameters
    ----------
    pair_records : iterable of (label_a, label_b, distance)
        One record for each unordered pair of independently fitted
        realization-level objects.
    confidence : float
        Two-sided confidence level.

    Returns
    -------
    mean, low, high, se : float
        The complete order-two U-statistic, jackknife interval endpoints,
        and delete-one jackknife standard error.

    Notes
    -----
    The pairwise distances are dependent because pairs share realizations.
    The delete-one units are therefore the independent fitted realizations,
    not the pairwise distances themselves.
    """
    from scipy.stats import t

    records = [(str(a), str(b), float(d)) for a, b, d in pair_records]
    labels = sorted({x for a, b, _ in records for x in (a, b)})
    n = len(labels)
    if n < 3:
        raise ValueError("At least three independent realizations are required.")

    index = {label: i for i, label in enumerate(labels)}
    D = np.full((n, n), np.nan, dtype=float)
    np.fill_diagonal(D, 0.0)

    for a, b, d in records:
        i, j = index[a], index[b]
        D[i, j] = d
        D[j, i] = d

    upper = D[np.triu_indices(n, k=1)]
    if np.any(~np.isfinite(upper)):
        raise ValueError("pair_records must contain every unordered realization pair.")

    mean = float(np.mean(upper))
    leave_one_out = np.empty(n, dtype=float)

    for i in range(n):
        keep = np.delete(np.arange(n), i)
        D_i = D[np.ix_(keep, keep)]
        leave_one_out[i] = np.mean(D_i[np.triu_indices(n - 1, k=1)])

    loo_mean = float(np.mean(leave_one_out))
    var_jack = (n - 1) / n * np.sum((leave_one_out - loo_mean) ** 2)
    se = float(np.sqrt(max(float(var_jack), 0.0)))

    alpha = 1.0 - confidence
    critical = float(t.ppf(1.0 - alpha / 2.0, df=n - 1))
    low = max(0.0, mean - critical * se)
    high = min(1.0, mean + critical * se)

    return mean, float(low), float(high), se


def mean_ci95(values):
    """
    Simple normal-approximation 95% CI.
    For final paper, bootstrap can be added later if needed.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan, np.nan, np.nan

    mean = float(np.mean(values))

    if len(values) == 1:
        return mean, mean, mean

    se = np.std(values, ddof=1) / np.sqrt(len(values))
    low = mean - 1.96 * se
    high = mean + 1.96 * se

    return float(mean), float(low), float(high)

def retention_factor(U, Vq):
    """
    Projection-retention factor phi for unit directions U.

    U: shape (m, d)
    Vq: shape (d, q)

    phi = || Vq^T u ||_2
    """
    projected = U @ Vq
    phi = np.linalg.norm(projected, axis=1)
    return np.clip(phi, 0.0, 1.0)


def rayleigh_quotient(U, S):
    """
    Rayleigh quotient s(u) = u^T S u for each unit direction u.
    """
    return np.einsum("ij,jk,ik->i", U, S, U)


def certificate_bounds_from_spectrum(Q, eigvals, q=2):
    """
    Spectral certificate bounds for projection retention.

    Returns lower and upper bounds L, U for phi.
    """
    eigvals = np.asarray(eigvals, dtype=float)
    Q = np.asarray(Q, dtype=float)

    mu_1 = eigvals[0]
    mu_q = eigvals[q - 1]
    mu_q1 = eigvals[q] if len(eigvals) > q else eigvals[-1]
    mu_d = eigvals[-1]

    eps = 1e-12

    # Bound for phi^2, then take square root.
    if abs(mu_1 - mu_q1) <= eps:
        t_lower = np.zeros_like(Q)
    else:
        t_lower = (Q - mu_q1) / (mu_1 - mu_q1)

    if abs(mu_q - mu_d) <= eps:
        t_upper = np.ones_like(Q)
    else:
        t_upper = (Q - mu_d) / (mu_q - mu_d)

    t_lower = np.clip(t_lower, 0.0, 1.0)
    t_upper = np.clip(t_upper, 0.0, 1.0)

    lower = np.minimum(t_lower, t_upper)
    upper = np.maximum(t_lower, t_upper)

    L = np.sqrt(lower)
    U = np.sqrt(upper)

    return L, U


def additive_certificate_gap(phi, L, U):
    """
    Additive two-sided certificate gap:
        G = max(U - phi, phi - L)
    """
    return np.maximum(U - phi, phi - L)