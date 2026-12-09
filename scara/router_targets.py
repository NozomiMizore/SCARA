import numpy as np
import numba
from numba import njit
from .adapters import QUANTILE_INDICES
from .sampling import population_seed
from .marginals import UPPER, bisect, feasible, probability

LEVELS = np.asarray([(i + 0.5) / 32.0 for i in QUANTILE_INDICES], np.float64)


@numba.njit(cache=True)
def _interp_knots(knots, k):
    v = np.empty(5, np.float64)
    run = knots[0] if knots[0] > 0.0 else 0.0
    v[0] = run
    for j in range(1, 5):
        x = knots[j] if knots[j] > 0.0 else 0.0
        if x > run:
            run = x
        v[j] = run
    out = np.empty(k, np.float64)
    for i in range(k):
        r = (i + 0.5) / k
        if r <= LEVELS[0]:
            out[i] = v[0]
        elif r >= LEVELS[4]:
            out[i] = v[4]
        else:
            j = 0
            while not (LEVELS[j] <= r and r < LEVELS[j + 1]):
                j += 1
            slope = (v[j + 1] - v[j]) / (LEVELS[j + 1] - LEVELS[j])
            out[i] = slope * (r - LEVELS[j]) + v[j]
    return out


@numba.njit(cache=True)
def _bounded_scale(values, target_sum, upper):
    k = values.shape[0]
    w = np.empty(k, np.float64)
    any_pos = False
    for i in range(k):
        x = values[i] if values[i] > 0.0 else 0.0
        w[i] = x
        if x > 0.0:
            any_pos = True
    if target_sum <= 0.0:
        return np.zeros(k, np.float64)
    if not any_pos:
        for i in range(k):
            w[i] = 1.0
    else:
        mn = 0.0
        for i in range(k):
            if w[i] > 0.0:
                mn = w[i]
                break
        for i in range(k):
            if w[i] > 0.0 and w[i] < mn:
                mn = w[i]
        floor = mn * 1e-4
        if floor < 1e-8:
            floor = 1e-8
        for i in range(k):
            if w[i] < floor:
                w[i] = floor
    for i in range(k - 1):
        if w[i + 1] < w[i] - 1e-12:
            raise ValueError("shape is not monotone")
    mn = w[0]
    for i in range(1, k):
        if w[i] < mn:
            mn = w[i]
    lo = 0.0
    hi = upper / (mn if mn > 1e-12 else 1e-12)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        s = 0.0
        for i in range(k):
            x = w[i] * mid
            if x > upper:
                x = upper
            s += x
        if s < target_sum:
            lo = mid
        else:
            hi = mid
    scale = 0.5 * (lo + hi)
    out = np.empty(k, np.float64)
    for i in range(k):
        x = w[i] * scale
        out[i] = upper if x > upper else x
    return out


@numba.njit(cache=True)
def _upper_bound(arr, value):
    lo, hi = 0, arr.shape[0]
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] <= value:
            lo = mid + 1
        else:
            hi = mid
    return lo


@numba.njit(cache=True)
def _cdf_gene(sx, sy):
    a, b = sx.shape[0], sy.shape[0]
    total = 0.0
    for i in range(a):
        fx = _upper_bound(sx, sx[i]) / a
        fy = _upper_bound(sy, sx[i]) / b
        d = fx - fy
        total += d * d
    for j in range(b):
        fx = _upper_bound(sx, sy[j]) / a
        fy = _upper_bound(sy, sy[j]) / b
        d = fx - fy
        total += d * d
    return total / (a + b)


@numba.njit(cache=True)
def marginal_kernel(
    mu, logit, knots, n_cells, upper, pred32, k_alloc, k_pos, pi_rec, pre_scale_mean, cap_active
):
    """One (tier, action) realization for all genes.

    mu/logit: (G,) float64 feasible mean and expressing-fraction logit; knots:
    (5, G) float64; pred32: (N, G) float32, zeroed by the caller.  The value
    multiset fills the first k rows per gene (assignment is irrelevant to
    every downstream summary).
    """
    n_genes = mu.shape[0]
    for g in range(n_genes):
        m = mu[g]
        if m < 0.0:
            m = 0.0
        elif m > upper:
            m = upper
        lg = logit[g]
        if lg < -30.0:
            lg = -30.0
        elif lg > 30.0:
            lg = 30.0
        raw_pi = 1.0 / (1.0 + np.exp(-lg))
        pi_floor = m / 1.5
        pi = pi_floor + (1.0 - pi_floor) * raw_pi
        req = pi * n_cells
        k = int(np.rint(req))
        kfl = int(np.ceil(n_cells * m / upper))
        if kfl > k:
            k = kfl
        if k < 0:
            k = 0
        if k > n_cells:
            k = n_cells
        k_alloc[g] = k
        pi_rec[g] = pi
        if k == 0:
            k_pos[g] = 0
            pre_scale_mean[g] = 0.0
            cap_active[g] = 0
            continue
        kn = np.empty(5, np.float64)
        for j in range(5):
            kn[j] = knots[j, g]
        shape = _interp_knots(kn, k)
        s = 0.0
        for i in range(k):
            s += shape[i]
        pre_scale_mean[g] = s / k
        values = _bounded_scale(shape, n_cells * m, upper)
        pos = 0
        caps = 0
        for i in range(k):
            v = np.float32(values[i])
            if v > 0.0:
                pred32[i, g] = v
                pos += 1
            if values[i] == upper:
                caps += 1
        k_pos[g] = pos
        cap_active[g] = caps


@numba.njit(cache=True)
def cost_kernel(pred32, k_pos, n_cells, truth_sorted, out):
    """Per-gene (mean MSE, expressing-fraction MSE, CDF cost) from the marginal output.

    truth_sorted: (G, N) float64 ascending truth values in z coordinates.
    """
    n_genes = pred32.shape[1]
    for g in range(n_genes):
        pmean = 0.0
        tmean = 0.0
        tocc = 0.0
        for i in range(n_cells):
            pmean += pred32[i, g]
            tmean += truth_sorted[g, i]
            if truth_sorted[g, i] > 0.0:
                tocc += 1.0
        pmean /= n_cells
        tmean /= n_cells
        d = pmean - tmean
        e = k_pos[g] / n_cells - tocc / n_cells
        k = k_pos[g]
        sx = np.empty(n_cells, np.float64)
        for i in range(n_cells):
            sx[i] = pred32[i, g] if i < k else 0.0
        sx.sort()
        out[g, 0] = d * d
        out[g, 1] = e * e
        out[g, 2] = _cdf_gene(sx, truth_sorted[g])


@njit(cache=False)
def probability_marginal(mu, pi, quantiles, n, prediction, positive_count):
    for g in range(len(mu)):
        k = int(max(np.rint(pi[g] * n), np.ceil(n * mu[g] / UPPER)))
        k = min(max(k, 0), n)
        for j in range(n):
            prediction[j, g] = 0.0
        positive_count[g] = 0
        if k == 0 or mu[g] <= 0:
            continue
        values = _interp_knots(quantiles[:, g], k)
        minimum = np.inf
        any_positive = False
        for j in range(k):
            if values[j] > 0:
                minimum = min(minimum, values[j])
                any_positive = True
        if not any_positive:
            for j in range(k):
                values[j] = 1.0
        else:
            floor = max(minimum * 1e-4, 1e-8)
            for j in range(k):
                values[j] = max(values[j], floor)
        factor = bisect(values, n * mu[g], UPPER)
        for j in range(k):
            # cost_kernel consumes the first k positive entries before sorting;
            # allocator positions are irrelevant to this marginal-only risk.
            value = np.float32(min(values[j] * factor, UPPER))
            if value > 0:
                prediction[positive_count[g], g] = value
                positive_count[g] += 1


STATES = ((False, False), (False, True), (True, False), (True, True))


def cost_row(background, context, source, gmean, shape, basal, tiers, direct_cost=None):
    source, gmean, shape = (np.asarray(value, np.float32) for value in (source, gmean, shape))
    genes = len(gmean)
    assert source.shape == (7, genes) and shape.shape == (6, genes)
    assert len(tiers) == 2 and tiers[0][1] == 64
    costs = np.empty((2, 5, genes, 3), np.float32)
    maximum = max(count for _, count in tiers)
    prediction = np.empty((maximum, genes), np.float32)
    positive = np.empty(genes, np.int64)
    allocated = np.empty_like(positive)
    original_pi = np.empty(genes)
    premean = np.empty(genes)
    caps = np.empty(genes, np.int64)
    result = np.empty((genes, 3), np.float64)
    source_mean = canonical_mu(basal, source[0])
    adapted_mean = canonical_mu(basal, gmean)
    candidates = []
    for use_mean, use_occurrence in STATES:
        mean = adapted_mean if use_mean else source_mean
        candidates.append((mean, probability(background, context, mean, use_occurrence, shape[0])))
    for tier, (truth, count) in enumerate(tiers):
        assert truth.shape == (genes, count) and truth.dtype == np.float64 and np.isfinite(truth).all()
        if tier == 1 and count == 64:
            costs[1] = costs[0]
            continue
        if direct_cost is None:
            prediction[:count] = 0.0
            marginal_kernel(
                source_mean,
                source[1].astype(np.float64),
                source[2:].astype(np.float64),
                count,
                UPPER,
                prediction,
                allocated,
                positive,
                original_pi,
                premean,
                caps,
            )
            cost_kernel(prediction, positive, count, truth, result)
            costs[tier, 0] = result
        else:
            assert direct_cost.shape == (2, genes, 3) and direct_cost.dtype == np.float32
            costs[tier, 0] = direct_cost[tier]
        for index, (mean, pi) in enumerate(candidates, 1):
            probability_marginal(
                mean, pi, np.asarray(shape[1:], np.float64), count, prediction, positive
            )
            cost_kernel(prediction, positive, count, truth, result)
            costs[tier, index] = result
    assert np.isfinite(costs).all()
    return costs


def canonical_mu(basal, delta):
    return feasible(np.asarray(basal, np.float64) + np.asarray(delta, np.float64))


import hashlib


def sample(ids, n, seed, *, replace):
    ids = np.asarray(ids, np.int64)
    if not len(ids):
        raise ValueError("empty sampling population")
    rng = np.random.default_rng(seed)
    selected = ids[rng.choice(len(ids), n, replace=replace)]
    return selected, dict(
        seed=int(seed),
        n=int(n),
        replacement=bool(replace),
        ordered_ids_sha256=hashlib.sha256(selected.tobytes()).hexdigest(),
    )


def tier_records(read_cells, targets, controls, dataset, key):
    entries, tiers_data = [], []
    for tier, n0 in (("n64", 64), ("actual", None)):
        if tier == "n64":
            n = 64
            ids, rec = sample(
                targets, n, population_seed(dataset, key, tier + "_truth"), replace=(len(targets) < n)
            )
        else:
            n = int(len(targets))
            ids = np.asarray(targets, np.int64)
            rec = dict(
                n=n,
                replacement=False,
                order="fixed_population_order",
                ordered_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
            )
        if n < 1:
            raise ValueError("empty training target population")
        truth_z = np.asarray(read_cells(ids), np.float64) / 10.0
        if truth_z.ndim != 2 or len(truth_z) != n or not np.isfinite(truth_z).all():
            raise ValueError("finite registered log1p training truth required")
        truth_sorted = np.sort(truth_z, axis=0).T.copy()
        if tier == "actual" and n == 64 and np.array_equal(truth_sorted, tiers_data[0][0]):
            tiers_data.append((tiers_data[0][0], n))
        else:
            tiers_data.append((truth_sorted, n))
        _, arec = sample(controls, n, population_seed(dataset, key, tier + "_anchor"), replace=True)
        entries.append(dict(tier=tier, n=n, truth=rec, anchor=arec))
    return entries, tiers_data
