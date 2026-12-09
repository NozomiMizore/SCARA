import hashlib
import json
import numpy as np
from numba import njit
from .adapters import Z_MAX, BOUND_EPS, interpolate_knots

ETA = 1e-4


RHO_EPS = 1e-6


DIV_EPS = 1e-6


UPPER = Z_MAX * (1 - BOUND_EPS)


def feasible(mu):
    return np.clip(np.asarray(mu, np.float64), 0.0, UPPER)


def rho(mu):
    return np.clip(feasible(mu) / Z_MAX, 0.0, 1 - RHO_EPS)


def logit(value):
    return np.log(value) - np.log1p(-value)


def residual_logit(mu, pi):
    floor = rho(mu)
    return logit(
        np.clip((np.asarray(pi, np.float64) - floor) / np.maximum(1 - floor, DIV_EPS), ETA, 1 - ETA)
    )


class Background:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.genes = z["gene_names"].astype(str)
            offsets = z["curve_offsets"]
            self.curves = {
                str(c): (z["curve_x"][lo:hi].copy(), z["curve_y"][lo:hi].copy())
                for c, lo, hi in zip(z["context_names"], offsets[:-1], offsets[1:])
            }

    def curve(self, context, mu):
        return np.interp(np.log1p(feasible(mu)), *self.curves[str(context)])

    def baseline(self, context, mu):
        return residual_logit(mu, self.curve(context, mu))

    def encode(self, context, mu, pi):
        return residual_logit(mu, pi) - self.baseline(context, mu)

    def restore(self, context, mu, residual):
        """Corrected action only: do not branch on a numerical residual==0."""
        floor = rho(mu)
        v = self.baseline(context, mu) + np.asarray(residual, np.float64)
        return floor + (1 - floor) / (1 + np.exp(-np.clip(v, -30, 30)))

    def background(self, context, mu):
        """Structural action: preserve original curve/rounding before capacity."""
        return self.curve(context, mu)


@njit(cache=False, nogil=True)
def pairwise_capped(values, factor, upper, start, n):
    if n < 8:
        out = -0.0
        for i in range(n):
            out += min(values[start + i] * factor, upper)
        return out
    if n <= 128:
        r0 = min(values[start] * factor, upper)
        r1 = min(values[start + 1] * factor, upper)
        r2 = min(values[start + 2] * factor, upper)
        r3 = min(values[start + 3] * factor, upper)
        r4 = min(values[start + 4] * factor, upper)
        r5 = min(values[start + 5] * factor, upper)
        r6 = min(values[start + 6] * factor, upper)
        r7 = min(values[start + 7] * factor, upper)
        end = n - (n % 8)
        for i in range(8, end, 8):
            r0 += min(values[start + i] * factor, upper)
            r1 += min(values[start + i + 1] * factor, upper)
            r2 += min(values[start + i + 2] * factor, upper)
            r3 += min(values[start + i + 3] * factor, upper)
            r4 += min(values[start + i + 4] * factor, upper)
            r5 += min(values[start + i + 5] * factor, upper)
            r6 += min(values[start + i + 6] * factor, upper)
            r7 += min(values[start + i + 7] * factor, upper)
        out = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
        for i in range(end, n):
            out += min(values[start + i] * factor, upper)
        return out
    half = n // 2
    half -= half % 8
    return pairwise_capped(values, factor, upper, start, half) + pairwise_capped(
        values, factor, upper, start + half, n - half
    )


@njit(cache=False, nogil=True)
def bisect(values, target, upper):
    minimum = values[0]
    for v in values:
        minimum = min(minimum, v)
    lo = 0.0
    hi = upper / max(minimum, 1e-12)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if pairwise_capped(values, mid, upper, 0, len(values)) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def bounded_scale(values, target_sum, upper):
    values = np.maximum(np.asarray(values, np.float64), 0.0)
    if target_sum <= 0:
        return np.zeros_like(values)
    if not len(values) or target_sum > len(values) * upper + 1e-8:
        raise ValueError("infeasible capped simplex")
    if not np.any(values > 0):
        values = np.ones_like(values)
    else:
        floor = max(float(values[values > 0].min()) * 1e-4, 1e-8)
        values = np.maximum(values, floor)
    if np.any(np.diff(values) < -1e-12):
        raise ValueError("positive quantile shape is not monotone")
    out = np.minimum(values * bisect(values, target_sum, upper), upper)
    if np.any(np.diff(out) < -1e-10):
        raise RuntimeError("capped scaling changed positive-rank ordering")
    return out


def cell_hash(cell_ids, gene, population, seed):
    """SplitMix64 keyed by the explicit population, gene and tie-breaking seed."""
    ids = np.asarray(cell_ids)
    assert ids.ndim == 1 and np.issubdtype(ids.dtype, np.integer) and (ids >= 0).all()
    key = json.dumps(
        [str(population), str(gene), int(seed)], ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    salt = np.uint64(int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little"))
    with np.errstate(over="ignore"):
        value = ids.astype(np.uint64) + salt + np.uint64(0x9E3779B97F4A7C15)
        value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return value ^ (value >> np.uint64(31))


def control_order(anchor_expression, cell_ids, genes, population, seed=42):
    anchors = np.asarray(anchor_expression)
    ids, genes = np.asarray(cell_ids), np.asarray(genes)
    assert anchors.ndim == 2 and anchors.shape == (len(ids), len(genes))
    assert np.isfinite(anchors).all()
    position = np.arange(len(ids), dtype=np.int64)
    return [
        np.lexsort((position, cell_hash(ids, gene, population, seed), anchors[:, index]))
        for index, gene in enumerate(genes)
    ]


def probability(background, context, mu, corrected, residual):
    """Candidate identity is explicit; never dispatch on residual equality."""
    mu = feasible(mu)
    structural = background.background(context, mu)
    learned = background.restore(context, mu, residual)
    return np.where(np.asarray(corrected, bool), learned, structural)


def column(mu, pi, knots, order):
    # Keep the reference's intermediate Float32 z then Float32 *10 ordering.
    n = len(order)
    mu = float(np.clip(mu, 0.0, UPPER))
    pi = float(pi)
    assert n > 0 and np.isfinite(mu) and np.isfinite(pi) and 0 <= pi <= 1
    k = int(np.clip(max(np.rint(pi * n), np.ceil(n * mu / UPPER)), 0, n))
    output = np.zeros(n, np.float32)
    if k:
        values = bounded_scale(interpolate_knots(np.asarray(knots, np.float64), k), n * mu, UPPER)
        output[np.asarray(order)[-k:]] = values
    return np.asarray(output * 10.0, np.float32)


def emit(mu, pi, quantiles, orders):
    mu = feasible(mu)
    pi = np.asarray(pi, np.float64)
    q = np.asarray(quantiles)
    assert mu.ndim == 1 and pi.shape == mu.shape and q.shape == (5, len(mu)) and len(orders) == len(mu)
    result = np.empty((len(orders[0]), len(mu)), np.float32)
    for g, order in enumerate(orders):
        result[:, g] = column(mu[g], pi[g], q[:, g], order)
    residual = float(np.max(np.abs(result.mean(0, dtype=np.float64) / 10.0 - mu)))
    assert np.isfinite(result).all() and (result >= 0).all() and residual <= 2e-6
    return result


@njit(cache=True)
def _left_right(sorted_values: np.ndarray, value: float) -> tuple[int, int]:
    lo, hi = 0, len(sorted_values)
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_values[mid] < value:
            lo = mid + 1
        else:
            hi = mid
    left = lo
    lo, hi = left, len(sorted_values)
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_values[mid] <= value:
            lo = mid + 1
        else:
            hi = mid
    return left, lo


@njit(cache=False, nogil=True)
def implicit_midrank(positive, cells, controls):
    zero_count = cells - len(positive)
    start = 0
    while start < len(positive) and positive[start] == 0.0:
        start += 1
    zero_count += start
    total = 0.0
    if zero_count:
        left, right = _left_right(controls, 0.0)
        total += zero_count * (left + right) / (2.0 * len(controls))
    while start < len(positive):
        stop = start + 1
        while stop < len(positive) and positive[stop] == positive[start]:
            stop += 1
        left, right = _left_right(controls, positive[start])
        total += (stop - start) * (left + right) / (2.0 * len(controls))
        start = stop
    return total / cells


def positive_values(mean, probability, knots, cells):
    mean = float(np.clip(mean, 0.0, UPPER))
    count = int(
        np.clip(max(np.rint(float(probability) * cells), np.ceil(cells * mean / UPPER)), 0, cells)
    )
    if not count:
        return np.empty(0, np.float64)
    values = bounded_scale(interpolate_knots(np.asarray(knots, np.float64), count), cells * mean, UPPER)
    # Original column first assigns Float64 z into Float32, then multiplies by10.
    return (values.astype(np.float32) * np.float32(10.0)).astype(np.float64)
