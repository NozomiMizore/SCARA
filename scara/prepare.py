"""Construct the two response spaces from formal-training observations."""

import numpy as np
from sklearn.isotonic import IsotonicRegression
from .adapters import build_bases, fold_cache_arrays, fold_of, huber_center


def fit_control_curve(blocks):
    """Blocks contain the registered formal-train controls in cell × gene log1p."""
    total = positive = None
    n = 0
    for block in blocks:
        x = np.asarray(block, np.float64) / 10.0
        if x.ndim != 2 or not np.isfinite(x).all() or (x < 0).any():
            raise ValueError("Expected finite nonnegative control expression")
        if total is None:
            total = np.zeros(x.shape[1], np.float64)
            positive = np.zeros(x.shape[1], np.int64)
        n += len(x)
        total += x.sum(0)
        positive += (x > 0).sum(0)
    if n == 0:
        raise ValueError("Empty formal-train control pool")
    reg = IsotonicRegression(increasing=True, y_min=0, y_max=1, out_of_bounds="clip")
    reg.fit(np.log1p(total / n), positive / n, sample_weight=np.ones(len(total)))
    return reg.X_thresholds_, reg.y_thresholds_


def prepare(dataset, raw, responses, memberships, background, fold=None, *, allow_small_mean_basis=False):
    ids = np.asarray(raw["train_perturbations"]).astype(str)
    keep = (
        np.ones(len(ids), bool)
        if fold is None
        else np.array([fold_of(dataset, ident) != fold for ident in ids])
    )
    admitted = ~np.isin(responses["identities"], ids[~keep])
    mean_basis, shape_basis, _ = build_bases(responses, admitted, allow_small_mean_basis=allow_small_mean_basis)
    mean = fold_cache_arrays(raw, mean_basis, keep, "mean")
    shape = fold_cache_arrays(raw, shape_basis, keep, "shape")
    mean["FIT_MASK"] = shape["FIT_MASK"] = keep
    lookup = {str(key): i for i, key in enumerate(responses["keys"])}
    target = np.array([lookup[str(key)] for key in raw["train_keys"]])
    residual = np.stack(
        [
            background.encode(
                str(c), np.asarray(mu, np.float64) / 10.0, 1.0 - np.asarray(zero, np.float64)
            ).astype(np.float32)
            for c, mu, zero in zip(responses["basals"], responses["pert_mean"], responses["zero"])
        ]
    )
    source = np.zeros(raw["descriptor_gene"][:, 1].shape, dtype=np.float32)
    if len(source) != len(memberships):
        raise ValueError("Source membership count differs from the descriptor count")
    for i, groups in enumerate(memberships):
        if groups:
            averages = np.asarray([residual[g].mean(0, dtype=np.float64) for g in groups], np.float32)
            source[i] = huber_center(averages)
    for name, values in [("descriptor", source), ("target", residual[target])]:
        gene = shape[name + "_gene"] = np.array(raw[name + "_gene"], dtype=np.float32, copy=True)
        gene[:, 1] = values
        shape[name + "_module"][:, 1] = values @ shape_basis
    shape["TARGET_PI"] = 1.0 - np.asarray(responses["zero"][target], np.float32)
    return mean, shape


def basal_statistics_z(cells_log1p: np.ndarray) -> np.ndarray:
    """mean, positive fraction, positive std in z coordinates for each gene."""
    values = np.asarray(cells_log1p, dtype=np.float32) / 10.0
    if values.ndim != 2 or not len(values) or values.shape[1] != 2000:
        raise ValueError("Expected nonempty cell by 2000-gene population")
    positive = values > 0
    n_positive = positive.sum(0)
    positive_mean = values.sum(0, dtype=np.float64) / np.maximum(n_positive, 1)
    positive_std = np.sqrt(
        np.maximum(0.0, ((values - positive_mean) ** 2 * positive).sum(0) / np.maximum(n_positive, 1))
    )
    return np.column_stack((values.mean(0, dtype=np.float64), positive.mean(0), positive_std)).astype(
        np.float64
    )


def source_features(
    groups, source_rows, source_statistics, residual_rows, target_cells, source_n, n_output, internal
):
    """Return observed source descriptors, background residuals and four-state router inputs.

    groups are indices of eligible source populations. Each subgroup contributes one observation.
    source_rows has shape (population, 7, gene). source_statistics holds matched-control summaries.
    """
    from .decisions import basal_stats, router_features

    units = np.asarray(
        [np.asarray(source_rows[group], np.float32).mean(0) for group in groups], np.float32
    )
    if not len(units):
        genes = source_rows.shape[-1]
        return np.zeros((7, genes), np.float32), np.zeros(genes, np.float32), None
    source = huber_center(units)
    mad = np.median(abs(units - np.median(units, axis=0)), axis=0).astype(np.float32)
    rs = np.asarray([residual_rows[g].mean(0, dtype=np.float64) for g in groups], np.float32)
    residual = huber_center(rs)
    stats = np.asarray([np.mean(source_statistics[g], axis=0, dtype=np.float64) for g in groups])
    stats = stats.mean(0) if internal else stats.mean(0, dtype=np.float64).astype(np.float32)
    target = basal_statistics_z(target_cells) if internal else basal_stats(target_cells)
    raw = router_features(source, target, stats, mad, len(groups), source_n, n_output)
    raw[:, 1] = residual
    raw[:, 17] = np.median(abs(rs - np.median(rs, axis=0)), axis=0)
    return source, residual, raw
