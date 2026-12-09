"""Full-gene, identity-level training risk for one candidate column replacement."""

import math
import numba
import numpy as np
from pdex._math import _expm1_vec, log2_fold_change
from .marginals import column
from .objectives import NativeUnit, IdentityObjective
from scipy.stats import false_discovery_control
import polars as pl


def frequencies(values):
    x = np.asarray(values)
    if x.dtype != np.float32 or x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("nonempty actual float32 marginal")
    vals, counts = np.unique(x, return_counts=True)
    if vals[0] < 0:
        raise ValueError("negative log1p marginal")
    return vals, counts.astype(np.int64)


@numba.njit(cache=True)
def _mwu_counts(xv, xc, yv, yc):
    n1, n2 = 0, 0
    for c in xc:
        n1 += c
    for c in yc:
        n2 += c
    i, j, less_y = 0, 0, 0
    twice_u = np.int64(0)
    tie_term = 0.0
    while i < len(xv) or j < len(yv):
        if i == len(xv):
            nx, ny = 0, yc[j]
            j += 1
        elif j == len(yv):
            nx, ny = xc[i], 0
            i += 1
        elif xv[i] < yv[j]:
            nx, ny = xc[i], 0
            i += 1
        elif yv[j] < xv[i]:
            nx, ny = 0, yc[j]
            j += 1
        else:
            nx, ny = xc[i], yc[j]
            i += 1
            j += 1
        twice_u += nx * (2 * less_y + ny)
        less_y += ny
        t = float(nx + ny)
        tie_term += t * t * t - t
    u1 = float(twice_u) / 2.0
    n = n1 + n2
    # Preserve the operation order of the frozen official backend.
    variance = n1 * n2 / 12.0 * ((n + 1.0) - tie_term / (n * (n - 1.0)))
    if variance <= 0.0:
        return u1, 1.0, tie_term
    u = max(u1, n1 * n2 - u1)
    z = (u - n1 * n2 / 2.0 - 0.5) / math.sqrt(variance)
    p = (0.5 * math.erfc(z / math.sqrt(2.0))) * 2.0
    return u1, min(1.0, max(0.0, p)), tie_term


def mwu_from_frequencies(target, control):
    if int(np.sum(target[1])) <= 0 or int(np.sum(control[1])) <= 0:
        raise ValueError("nonempty fixed target/control populations")
    return _mwu_counts(target[0], target[1], control[0], control[1])


@numba.njit(cache=True)
def _ordered_sum32(values):
    total = np.float32(0.0)
    for v in values:
        total = np.float32(total + v)
    return total


def ordered_mean32(values):
    values = np.asarray(values)
    if values.dtype != np.float32 or values.ndim != 1 or not len(values):
        raise ValueError("actual float32 nonempty column")
    return np.float32(_ordered_sum32(values) / len(values))


@numba.njit(cache=True)
def replace_frequencies(values, counts, remove_values, remove_counts, add_values, add_counts):
    """Sorted exact Float32 union with integer counts, no histogram bins."""
    out_values = np.empty(len(values) + len(add_values), np.float32)
    out_counts = np.empty(len(values) + len(add_values), np.int64)
    i = j = k = size = 0
    while i < len(values) or j < len(add_values):
        if i == len(values):
            value, count = add_values[j], add_counts[j]
            j += 1
        elif j == len(add_values) or values[i] < add_values[j]:
            value, count = values[i], counts[i]
            i += 1
        elif add_values[j] < values[i]:
            value, count = add_values[j], add_counts[j]
            j += 1
        else:
            value, count = values[i], counts[i] + add_counts[j]
            i += 1
            j += 1
        if k < len(remove_values) and remove_values[k] < value:
            raise ValueError("removed group is absent from actual background")
        if k < len(remove_values) and remove_values[k] == value:
            count -= remove_counts[k]
            k += 1
        if count < 0:
            raise ValueError("removed counts exceed actual background")
        if count:
            out_values[size], out_counts[size] = value, count
            size += 1
    if k != len(remove_values):
        raise ValueError("unconsumed removed background group")
    return out_values[:size], out_counts[:size]


class BackgroundScorer:
    def __init__(
        self,
        unit,
        background_frequencies,
        control_frequencies,
        mean32,
        mean64,
        control_mean32,
        column_reader,
    ):
        """Caller binds all fields to the same actual policy selection mask.

        column_reader(g) returns the canonical pooled Float32 A[:,g], through
        streamed C/P column selection; it need not store a dense full A matrix.
        """
        self.unit = unit
        self.target = tuple(background_frequencies)
        self.control = tuple(control_frequencies)
        self.mean32 = np.asarray(mean32).copy()
        self.mean64 = np.asarray(mean64, np.float64).copy()
        control_mean32 = np.asarray(control_mean32)
        genes = len(unit.genes)
        if (
            len(self.target) != genes
            or len(self.control) != genes
            or self.mean32.shape != (genes,)
            or self.mean32.dtype != np.float32
            or self.mean64.shape != (genes,)
            or control_mean32.shape != (genes,)
            or control_mean32.dtype != np.float32
            or not callable(column_reader)
            or not np.isfinite(self.mean32).all()
            or not np.isfinite(self.mean64).all()
            or not np.isfinite(control_mean32).all()
        ):
            raise ValueError("complete actual background/control summary fields")
        ns = [int(np.sum(f[1])) for f in self.target]
        cs = [int(np.sum(f[1])) for f in self.control]
        if not ns or min(ns) <= 0 or len(set(ns)) != 1 or min(cs) <= 0 or len(set(cs)) != 1:
            raise ValueError("fixed complete target/control population sizes")
        self.n = ns[0]
        self.read_column = column_reader
        self.control_bulk = _expm1_vec(control_mean32)
        self.p = np.asarray(
            [mwu_from_frequencies(t, c)[1] for t, c in zip(self.target, self.control)], np.float64
        )
        self.lfc = log2_fold_change(_expm1_vec(self.mean32), self.control_bulk, 0.0)
        self.reference_metrics = unit.metrics(self.p, self.lfc, self.mean64)
        self._gene = None
        self._column = None


class ActionBackgroundScorer(BackgroundScorer):
    def replacement(self, gene, start, stop, candidate):
        gene = int(gene)
        z = np.asarray(candidate)
        if (
            not 0 <= gene < len(self.target)
            or not 0 <= start < stop <= self.n
            or z.shape != (stop - start,)
            or z.dtype != np.float32
            or not np.isfinite(z).all()
            or np.any(z < 0)
        ):
            raise ValueError("Complete feasible context column")
        if self._gene != gene:
            col = np.asarray(self.read_column(gene))
            if col.shape != (self.n,) or col.dtype != np.float32 or not np.isfinite(col).all():
                raise ValueError("Complete pooled C column")
            if not all(np.array_equal(a, b) for a, b in zip(frequencies(col), self.target[gene])):
                raise ValueError("C background frequency drift")
            self._gene, self._column = gene, col.copy()
        current = self._column[start:stop]
        if np.array_equal(z, current):
            return self.reference_metrics, dict(exact_C_reuse=True)
        updated = replace_frequencies(*self.target[gene], *frequencies(current), *frequencies(z))
        if int(updated[1].sum()) != self.n:
            raise ValueError("Pooled population changed")
        u, p, ties = mwu_from_frequencies(updated, self.control[gene])
        col = self._column.copy()
        col[start:stop] = z
        mean32, mean64 = ordered_mean32(col), col.mean(dtype=np.float64)
        means = self.mean32.copy()
        means[gene] = mean32
        lfc = log2_fold_change(_expm1_vec(means), self.control_bulk, 0.0)[gene]
        old = self.p[gene], self.lfc[gene], self.mean64[gene]
        try:
            self.p[gene], self.lfc[gene], self.mean64[gene] = p, lfc, mean64
            metrics = self.unit.metrics(self.p, self.lfc, self.mean64)
        finally:
            self.p[gene], self.lfc[gene], self.mean64[gene] = old
        return metrics, dict(
            exact_C_reuse=False,
            U=float(u),
            p=float(p),
            tie_term=float(ties),
            mean32=float(mean32),
            mean64=float(mean64),
        )


def replacement_risk(scorer, objective, reference, unit_index, gene, start, stop, candidate):
    metric, statistics = scorer.replacement(gene, start, stop, candidate)
    changed = list(reference)
    changed[unit_index] = metric
    return objective.loss(changed), statistics


def identity_risks(identity, genes, sampled, contexts, units, scale):
    """Contexts are in canonical order within unit. Each unit owns its matched controls.

    Context fields: anchor (log1p [N,G]), truth (log1p [N,G]), covered, bank,
    and orders (one target-cell permutation per gene). Units have contexts and controls.
    """
    scorers, offsets, labels = [], {}, []
    for ui, unit in enumerate(units):
        ids = unit["contexts"]
        pred = np.concatenate([contexts[i]["anchor"] for i in ids])
        truth = np.concatenate([contexts[i]["truth"] for i in ids])
        ctrl = np.asarray(unit["controls"], np.float32)

        def ordered(matrix):
            return np.asarray([ordered_mean32(matrix[:, j]) for j in range(matrix.shape[1])], np.float32)

        control_freq = [frequencies(c) for c in ctrl.T]
        control_mean = ordered(ctrl)
        p = np.asarray(
            [mwu_from_frequencies(frequencies(c), f)[1] for c, f in zip(truth.T, control_freq)]
        )
        fold_change = log2_fold_change(_expm1_vec(ordered(truth)), _expm1_vec(control_mean), 0.0)
        tables = pl.DataFrame(
            dict(
                target=[identity] * len(genes),
                feature=list(genes),
                p_value=p,
                fdr=false_discovery_control(p),
                log2_fold_change=fold_change,
            )
        )
        label = NativeUnit(tables, genes, truth.mean(0, dtype=np.float64), identity)
        labels.append(label)
        summary = ActionBackgroundScorer(
            label,
            [frequencies(c) for c in pred.T],
            control_freq,
            ordered(pred),
            pred.mean(0, dtype=np.float64),
            control_mean,
            lambda g, p=pred: p[:, g],
        )
        scorers.append(summary)
        start = 0
        for index in ids:
            end = start + len(contexts[index]["anchor"])
            offsets[index] = ui, start, end
            start = end
    objective = IdentityObjective(labels, scale)
    reference = [s.reference_metrics for s in scorers]
    risks = np.full((len(contexts), len(sampled), 9), objective.loss(reference)["J"], np.float64)
    for i, context in enumerate(contexts):
        if not context["covered"]:
            continue
        bank = context["bank"]
        ui, start, stop = offsets[i]
        for j, g in enumerate(sampled):
            for action in range(9):
                candidate = column(
                    bank["means"][action, g],
                    bank["probabilities"][action, g],
                    bank["quantiles"][:, g],
                    context["orders"][g],
                )
                risks[i, j, action] = replacement_risk(
                    scorers[ui], objective, reference, ui, g, start, stop, candidate
                )[0]["J"]
    return risks


def zero_birth(c, bank):
    mask = np.zeros(c.shape[1], bool)
    order = np.arange(len(c))
    for gene in np.flatnonzero(~np.any(c > 0, axis=0)):
        if np.all(bank["means"][:, gene] == bank["means"][0, gene]):
            continue
        for ai in range(1, 9):
            values = column(
                bank["means"][ai, gene],
                bank["probabilities"][ai, gene],
                bank["quantiles"][:, gene],
                order,
            )
            if np.any(values > 0):
                mask[gene] = True
                break
    return mask


def identity_training_record(dataset, fold, identity, genes, contexts, units, scale, read_controls=None):
    """contexts carry out-of-fold endpoint predictions and actual control-assigned anchors."""
    from .decisions import ACTIONS, features, ControlStatistics, sample_genes
    from .adapters import fold_of

    if fold_of(dataset, identity) != fold:
        raise ValueError("Identity must belong to the held fold")
    masks = [zero_birth(c["anchor"], c["bank"]) for c in contexts if c["covered"]]
    sample = sample_genes(
        np.logical_or.reduce(masks),
        dataset=dataset,
        fold=fold,
        identity=identity,
        context="complete_identity",
    )
    selected = sample["genes"]
    inputs = np.zeros((len(contexts), len(selected), 9, 16), np.float64)
    inputs[..., -1] = ACTIONS
    for i, c in enumerate(contexts):
        if c["covered"]:
            values = c["feature_controls"]
            control = ControlStatistics(
                read_controls(values, selected) if read_controls else values[:, selected]
            )
            inputs[i], _ = features(
                c["bank"],
                selected,
                len(c["anchor"]),
                control,
                c["source_mean"][selected],
                c["adapted_mean"][selected],
            )
    return dict(
        identity=identity,
        fold=fold,
        features=inputs,
        gene_weights=sample["weights"],
        learnable_contexts=np.array([c["covered"] for c in contexts]),
        J_risks=identity_risks(identity, genes, selected, contexts, units, scale),
    )
