"""Complete-population training risk for candidate responses.

MWU counts and emitted means are prepared separately. This module always
recomputes full-gene BH and calls the frozen Cell-Eval metric functions. It
deliberately preserves DE Float32 casts and the Polars log10/rank paths.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import polars as pl
from scipy.stats import false_discovery_control
from cell_eval._types._de import initialize_de_comparison
from cell_eval.metrics._de import compute_pr_auc, DEDirectionMatch, DESpearmanLFC


@dataclass(frozen=True)
class UnitMetrics:
    ap: float
    direction: float
    lfc: float
    mse: float


class NativeUnit:
    """One complete registered pooled identity or external context unit."""

    def __init__(self, real_de, genes, real_mean, identity):
        self.identity = str(identity)
        self.genes = list(map(str, genes))
        if len(set(self.genes)) != len(self.genes):
            raise ValueError("duplicate evaluation genes")
        frame = real_de if isinstance(real_de, pl.DataFrame) else pl.DataFrame(real_de)
        if set(frame["feature"].to_list()) != set(self.genes) or frame.height != len(self.genes):
            raise ValueError("complete real DE record coverage")
        if set(map(str, frame["target"].to_list())) != {self.identity}:
            raise ValueError("one complete evaluation unit identity")
        order = {gene: index for index, gene in enumerate(self.genes)}
        frame = (
            frame.with_columns(pl.col("feature").cast(pl.String).replace_strict(order).alias("__order"))
            .sort("__order")
            .drop("__order")
        )
        for name in ("p_value", "fdr"):
            if frame[name].null_count():
                raise ValueError("missing necessary real DE " + name)
            probabilities = np.asarray(frame[name].to_numpy(), np.float64)
            if (
                not np.isfinite(probabilities).all()
                or (probabilities < 0).any()
                or (probabilities > 1).any()
            ):
                raise ValueError("invalid real DE probabilities " + name)
        if frame["log2_fold_change"].null_count():
            raise ValueError("missing necessary real LFC")
        real_lfc = frame["log2_fold_change"].to_numpy()
        if np.isnan(real_lfc).any():
            raise ValueError("unexpected missing real LFC")
        template = pl.DataFrame(
            dict(
                target=[self.identity] * len(self.genes),
                feature=self.genes,
                p_value=np.ones(len(self.genes)),
                fdr=np.ones(len(self.genes)),
                log2_fold_change=np.zeros(len(self.genes)),
            )
        )
        self.comparison = initialize_de_comparison(frame, template)
        real = self.comparison.real
        significant = real.filter_to_significant()
        count = significant.height
        self.ap_available = 0 < count < len(self.genes)
        self.direction_available = count > 0
        self.lfc_available = count >= 2 and significant["log2_fold_change"].n_unique() > 1
        self.significant_indices = np.asarray(
            [order[str(g)] for g in significant["feature"].cast(pl.String).to_list()], np.int64
        )
        self.pred_template = self.comparison.pred.data
        self.real_mean = np.asarray(real_mean, np.float64)
        if self.real_mean.shape != (len(self.genes),) or not np.isfinite(self.real_mean).all():
            raise ValueError("finite full-gene true pseudobulk")

    def metrics(self, pvalues, lfc, mean):
        p, fold, mean = np.asarray(pvalues, np.float64), np.asarray(lfc), np.asarray(mean, np.float64)
        if any(v.shape != self.real_mean.shape for v in (p, fold, mean)):
            raise ValueError("full-gene candidate arrays")
        if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError("invalid complete candidate p vector")
        if np.isnan(fold).any() or not np.isfinite(mean).all():
            raise ValueError("unexpected candidate missing LFC/mean")
        # scipy's official complete-vector BH, then the official DE dtype.
        q = false_discovery_control(p)
        pred = self.pred_template.with_columns(
            pl.Series("p_value", p.astype(np.float32)),
            pl.Series("fdr", q.astype(np.float32)),
            pl.Series("log2_fold_change", fold.astype(np.float32)),
            pl.Series("abs_log2_fold_change", np.abs(fold).astype(np.float32)),
        )
        # Private unit object: replacement changes no other action/reference.
        self.comparison.pred.data = pred
        ap = compute_pr_auc(self.comparison)[self.identity] if self.ap_available else float("nan")
        direction = (
            DEDirectionMatch()(self.comparison).get(self.identity, float("nan"))
            if self.direction_available
            else float("nan")
        )
        correlation = (
            DESpearmanLFC()(self.comparison).get(self.identity, float("nan"))
            if self.lfc_available
            else float("nan")
        )
        if self.lfc_available and not np.isfinite(correlation):
            if len(np.unique(fold.astype(np.float32)[self.significant_indices])) > 1:
                raise ValueError("nonconstant candidate has unexpected undefined LFC correlation")
        mse = float(np.mean((mean - self.real_mean) ** 2, dtype=np.float64))
        if self.ap_available and not np.isfinite(ap):
            raise ValueError("unexpected undefined candidate AP")
        if self.direction_available and not np.isfinite(direction):
            raise ValueError("unexpected undefined candidate direction")
        # NaN correlation from a constant candidate is handled as maximal loss;
        # its target-defined availability mask is never changed by the action.
        return UnitMetrics(float(ap), float(direction), float(correlation), mse)


class IdentityObjective:
    """Fixed target masks; canonical context averages precede family means."""

    def __init__(self, units, s_fold_squared, weights=None):
        self.units = tuple(units)
        if not self.units:
            raise ValueError("complete identity requires evaluation units")
        self.scale = float(s_fold_squared)
        if not np.isfinite(self.scale) or self.scale < 1e-12:
            raise ValueError("formal-complement scale contract")
        self.weights = np.ones(len(self.units)) if weights is None else np.asarray(weights, np.float64)
        if (
            self.weights.shape != (len(self.units),)
            or not np.isfinite(self.weights).all()
            or not (self.weights > 0).all()
        ):
            raise ValueError("canonical positive context weights")

    def _average(self, values, mask):
        mask = np.asarray(mask, bool)
        if not mask.any():
            return None
        values = np.asarray(values, np.float64)[mask]
        if not np.isfinite(values).all():
            raise ValueError("unexpected nonfinite available loss")
        return float(np.average(values, weights=self.weights[mask]))

    def loss(self, metrics):
        if len(metrics) != len(self.units):
            raise ValueError("complete identity metric coverage")
        ap = self._average([1 - m.ap for m in metrics], [u.ap_available for u in self.units])
        direction = self._average(
            [1 - m.direction for m in metrics], [u.direction_available for u in self.units]
        )
        lfc = self._average(
            [(1 - m.lfc) / 2 if np.isfinite(m.lfc) else 1.0 for m in metrics],
            [u.lfc_available for u in self.units],
        )
        effect_items = [v for v in (direction, lfc) if v is not None]
        effect = float(np.mean(effect_items)) if effect_items else None
        mse = self._average([m.mse for m in metrics], [True] * len(self.units))
        mean = mse / (mse + self.scale)
        families = [v for v in (ap, effect, mean) if v is not None]
        return dict(
            J=float(np.mean(families)),
            AP=ap,
            effect=effect,
            direction=direction,
            LFC=lfc,
            bounded_MSE=mean,
            MSE=mse,
            available_families=len(families),
        )

    def single_action_delta(self, reference_metrics, unit_index, changed_metrics):
        if not 0 <= unit_index < len(self.units):
            raise ValueError("registered evaluation unit")
        changed = list(reference_metrics)
        changed[unit_index] = changed_metrics
        before, after = self.loss(reference_metrics), self.loss(changed)
        return before["J"] - after["J"], before, after
