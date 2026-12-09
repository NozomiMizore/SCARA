"""Evaluate matching predicted and measured log1p populations in the paper coordinates."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .measure import native_es, _pds

ROOT = Path(__file__).resolve().parents[1]
METRICS = json.loads((ROOT / "configs/metrics.json").read_text())
PRIMARY = ("pbmc", "nadig")
DATASETS = (*PRIMARY, "sciplex3", "frangieh21", "op3")


def ranking(real_q, predicted_q):
    import polars as pl

    real = np.asarray(real_q, np.float64)
    pred = np.asarray(predicted_q, np.float64)
    if real.ndim != 1 or not len(real) or real.shape != pred.shape:
        raise ValueError("Aligned, nonempty gene vectors required")
    for q in (real, pred):
        if np.any((q < 0) | (q > 1)):
            raise ValueError("FDR outside [0,1]")
    y = real.astype(np.float32) < np.float32(0.05)
    if y.all() or not y.any():
        return np.nan, np.nan
    q32 = pl.Series(np.where(np.isnan(pred), 1.0, pred)).cast(pl.Float32)
    scores = (-q32.log10()).to_numpy()
    order = np.argsort(-scores, kind="stable")
    values = scores[order]
    ends = np.r_[np.flatnonzero(values[1:] != values[:-1]), len(values) - 1]
    tp = np.cumsum(y[order], dtype=np.int64)[ends]
    fp = ends + 1 - tp
    dt = np.diff(np.r_[0, tp])
    df = np.diff(np.r_[0, fp])
    return np.sum(dt * (tp / (ends + 1))) / tp[-1], np.sum(df * (tp - 0.5 * dt)) / (tp[-1] * fp[-1])


def aggregate(frame, dataset):
    cols = list(METRICS.values())
    if frame.duplicated(["context", "identity"]).any():
        raise ValueError("Repeated evaluation unit")
    if dataset in PRIMARY:
        return frame[cols].mean()
    return frame.groupby("context")[cols].mean().mean()


def evaluate(pred_path, real_path, dataset, control, out, native=False):
    import anndata as ad
    from scipy import sparse
    from .de import prepare_control, frame
    from .bulk import official_rows, normalization_info

    pred = ad.read_h5ad(pred_path, backed="r")
    real = ad.read_h5ad(real_path, backed="r")

    def read(matrix, rows):
        value = matrix[rows]
        return np.asarray(value.toarray() if sparse.issparse(value) else value, np.float32)

    def genes_of(data):
        return np.asarray(data.var.get("gene_name", data.var_names)).astype(str)

    try:
        genes = genes_of(real)
        np.testing.assert_array_equal(genes, genes_of(pred))
        if len(set(genes)) != len(genes) or real.shape != pred.shape:
            raise ValueError("Gene order and matched population shapes required")
        labels = real.obs["condition"].astype(str).to_numpy()
        np.testing.assert_array_equal(labels, pred.obs["condition"].astype(str))
        donors = real.obs["donor"].astype(str).to_numpy()
        np.testing.assert_array_equal(donors, pred.obs["donor"].astype(str))
        contexts = np.full(len(labels), "") if dataset in PRIMARY else donors
        groups = []
        for context in sorted(set(contexts)):
            mask = contexts == context
            ci = np.flatnonzero(mask & (labels == control))
            if not len(ci):
                raise ValueError(f"Missing matched controls in {context}")
            ctrl = read(real.X, ci)
            for start in range(0, len(ci), 2048):
                np.testing.assert_array_equal(
                    ctrl[start : start + 2048], read(pred.X, ci[start : start + 2048])
                )
            ref = prepare_control(ctrl)
            info = normalization_info(ctrl)
            control_mean = ctrl.mean(0, dtype=np.float64)
            rows, px, rx = [], [], []
            identities = sorted(set(labels[mask]) - {control})
            for identity in identities:
                ix = np.flatnonzero(mask & (labels == identity))
                p, t = read(pred.X, ix), read(real.X, ix)
                dp, ps = frame(p, ref, genes, identity)
                dr, rs = frame(t, ref, genes, identity)
                if dataset in PRIMARY:
                    result, _, _ = official_rows(identity, genes, p, t, ctrl, dp, dr, info)
                else:
                    from tempfile import TemporaryDirectory
                    from cell_eval import MetricsEvaluator
                    from cell_eval.metrics._impl import metrics_registry

                    for unused in ("edistance", "pearson_edistance", "clustering_agreement"):
                        metrics_registry.metrics.pop(unused, None)
                    obs = real.obs.iloc[np.r_[ix, ci]].copy()

                    def cells(x):
                        pair = ad.AnnData(np.concatenate((x, ctrl)), obs=obs.copy(), var=real.var.copy())
                        pair.var_names = genes
                        return pair

                    with TemporaryDirectory() as work:
                        evaluator = MetricsEvaluator(
                            cells(p),
                            cells(t),
                            pert_col="condition",
                            control_pert=control,
                            de_pred=dp,
                            de_real=dr,
                            num_threads=1,
                            outdir=work,
                        )
                        result, _ = evaluator.compute(
                            profile="full", write_csv=False, break_on_error=True
                        )
                row = result.to_dicts()[0]
                if not native:
                    row["pr_auc"], row["roc_auc"] = ranking(rs["q"], ps["q"])
                rows.append(dict(row, context=context, identity=identity))
                px.append(p.mean(0, dtype=np.float64) - control_mean)
                rx.append(t.mean(0, dtype=np.float64) - control_mean)
            group = pd.DataFrame(rows)
            group["de_spearman_sig"] = native_es(group.de_nsig_counts_real, group.de_nsig_counts_pred)
            for metric, name in [("manhattan", "l1"), ("euclidean", "l2"), ("cosine", "cosine")]:
                group["discrimination_score_" + name] = _pds(
                    np.stack(rx), np.stack(px), genes, identities, metric
                )
            groups.append(group)
        units = pd.concat(groups).rename(columns=METRICS)
        out.mkdir(parents=True, exist_ok=False)
        units[["context", "identity", *METRICS.values()]].to_csv(out / "units.csv", index=False)
        aggregate(units, dataset).to_csv(out / "summary.csv", header=["value"])
    finally:
        pred.file.close()
        real.file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("cells")
    run.add_argument("dataset", choices=DATASETS)
    run.add_argument("prediction", type=Path)
    run.add_argument("truth", type=Path)
    run.add_argument("--control", required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument(
        "--native", action="store_true", help="Use original Cell-Eval ranking for validation selection"
    )
    args = parser.parse_args()
    evaluate(args.prediction, args.truth, args.dataset, args.control, args.out, args.native)
