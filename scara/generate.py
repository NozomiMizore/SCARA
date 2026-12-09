"""Stream the paired benchmark populations using a portable input bundle."""

import argparse
import hashlib
import json
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from .adapters import torch_setup
from .io import bounded_rows, write_streaming_pair_h5ad
from .predict import Model


def generate(model_dir, bundle, h5ad, destination):
    torch_setup(42)
    model = Model(model_dir)
    roster = json.loads((bundle / "roster.json").read_text())
    if json.loads((model_dir / "dataset.json").read_text()) != dict(dataset=roster["dataset"], seed=42):
        raise ValueError("Model and query dataset must match")
    # Cached coordinates are specific to the fitted basis. A fresh refit can
    # always project the retained gene-space descriptors into its own bases.
    cached_roles = [
        role
        for role, basis in model.bases.items()
        if hashlib.sha256(basis.numpy().tobytes()).hexdigest() == roster.get("bases", {}).get(role)
    ]
    raw = ad.read_h5ad(h5ad, backed="r")
    try:
        with np.load(bundle / "axis.npz") as axis:
            cols, genes, control_ids = axis["columns"], axis["genes"], axis["controls"]
            donors, cell_types = axis["donors"], axis["cell_types"]
        var = raw.var.iloc[cols].copy()
        observed = var.get("gene_name", var.get("gene_symbol", var.index)).astype(str)
        np.testing.assert_array_equal(genes, np.asarray(observed))
        np.testing.assert_array_equal(genes, model.background.genes)
        var["gene_name"] = genes

        def populations():
            for row in roster["queries"]:
                with np.load(bundle / row["file"], allow_pickle=False) as q:
                    ix = q["targets"]
                    anchors = bounded_rows(raw.X, q["anchor_ids"], cols)

                    def features(g):
                        x = bounded_rows(raw.X, q["feature_controls"], cols[g])
                        return x if roster["dataset"] in ("pbmc", "nadig") else np.ascontiguousarray(x)

                    values = model.predict(q, anchors, features, cached_roles)
                    truth = bounded_rows(raw.X, ix, cols)
                    identity = str(q["identity"])
                    types = (
                        raw.obs.iloc[ix]["cell_type"].astype(str).tolist()
                        if "cell_type" in raw.obs
                        else [""] * len(ix)
                    )
                    yield (
                        values,
                        truth,
                        [identity] * len(ix),
                        [str(q["output_context"])] * len(ix),
                        types,
                        [identity] * len(ix),
                    )

        labels = np.full(len(control_ids), roster["control"])
        obs = pd.DataFrame(dict(condition=labels, donor=donors, cell_type=cell_types, cytokine=labels))
        destination.mkdir(parents=True, exist_ok=False)
        write_streaming_pair_h5ad(
            str(destination / "pred_adata.h5ad"),
            str(destination / "real_adata.h5ad"),
            var,
            populations(),
            bounded_rows(raw.X, control_ids, cols),
            obs,
            sum(q["cells"] for q in roster["queries"]),
            len(cols),
        )
    finally:
        raw.file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "queries", "h5ad", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    generate(args.model, args.queries, args.h5ad, args.out)
