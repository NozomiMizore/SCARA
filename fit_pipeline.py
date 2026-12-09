"""Refit the paper's frozen configuration, including all five out-of-fold adapter pairs."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import json
import multiprocessing
import shutil
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import anndata as ad
import numpy as np
import torch
from scara import adapters, decisions, fit_adapters, fit_decisions
from scara.evaluate import DATASETS, ROOT
from scara.io import bounded_rows
from scara.labels import identity_training_record
from scara.marginals import Background, control_order, emit
from scara.prepare import prepare
from scara.router_targets import canonical_mu, cost_row, tier_records
from scara.sampling import population_seed
from train import arrays


def ragged(path):
    with np.load(path) as z:
        return np.split(z["indices"], z["offsets"][1:-1])


@torch.inference_mode()
def held_predictions(cache, state, role, device):
    basis = torch.as_tensor(cache["module_basis"], device=device)
    model = adapters.adapter_from_state(state, basis.shape[1], device)
    rows = np.flatnonzero(~cache["FIT_MASK"])
    outputs = []
    for at in range(0, len(rows), 64):
        batch = rows[at : at + 64]
        di = cache["train_descriptor_index"][batch]
        module = torch.as_tensor(cache["descriptor_module"][di], device=device)
        gene = torch.as_tensor(cache["descriptor_gene"][di], device=device)
        basal = torch.tensor(
            [model.basal_lookup[str(key)] for key in cache["train_basal_keys"][batch]], device=device
        )
        predicted = adapters.reconstruct_genes(model(module, basal), module, gene, basis)
        if role == "mean":
            outputs.append(predicted[:, 0].cpu().numpy())
        else:
            q = predicted[:, 2:].clamp_min(0).cummax(dim=1).values
            outputs.append(torch.cat((predicted[:, 1:2], q), dim=1).cpu().numpy())
    return rows, np.concatenate(outputs)


def fit_response_adapters(
    ds, inputs, out, device, count, bg, folds=(None, 0, 1, 2, 3, 4), *, allow_small_mean_basis=False
):
    raw, observations = arrays(inputs / "raw"), arrays(inputs / "responses")
    membership = json.loads((inputs / "groups.json").read_text())
    held = {}
    for fold in folds:
        if fold is not None and not any(adapters.fold_of(ds, str(p)) == fold for p in raw["train_perturbations"]):
            continue
        label = "full" if fold is None else f"fold {fold}"
        print(f"Preparing response bases for {label}", flush=True)
        caches = prepare(ds, raw, observations, membership, bg, fold, allow_small_mean_basis=allow_small_mean_basis)
        for role, cache in zip(("mean", "shape"), caches):
            print(f"Fitting {role} adapter for {label} ({count[role]} updates)", flush=True)
            selected = []

            def save(update, state):
                if update == count[role]:
                    selected.append(state)

            fit_adapters.fit(cache, role, device, count[role], save, bg)
            if fold is None:
                torch.save(selected[0], out / (role + ".pt"))
                np.save(out / (role + "_basis.npy"), cache["module_basis"])
            else:
                rows, pred = held_predictions(cache, selected[0], role, device)
                for row, value in zip(rows, pred):
                    held.setdefault(int(row), {})[role] = value
        del caches, cache
    return held


def read_evaluation_rows(matrix, rows, cols, ds):
    values = bounded_rows(matrix, rows, cols)
    return values if ds in ("pbmc", "nadig") else np.ascontiguousarray(values)


def strength_record(ds, h5ad, cols, genes, identity, contexts, units, scale):
    # Each process opens its own read-only HDF5 handle.
    matrix = ad.read_h5ad(h5ad, backed="r")
    try:
        evaluation = [
            dict(contexts=unit["contexts"], controls=read_evaluation_rows(matrix.X, rows, cols, ds))
            for unit, rows in units
        ]
        return identity_training_record(
            ds,
            adapters.fold_of(ds, identity),
            identity,
            genes,
            contexts,
            evaluation,
            scale,
            read_controls=lambda rows, selected: bounded_rows(matrix.X, rows, cols[selected]),
        )
    finally:
        matrix.file.close()


def ordered_strength_records(data, build, workers):
    if workers == 1:
        for args in data:
            yield build(*args)
        return

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        pending = deque()
        for args in data:
            pending.append(pool.submit(build, *args))
            if len(pending) == workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def fit_decision_modules(ds, inputs, h5ad, out, device, count, bg, held, workers, *, design=None):
    raw = arrays(inputs / "raw")
    if design is None:
        design = inputs / "design"
    d = arrays(design)
    target_rows = ragged(design / "TARGETS.npz")
    visible = ragged(design / "CONTEXT_VISIBLE_CONTROL_ROWS.npz")
    query_rows, cols = d["QUERY_ROWS"], d["GENE_COLUMNS"]
    groups = json.loads((design / "units.json").read_text())
    scales = json.loads((design / "scales.json").read_text())
    positions = {int(row): p for p, row in enumerate(d["ROWS"])}

    def fields(row):
        idx = query_rows[row]
        return (
            str(raw["train_keys"][row]),
            str(raw["train_basal_keys"][row]),
            raw["descriptor_gene"][raw["train_descriptor_index"][row]],
            target_rows[idx],
            visible[d["RESPONSE_CONTROL_CONTEXTS"][idx]],
        )

    matrix = ad.read_h5ad(h5ad, backed="r")
    try:
        genes = np.asarray(
            matrix.var.get("gene_name", matrix.var.get("gene_symbol", matrix.var.index))
        ).astype(str)[cols]
        np.testing.assert_array_equal(genes, d["GENES"])
        np.testing.assert_array_equal(genes, bg.genes)
        read = partial(read_evaluation_rows, matrix.X, cols=cols, ds=ds)

        import tempfile

        print("Building held-identity router costs", flush=True)
        with tempfile.TemporaryDirectory(dir=out) as scratch:
            costs = np.lib.format.open_memmap(
                Path(scratch) / "costs.npy",
                mode="w+",
                dtype=np.float32,
                shape=(len(positions), 2, 5, len(genes), 3),
            )
            for row, pos in positions.items():
                key, context, source, targets, controls = fields(row)
                _, tiers = tier_records(read, targets, controls, ds, key)
                costs[pos] = cost_row(
                    bg,
                    context,
                    source,
                    held[row]["mean"],
                    held[row]["shape"],
                    d["BASAL"][pos],
                    tiers,
                    direct_cost=d["DIRECT_COSTS"][pos] if "DIRECT_COSTS" in d else None,
                )
            print("Fitting the router", flush=True)
            norm = fit_decisions.router_normalizer(d["FEATURES"])
            fit = fit_decisions.trajectory(
                ds, d["FEATURES"], costs, d["IDENTITIES"], norm["center"], norm["scale"], device,
                updates=count["router"],
            )
            del costs
        state = next(x["model_state_dict"] for x in fit["checkpoints"] if x["update"] == count["router"])
        torch.save(state, out / "router.pt")
        np.savez(out / "router_normalizer.npz", **norm)
        head = decisions.Router().eval()
        head.load_state_dict(state)
        print("Building complete-identity strength labels", flush=True)
        def identity_inputs(fallback, pools):
            for group in groups:
                identity = group["identity"]
                contexts = []
                for row in group["rows"]:
                    key, context, source, targets, controls = fields(row)
                    covered = row in positions
                    rng = np.random.default_rng(
                        population_seed(ds, key, "anchor")
                    )
                    anchors = controls[rng.choice(len(controls), len(targets), replace=True)]
                    order_key = (
                        "|".join([key.split("|")[-1], *key.split("|")[:-1]])
                        if ds in ("pbmc", "nadig")
                        else key
                    )
                    orders = control_order(
                        bounded_rows(matrix.X, anchors, cols), anchors, genes, order_key
                    )
                    basal = d["BASAL"][positions[row]] if covered else fallback[context]
                    mu = canonical_mu(basal, source[0])
                    if covered:
                        _, adapted, corrected = decisions.route(
                            d["FEATURES"][positions[row]], norm, head, "cpu"
                        )
                        goal = canonical_mu(basal, held[row]["mean"])
                        anchor = np.where(adapted, goal, mu)
                        shape = held[row]["shape"]
                    else:
                        anchor = goal = mu
                        corrected = np.zeros(len(mu), bool)
                        shape = np.concatenate((np.zeros_like(source[:1]), source[2:]))
                    bank = decisions.action_bank(
                        bg, context, anchor, goal, corrected, shape[0], shape[1:]
                    )
                    cells = emit(anchor, bank["probabilities"][0], shape[1:], orders)
                    contexts.append(
                        dict(
                            anchor=cells,
                            truth=bounded_rows(matrix.X, targets, cols),
                            covered=covered,
                            feature_controls=controls,
                            source_mean=mu,
                            adapted_mean=goal,
                            bank=bank,
                            orders=orders,
                        )
                    )
                units = [(u, pools[u["name"]]) for u in group["units"]]
                yield identity, contexts, units, scales[adapters.fold_of(ds, identity)]

        with (
            np.load(design / "source_free_basals.npz") as fallback,
            np.load(design / "evaluation_controls.npz") as pools,
        ):
            build = partial(strength_record, ds, h5ad, cols, genes)
            records = []
            for record in ordered_strength_records(identity_inputs(fallback, pools), build, workers):
                records.append(record)
                if len(records) % 10 == 0 or len(records) == len(groups):
                    print(f"Built strength labels for {len(records)}/{len(groups)} identities", flush=True)
        norm = fit_decisions.fit_normalizer(records)

        def save_head(update, model, optimizer, details):
            if update == count["scorer"]:
                torch.save(model.state_dict(), out / "scorer.pt")

        print(f"Fitting the strength scorer on {len(records)} identities", flush=True)
        fit_decisions.fit(records, norm, device=device, save=save_head, updates=count["scorer"])
        np.savez(out / "scorer_normalizer.npz", **norm)
        (out / "dataset.json").write_text(json.dumps(dict(dataset=ds, seed=42)))
    finally:
        matrix.file.close()


def fit_pipeline(ds, inputs, h5ad, out, device, workers=1):
    if workers < 1:
        raise ValueError("Positive strength-label worker count required")
    config = json.loads((ROOT / "configs" / f"{ds}.json").read_text(encoding="utf-8"))
    count = config["updates"]
    out.mkdir(parents=True, exist_ok=False)
    bg = Background(inputs / "controls.npz")
    shutil.copyfile(inputs / "controls.npz", out / "controls.npz")
    held = fit_response_adapters(ds, inputs, out, device, count, bg)
    fit_decision_modules(ds, inputs, h5ad, out, device, count, bg, held, workers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=DATASETS)
    for arg in ("inputs", "h5ad", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--workers", type=int, default=1, help="Independent strength-label workers")
    args = p.parse_args()
    fit_pipeline(args.dataset, args.inputs, args.h5ad, args.out, args.device, args.workers)
