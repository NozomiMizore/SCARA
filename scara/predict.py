"""Predict a finite target population from a prepared query and four fitted modules."""

from pathlib import Path
import numpy as np
import torch

from .adapters import adapter_from_state, reconstruct_genes
from .decisions import ActionScorer, Router, ControlStatistics, action_bank, features, route
from .marginals import Background, control_order, emit, feasible


class Model:
    """All expression inputs are log1p except descriptors, basals and means in z units."""

    def __init__(self, directory):
        base = Path(directory)
        self.background = Background(base / "controls.npz")
        self.bases = {}
        self.adapters = {}
        for role in ("mean", "shape"):
            basis = np.load(base / (role + "_basis.npy"), allow_pickle=False)
            self.bases[role] = torch.from_numpy(basis)
            state = torch.load(base / (role + ".pt"), weights_only=True, map_location="cpu")
            self.adapters[role] = adapter_from_state(state, basis.shape[1], "cpu")
        for role, cls in [("router", Router), ("scorer", ActionScorer)]:
            module = cls().eval()
            module.load_state_dict(
                torch.load(base / (role + ".pt"), weights_only=True, map_location="cpu")
            )
            setattr(self, role, module)
            with np.load(base / (role + "_normalizer.npz")) as z:
                setattr(self, role + "_norm", {k: z[k] for k in ("center", "scale")})

    @torch.inference_mode()
    def predict(self, query, anchors, controls, cached_roles=("mean", "shape")):
        """Controls may be a callable reading only the requested gene columns."""
        key, context = str(query["key"]), str(query["context"])
        source = np.asarray(query["source"], dtype=np.float32)
        genes = self.background.genes
        if source.shape != (7, len(genes)):
            raise ValueError("Source descriptors and model gene order must agree")
        basal = np.asarray(query["basal"], np.float64)
        source_mean = feasible(basal + source[0])
        covered = bool(query["covered"])
        adapted_mean = source_mean
        occurrence = np.zeros(len(genes), np.float32)
        quantiles = source[2:]
        corrected = np.zeros(len(genes), bool)
        anchor_mean = source_mean
        if covered:
            for role in ("mean", "shape"):
                gene = source[None].copy()
                if role == "shape":
                    gene[0, 1] = query["source_residual"]
                basis = self.bases[role]
                field = role + "_module"
                module = (
                    query[field]
                    if role in cached_roles and field in query
                    else (gene @ basis.numpy())[0]
                )
                module = torch.as_tensor(np.asarray(module, np.float32).reshape(1, 7, -1))
                adapter = self.adapters[role]
                pred = adapter(module, torch.tensor([adapter.basal_lookup[context]]))
                result = reconstruct_genes(pred, module, torch.from_numpy(gene), basis)[0]
                if role == "mean":
                    adapted_mean = feasible(basal + result[0].numpy())
                else:
                    occurrence = result[1].numpy()
                    quantiles = result[2:].clamp_min(0).cummax(dim=0).values.numpy()
            _, use_adapted, corrected = route(query["f27"], self.router_norm, self.router, "cpu")
            anchor_mean = np.where(use_adapted, adapted_mean, source_mean)
        orders = control_order(anchors, query["anchor_ids"], genes, key)
        bank = action_bank(
            self.background, context, anchor_mean, adapted_mean, corrected, occurrence, quantiles
        )
        choices = np.zeros(len(genes), np.int64)
        active = np.flatnonzero(anchor_mean != adapted_mean)
        for start in range(0, len(active), 256):
            ix = active[start : start + 256]
            cells = controls(ix) if callable(controls) else controls[:, ix]
            raw, _ = features(
                bank, ix, len(anchors), ControlStatistics(cells), source_mean[ix], adapted_mean[ix]
            )
            x = ((raw - self.scorer_norm["center"]) / self.scorer_norm["scale"]).astype(np.float32)
            choices[ix] = self.scorer(torch.from_numpy(x)).argmax(-1).numpy()
        ix = (choices, np.arange(len(genes)))
        return emit(bank["means"][ix], bank["probabilities"][ix], quantiles, orders)
