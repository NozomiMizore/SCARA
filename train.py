"""Fit SCARA's four trajectories on prepared training inputs or select on validation."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scara import fit_adapters, fit_decisions
from scara.selection import select
from scara.marginals import Background
from scara.evaluate import DATASETS


def arrays(folder):
    return {p.stem: np.load(p, mmap_mode="r", allow_pickle=False) for p in folder.glob("*.npy")}


def train(args):
    if args.role == "select":
        records = json.loads(args.inputs.read_text())
        metrics = {
            int(k): {n: np.nan if v is None else v for n, v in row.items()} for k, row in records.items()
        }
        print(select(args.dataset, args.stage, metrics))
        return
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    if args.role in ("mean", "shape"):
        cache = arrays(args.inputs)
        bg = Background(args.inputs / "controls.npz") if args.role == "shape" else None
        fit_adapters.fit(
            cache, args.role, args.device, args.updates, lambda u, s: torch.save(s, out / f"u{u}.pt"), bg
        )
        np.save(out / "basis.npy", cache["module_basis"], allow_pickle=False)
    elif args.role == "router":
        data = arrays(args.inputs)
        norm = fit_decisions.router_normalizer(data["FEATURES"])
        result = fit_decisions.trajectory(
            args.dataset,
            data["FEATURES"],
            data["COSTS"],
            data["IDENTITIES"],
            norm["center"],
            norm["scale"],
            args.device,
        )
        np.savez(out / "normalizer.npz", **norm)
        for state in result["checkpoints"]:
            torch.save(state["model_state_dict"], out / f"u{state['update']}.pt")
    else:
        records = []
        for directory in sorted(args.inputs.glob("unit_*")):
            metadata = json.loads((directory / "unit.json").read_text())
            records.append(dict(arrays(directory), **metadata))
        norm = fit_decisions.fit_normalizer(records)
        np.savez(out / "normalizer.npz", **norm)

        def save(update, model, optimizer, details):
            torch.save(model.state_dict(), out / f"u{update}.pt")

        fit_decisions.fit(records, norm, device=args.device, save=save)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=DATASETS)
    sub = p.add_subparsers(dest="role", required=True)
    for role in ("mean", "shape", "router", "scorer", "select"):
        s = sub.add_parser(role)
        s.add_argument("inputs", type=Path)
        if role == "select":
            s.add_argument("stage", choices=["mean", "shape", "router", "scorer"])
        else:
            s.add_argument("out", type=Path)
            s.add_argument("--device", default="cpu")
            if role in ("mean", "shape"):
                s.add_argument("--updates", type=int, choices=[2000, 4000, 6000, 8000], default=8000)
    train(p.parse_args())
