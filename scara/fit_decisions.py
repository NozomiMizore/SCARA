from .sampling import schedule_order
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from .decisions import ActionScorer, Router

DECISION_UPDATES = (400, 1000, 2000, 4000)


def direct_scales(cost: np.ndarray) -> np.ndarray:
    total = np.zeros(3, np.float64)
    count = 0
    for start in range(0, len(cost), 16):
        block = np.asarray(cost[start : start + 16, :, 0], np.float64)
        total += block.sum(axis=(0, 1, 2))
        count += int(np.prod(block.shape[:-1]))
    return np.maximum(total / count, 1e-8).astype(np.float32)


def schedule_for(dataset: str, identities: np.ndarray) -> np.ndarray:
    by: dict[str, list[int]] = defaultdict(list)
    for row, identity in enumerate(identities):
        by[str(identity)].append(row)
    if len(by) < 8:
        raise ValueError("fewer than eight source-covered fit identities")
    names, seed = schedule_order(dataset, by)
    rng = np.random.default_rng(seed)
    schedule = np.empty((4000, 8), np.int32)
    for update in range(4000):
        schedule[update] = [rng.choice(by[names[j]]) for j in rng.choice(len(names), 8, replace=False)]
    return schedule


def setup(device):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def cpu_snapshot(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_snapshot(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_snapshot(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_snapshot(v) for v in value)
    return value


def router_normalizer(features):
    """Original float32 median/MAD, one feature column at a time."""
    if features.ndim != 3 or features.shape[-1] != 27 or features.dtype != np.float32:
        raise ValueError("Expected a three-dimensional float32 array with 27 router features")
    center, scale = np.empty(27, np.float32), np.empty(27, np.float32)
    for column in range(27):
        values = np.asarray(features[:, :, column]).reshape(-1)
        c = np.median(values)
        s = np.maximum(np.median(np.abs(values - c)), 1e-4)
        center[column], scale[column] = c, s
    if not np.isfinite(center).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("finite positive original router normalizer required")
    return dict(center=center, scale=scale)


def trajectory(ds, features, cost, identities, center, scale, device, *, updates=4000):
    if updates not in DECISION_UPDATES:
        raise ValueError("Invalid router trajectory duration")
    count = 4
    ids = np.asarray(identities, str)
    assert features.dtype == np.float32 and features.ndim == 3 and features.shape[-1] == 27
    assert cost.dtype == np.float32 and cost.shape == (len(features), 2, 1 + count, features.shape[1], 3)
    center, scale = np.asarray(center, np.float32), np.asarray(scale, np.float32)
    assert center.shape == scale.shape == (27,) and (scale > 0).all()
    cost_scale = direct_scales(cost)
    schedule = schedule_for(ds, ids)
    setup(device)
    model = Router().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    checkpoints = []
    history = []
    for u, rows in enumerate(schedule[:updates], 1):
        x = (np.asarray(features[rows], np.float32) - center) / scale
        raw = np.asarray(cost[rows, :, 1:], np.float32).mean(axis=1)
        target = (raw / cost_scale).mean(axis=-1).transpose(0, 2, 1).copy()
        target -= target.min(axis=-1, keepdims=True)
        xx = torch.as_tensor(x.reshape(-1, 27), device=device)
        yy = torch.as_tensor(target.reshape(-1, count), device=device)
        loss = (torch.softmax(model(xx), -1) * yy).sum(-1).mean()
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if u == 1 or u % 200 == 0:
            history.append(dict(update=u, loss=float(loss.detach())))
            print(dict(dataset=ds, **history[-1]), flush=True)
        if u in DECISION_UPDATES:
            checkpoints.append(
                dict(
                    update=u,
                    model_state_dict=cpu_snapshot(model.state_dict()),
                    optimizer_state_dict=cpu_snapshot(optimizer.state_dict()),
                    torch_rng_state=torch.get_rng_state(),
                )
            )
    return dict(
        checkpoints=checkpoints,
        history=history,
        schedule=schedule,
        cost_scale=cost_scale,
        parameters=sum(p.numel() for p in model.parameters()),
    )


def weighted_quantiles(values, weights, quantiles):
    v, w = np.asarray(values, np.float64), np.asarray(weights, np.float64)
    if (
        v.ndim != 1
        or v.shape != w.shape
        or not len(v)
        or not np.isfinite(v).all()
        or not np.isfinite(w).all()
        or not (w > 0).all()
    ):
        raise ValueError("Finite positive design-weighted empirical population")
    order = np.argsort(v, kind="stable")
    v, w = v[order], w[order]
    # Fixed convention recorded before training: centered cumulative mass,
    # linear interpolation; all candidates, contexts and identities included.
    positions = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(quantiles, positions, v, left=v[0], right=v[-1])


def validate(records):
    actions, width = (9, 16)
    if len(records) < 8 or len({record["identity"] for record in records}) != len(records):
        raise ValueError("At least eight distinct complete identity units")
    for record in records:
        x = np.asarray(record["features"])
        if x.ndim != 4:
            raise ValueError("Context/gene/action/feature dimensions")
        contexts, genes, a, f = x.shape
        if (a, f) != (actions, width) or not 1 <= genes <= 256 or not np.isfinite(x).all():
            raise ValueError("Registered action/feature dimensions")
        mask = np.asarray(record["learnable_contexts"], bool)
        weights = np.asarray(record["gene_weights"])
        if mask.shape != (contexts,) or not mask.any() or weights.shape != (genes,):
            raise ValueError("Complete learnable contexts and gene design weights")
        if (
            not np.isfinite(weights).all()
            or not (weights > 0).all()
            or not np.isclose(weights.sum(), 1.0, rtol=0, atol=1e-12)
        ):
            raise ValueError("Positive design weights sum to one")
        risk = np.asarray(record["J_risks"])
        if (
            risk.shape != (contexts, genes, actions)
            or risk.dtype != np.float64
            or not np.isfinite(risk).all()
        ):
            raise ValueError("Complete Float64 identity risks required")


def fit_normalizer(records):
    """Exact original weighted quartiles, retaining one feature column at a time."""
    validate(records)
    actions, width = (9, 16)
    weights = []
    selections = []
    for record in records:
        selected = np.flatnonzero(record["learnable_contexts"])
        selections.append(selected)
        weights.append(
            np.tile(
                np.repeat(np.asarray(record["gene_weights"], np.float64) / actions, actions),
                len(selected),
            )
            / len(selected)
            / len(records)
        )
    weights = np.concatenate(weights)
    center, scale, constant = (
        np.zeros(width, np.float64),
        np.ones(width, np.float64),
        np.zeros(width, bool),
    )
    for column in range(width - 1):
        values = np.concatenate(
            [
                np.asarray(record["features"])[selected, :, :, column].reshape(-1)
                for record, selected in zip(records, selections)
            ]
        )
        q = weighted_quantiles(values, weights, [0.25, 0.5, 0.75])
        center[column] = q[1]
        scale[column] = max(q[2] - q[0], 1e-4)
        constant[column] = q[2] - q[0] < 1e-4
    return dict(center=center, scale=scale, constant=constant, action_standardized=False)


def validate_normalizer(normalizer):
    _, width = (9, 16)
    center, scale = np.asarray(normalizer["center"]), np.asarray(normalizer["scale"])
    if (
        center.shape != (width,)
        or scale.shape != (width,)
        or not np.isfinite(center).all()
        or not np.isfinite(scale).all()
        or not (scale >= 1e-4).all()
        or center[-1] != 0
        or scale[-1] != 1
        or normalizer["action_standardized"]
    ):
        raise ValueError("Registered normalizer with unstandardized action")


def j_scale(records):
    validate(records)
    span = sum(
        float(
            np.dot(
                (
                    np.asarray(r["J_risks"], np.float64).max(-1)
                    - np.asarray(r["J_risks"], np.float64).min(-1)
                ).mean(0),
                r["gene_weights"],
            )
        )
        for r in records
    ) / len(records)
    return dict(scale=max(span, 1e-8), all_risks_equal=span == 0.0)


def backward_unit(model, r, normalizer, device, chunk=8, j_risk_scale=1.0, batch_divisor=8):
    """Accumulate the expected replacement risk one context block at a time."""
    if chunk < 1 or j_risk_scale <= 0 or batch_divisor <= 0:
        raise ValueError("Registered bounded objective controls")
    features = np.asarray(r["features"])
    c = len(features)
    mask = torch.as_tensor(r["learnable_contexts"], dtype=torch.bool, device=device)
    genes = torch.as_tensor(r["gene_weights"], dtype=torch.float64, device=device)

    def probabilities(at, end):
        x = (
            r["normalized_features"][at:end]
            if "normalized_features" in r
            else ((features[at:end] - normalizer["center"]) / normalizer["scale"]).astype(np.float32)
        )
        p = torch.softmax(model(torch.as_tensor(x, device=device)).double(), -1)
        fixed = torch.zeros_like(p)
        fixed[..., 0] = 1
        return torch.where(mask[at:end, None, None], p, fixed)

    total = 0.0
    for at in range(0, c, chunk):
        end = min(at + chunk, c)
        p = probabilities(at, end)
        raw = np.asarray(r["J_risks"][at:end], np.float64)
        cost = torch.as_tensor(raw - raw[..., :1], dtype=torch.float64, device=device)
        loss = (((p * cost).sum(-1) * genes[None]).sum(-1)).sum() / c / j_risk_scale
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Finite native unit risk")
        (loss / batch_divisor).backward()
        total += float(loss.detach())
    return total


def fit(records, normalizer, *, device, save, context_chunk=8, updates=4000):
    validate(records)
    validate_normalizer(normalizer)
    if context_chunk < 1 or updates not in DECISION_UPDATES:
        raise ValueError("Registered scorer duration and positive context chunk required")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = ActionScorer().to(device)
    groups = [
        dict(
            params=[p for n, p in model.named_parameters() if not n.endswith("bias")], weight_decay=1e-4
        ),
        dict(params=[p for n, p in model.named_parameters() if n.endswith("bias")], weight_decay=0),
    ]
    optimizer = torch.optim.AdamW(groups, lr=0.001)
    rng = np.random.default_rng(42)
    ordered = [
        dict(
            r,
            normalized_features=(
                (np.asarray(r["features"], np.float64) - normalizer["center"]) / normalizer["scale"]
            ).astype(np.float32),
        )
        for r in sorted(records, key=lambda r: r["identity"])
    ]
    losses = []
    schedule = []
    scale = j_scale(records)["scale"]
    for update in range(1, updates + 1):
        chosen = rng.choice(len(ordered), size=8, replace=False)
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for index in chosen:
            value = backward_unit(
                model, ordered[int(index)], normalizer, device, context_chunk, scale, 8
            )
            total += value / 8
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if update == 1 or update % 200 == 0:
            losses.append(dict(update=update, loss=total))
            print(losses[-1], flush=True)
        if update <= 8:
            schedule.append([ordered[int(i)]["identity"] for i in chosen])
        if update in (400, 1000, 2000, 4000):
            save(
                update,
                model,
                optimizer,
                dict(
                    losses=losses,
                    schedule_prefix=schedule,
                    rng_state=rng.bit_generator.state,
                    context_chunk=context_chunk,
                ),
            )
    return model, dict(updates=updates, losses=losses, schedule_prefix=schedule, j_scale=scale)
