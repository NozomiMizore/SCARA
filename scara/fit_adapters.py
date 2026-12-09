import numpy as np
import torch
from .marginals import UPPER, ETA, RHO_EPS, DIV_EPS
from .adapters import (
    Z_MAX,
    coherent_setup,
    coherent_loss,
    torch_setup,
    reconstruct_genes,
    monotone_quantiles,
    forward_single_basal,
    update_ema,
)


class Curves:
    def __init__(self, background, keys, device):
        self.background = background
        self.knots = []
        for key in keys:
            x, y = self.background.curves[str(key)]
            self.knots.append(
                (
                    torch.as_tensor(x, dtype=torch.float32, device=device),
                    torch.as_tensor(y, dtype=torch.float32, device=device),
                )
            )

    def curve(self, basal, mu):
        x, y = self.knots[int(basal)]
        v = torch.log1p(mu)
        if len(x) == 1:
            return y[0].expand_as(v)
        ix = torch.searchsorted(x, v.contiguous(), right=True).clamp(1, len(x) - 1)
        return torch.where(
            v <= x[0],
            y[0],
            torch.where(
                v >= x[-1],
                y[-1],
                y[ix - 1] + (v - x[ix - 1]) * (y[ix] - y[ix - 1]) / (x[ix] - x[ix - 1]),
            ),
        )

    def restore(self, basal, mu, r):
        mu = mu.clamp(0.0, UPPER)
        floor = (mu / Z_MAX).clamp(0.0, 1 - RHO_EPS)
        probability = ((self.curve(basal, mu) - floor) / (1 - floor).clamp_min(DIV_EPS)).clamp(
            ETA, 1 - ETA
        )
        b = torch.log(probability) - torch.log1p(-probability)
        return floor + (1 - floor) * torch.sigmoid((b + r).clamp(-30.0, 30.0))


def terms(predicted, target, control, target_pi, curves, basal):
    delta = predicted[:, 0]
    truth = target[:, 0]
    mean = 0.5 * (
        torch.nn.functional.smooth_l1_loss(delta, truth)
        + (1 - torch.nn.functional.cosine_similarity(delta, truth, dim=-1)).mean()
    )
    pi = curves.restore(basal, control + delta, predicted[:, 1])
    occurrence = torch.nn.functional.binary_cross_entropy(pi.clamp(1e-5, 1 - 1e-5), target_pi)
    q = monotone_quantiles(predicted[:, 2:])
    error = target[:, 2:] - q
    tau = predicted.new_tensor([(i + 0.5) / 32 for i in (7, 15, 23, 28, 31)])[None, :, None]
    quantile = torch.maximum(tau * error, (tau - 1) * error).mean()
    return torch.stack((mean, occurrence, quantile))


def step(model, t, rng, device):
    pool = t["pools"][int(rng.integers(len(t["pools"])))]
    take = rng.choice(pool, size=min(64, len(pool)), replace=False)
    ix = torch.as_tensor(take, device=device)
    di = torch.as_tensor(t["di"][take], device=device)
    sm = t["dm"][di]
    sg = t["dg"][di]
    basal = int(t["bi"][take[0]])
    pm = forward_single_basal(model, sm, basal)
    pg = reconstruct_genes(pm, sm, sg, t["basis"])
    value = terms(pg, t["tg"][ix], t["cm"][ix], t["pi"][ix], t["curves"], basal)
    return (value / t["reference"]).mean(), value, take


def fit(cache, role, device, updates, save, background=None, *, family_normalizer=None):
    if role not in ("mean", "shape") or updates not in (2000, 4000, 6000, 8000):
        raise ValueError("Invalid adapter role or trajectory duration")
    torch_setup(42)
    device = torch.device(device)
    keep = np.asarray(cache["FIT_MASK"], bool)
    model, t = coherent_setup(cache, keep, role == "shape", device, family_normalizer=family_normalizer)
    if role == "shape":
        t["pi"] = torch.as_tensor(np.asarray(cache["TARGET_PI"], np.float32).copy(), device=device)
        t["curves"] = Curves(background, t["keys"], device)
        with torch.no_grad():
            reference = torch.zeros(3, device=device)
            for basal, pool in enumerate(t["rows_by_basal"]):
                for start in range(0, len(pool), 64):
                    take = pool[start : start + 64]
                    ix = torch.as_tensor(take, device=device)
                    di = torch.as_tensor(t["di"][take], device=device)
                    value = terms(t["dg"][di], t["tg"][ix], t["cm"][ix], t["pi"][ix], t["curves"], basal)
                    reference += value * (len(take) / int(keep.sum()))
            t["reference"] = reference.clamp_min(1e-8).detach()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(42)
    for update in range(1, updates + 1):
        if role == "shape":
            loss = step(model, t, rng, device)[0]
        else:
            basal = int(rng.choice(t["active"]))
            pool = t["rows_by_basal"][basal]
            take = rng.choice(pool, size=min(64, len(pool)), replace=False)
            ix = torch.as_tensor(take, device=device)
            di = torch.as_tensor(t["di"][take], device=device)
            module = t["dm"][di]
            mapped = model(module, torch.full((len(take),), basal, dtype=torch.long, device=device))
            gene = reconstruct_genes(mapped, module, t["dg"][di], t["basis"])
            loss = coherent_loss(gene, t["tg"][ix], t["null"], t["cm"][ix]).total
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=(role == "shape"))
        optimizer.step()
        update_ema(ema, model, 0.995)
        if update % 2000 == 0:
            save(
                update,
                dict(
                    basal_keys=list(map(str, t["keys"])),
                    panel_counts=list(map(int, t["counts"])),
                    model_state_dict={k: v.detach().cpu().clone() for k, v in ema.items()},
                ),
            )
