from __future__ import annotations
from dataclasses import dataclass
import math
from .sampling import fold_of
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.utils.extmath import randomized_svd

SCALE = 10.0


Z_MAX = 1.5


BOUND_EPS = 2e-6


QUANTILE_INDICES = (7, 15, 23, 28, 31)


FAMILY_INDEX = (0, 1, 2, 2, 2, 2, 2)


def huber_center(values: np.ndarray, delta: float = 1.5) -> np.ndarray:
    """One-step coordinatewise Huber center with finite zero-scale fallback."""
    values = np.asarray(values, np.float32)
    if len(values) == 0:
        raise ValueError("cannot center an empty array")
    if len(values) == 1:
        return values[0].copy()
    centre = np.median(values, axis=0)
    mad = np.median(np.abs(values - centre), axis=0)
    scale = 1.4826 * mad
    safe = np.where(scale > 0, scale, 1.0)
    robust = centre + np.clip((values - centre) / safe, -delta, delta).mean(0) * scale
    arithmetic = values.mean(0, dtype=np.float64)
    return np.where(scale > 0, robust, arithmetic).astype(np.float32)


def structural_rows(
    delta: np.ndarray, perturbed_mean: np.ndarray, zero: np.ndarray, quantiles: np.ndarray
) -> np.ndarray:
    """Return delta, positive-logit, and five positive-quantile channels."""
    positive = np.clip(1.0 - np.asarray(zero, np.float32), 0.0, 1.0)
    pi_floor = np.clip(np.asarray(perturbed_mean, np.float32) / SCALE / Z_MAX, 0.0, 1.0 - 1e-6)
    residual_probability = np.clip(
        (positive - pi_floor) / np.maximum(1.0 - pi_floor, 1e-6), 1e-4, 1 - 1e-4
    )
    logit = np.log(residual_probability) - np.log1p(-residual_probability)
    selected = np.asarray(quantiles, np.float32)[..., list(QUANTILE_INDICES), :] / SCALE
    return np.concatenate(
        (np.asarray(delta, np.float32)[..., None, :] / SCALE, logit[..., None, :], selected), axis=-2
    )


def family_median_mad(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Family-level scalar normalizers computed over identity rows and modules."""
    values = np.asarray(values, np.float32)
    locations, scales = [], []
    for family in range(3):
        channels = [i for i, owner in enumerate(FAMILY_INDEX) if owner == family]
        flat = values[:, channels].reshape(-1)
        location = float(np.median(flat))
        mad = float(1.4826 * np.median(np.abs(flat - location)))
        locations.append(location)
        scales.append(mad if np.isfinite(mad) and mad > 1e-8 else 1.0)
    return np.asarray(locations, np.float32), np.asarray(scales, np.float32)


class RecipientOperator(nn.Module):
    """One recipient-context operator with shared modes across all families."""

    def __init__(self, rank: int, module_dim: int = 128):
        super().__init__()
        self.rank = int(rank)
        self.left = nn.Parameter(torch.empty(module_dim, rank))
        self.right = nn.Parameter(torch.zeros(module_dim, rank))
        self.family_log_scale = nn.Parameter(torch.zeros(3))
        self.family_location = nn.Parameter(torch.zeros(3))
        nn.init.normal_(self.left, std=1.0 / math.sqrt(module_dim))

    def forward(self, centered: torch.Tensor) -> torch.Tensor:
        residual = (centered @ self.right) @ self.left.T
        owner = torch.as_tensor(FAMILY_INDEX, device=centered.device)
        scale = self.family_log_scale.exp()[owner][None, :, None]
        location = self.family_location[owner][None, :, None]
        return scale * (centered + residual) + location


class CoherentAligner(nn.Module):
    """Recipient-specific low-rank maps; no dataset or runtime fallback route."""

    def __init__(
        self,
        basal_keys: list[str],
        panel_counts: list[int],
        source_centers: np.ndarray,
        target_centers: np.ndarray,
        normalizer_location: np.ndarray,
        normalizer_scale: np.ndarray,
        module_dim: int = 128,
    ):
        super().__init__()
        if len(basal_keys) != len(panel_counts):
            raise ValueError("basal/count mismatch")
        self.basal_keys = list(basal_keys)
        self.basal_lookup = {key: i for i, key in enumerate(basal_keys)}
        self.operators = nn.ModuleList(
            [
                RecipientOperator(0 if int(n) < 3 else min(32, int(n) - 1, module_dim), module_dim)
                for n in panel_counts
            ]
        )
        self.register_buffer("source_centers", torch.as_tensor(source_centers))
        self.register_buffer("target_centers", torch.as_tensor(target_centers))
        self.register_buffer("normalizer_location", torch.as_tensor(normalizer_location))
        self.register_buffer("normalizer_scale", torch.as_tensor(normalizer_scale))

    def normalize(self, value: torch.Tensor) -> torch.Tensor:
        owner = torch.as_tensor(FAMILY_INDEX, device=value.device)
        loc = self.normalizer_location[owner][None, :, None]
        scale = self.normalizer_scale[owner][None, :, None]
        return (value - loc) / scale

    def denormalize(self, value: torch.Tensor) -> torch.Tensor:
        owner = torch.as_tensor(FAMILY_INDEX, device=value.device)
        loc = self.normalizer_location[owner][None, :, None]
        scale = self.normalizer_scale[owner][None, :, None]
        return value * scale + loc

    def forward(self, source: torch.Tensor, basal_index: torch.Tensor) -> torch.Tensor:
        source_n = self.normalize(source)
        out = torch.empty_like(source_n)
        for index, operator in enumerate(self.operators):
            rows = basal_index == index
            if not bool(rows.any()):
                continue
            if operator.rank == 0:
                out[rows] = source_n[rows]
            else:
                centered = source_n[rows] - self.source_centers[index]
                out[rows] = self.target_centers[index] + operator(centered)
        return self.denormalize(out)


def reconstruct_genes(
    predicted_module: torch.Tensor,
    source_module: torch.Tensor,
    source_gene: torch.Tensor,
    basis: torch.Tensor,
) -> torch.Tensor:
    return source_gene + torch.einsum("bcm,gm->bcg", predicted_module - source_module, basis)


def monotone_quantiles(value: torch.Tensor) -> torch.Tensor:
    """Project five positive quantile knots to nonnegative monotone values."""
    return torch.cummax(value.clamp_min(0.0), dim=1).values


def pinball(prediction: torch.Tensor, target: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    error = target - prediction
    tau = levels[None, :, None]
    return torch.maximum(tau * error, (tau - 1.0) * error).mean()


@dataclass
class LossTerms:
    total: torch.Tensor
    mean: torch.Tensor
    positive: torch.Tensor
    quantile: torch.Tensor
    geometry: torch.Tensor


def coherent_loss(
    predicted_gene: torch.Tensor,
    target_gene: torch.Tensor,
    null_loss: torch.Tensor,
    control_mean: torch.Tensor | None = None,
) -> LossTerms:
    delta_pred, delta_target = predicted_gene[:, 0], target_gene[:, 0]
    smooth = F.smooth_l1_loss(delta_pred, delta_target)
    cosine = (1.0 - F.cosine_similarity(delta_pred, delta_target, dim=-1)).mean()
    mean_loss = 0.5 * (smooth + cosine)
    if control_mean is None:
        control_mean = torch.zeros_like(delta_pred)
    pred_mu = (control_mean + delta_pred).clamp(0.0, Z_MAX * (1 - BOUND_EPS))
    target_mu = (control_mean + delta_target).clamp(0.0, Z_MAX * (1 - BOUND_EPS))
    pred_floor, target_floor = pred_mu / Z_MAX, target_mu / Z_MAX
    pred_positive = pred_floor + (1 - pred_floor) * torch.sigmoid(predicted_gene[:, 1])
    target_positive = target_floor + (1 - target_floor) * torch.sigmoid(target_gene[:, 1])
    positive_loss = F.binary_cross_entropy(pred_positive.clamp(1e-5, 1 - 1e-5), target_positive)
    q_pred = monotone_quantiles(predicted_gene[:, 2:])
    levels = torch.as_tensor(
        [(index + 0.5) / 32 for index in QUANTILE_INDICES],
        dtype=predicted_gene.dtype,
        device=predicted_gene.device,
    )
    quantile_loss = pinball(q_pred, target_gene[:, 2:], levels)
    normalized = torch.stack((mean_loss, positive_loss, quantile_loss)) / null_loss.clamp_min(1e-8)
    geometry = predicted_gene.new_zeros(())
    total = normalized.mean()
    return LossTerms(total, mean_loss, positive_loss, quantile_loss, geometry)


def interpolate_knots(knots: np.ndarray, n_positive: int) -> np.ndarray:
    if n_positive <= 0:
        return np.empty(0, np.float64)
    levels = (np.asarray(QUANTILE_INDICES, np.float64) + 0.5) / 32.0
    ranks = (np.arange(n_positive, dtype=np.float64) + 0.5) / n_positive
    return np.interp(ranks, levels, np.maximum.accumulate(np.maximum(knots, 0.0))).astype(np.float64)


RANK, SVD_SEED, N_ITER = 128, 42, 5


def torch_setup(seed: int = 42) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def build_bases(
    response: dict, fit_rows: np.ndarray, *, allow_small_mean_basis: bool = False
) -> tuple[np.ndarray, np.ndarray, dict]:
    delta = np.asarray(response["delta"][fit_rows], np.float32)
    raw_centered = delta - delta.mean(0, keepdims=True)
    mean_rank = min(RANK, len(delta) - 1) if allow_small_mean_basis else RANK
    if mean_rank < 1:
        raise ValueError("At least two admitted responses are required to fit a centered mean basis")
    _, _, vt_g = randomized_svd(raw_centered, n_components=mean_rank, n_iter=N_ITER, random_state=SVD_SEED)
    b_g = vt_g.T.astype(np.float32)
    d = delta / SCALE
    dc = d.mean(0, dtype=np.float64).astype(np.float32)
    d = d - dc
    ds = max(float(np.sqrt(np.mean(d.astype(np.float64) ** 2))), 1e-8)
    pert = np.asarray(response["pert_mean"][fit_rows], np.float32)
    zero = np.asarray(response["zero"][fit_rows], np.float32)
    positive = np.clip(1.0 - zero, 0.0, 1.0)
    floor = np.clip(pert / SCALE / Z_MAX, 0.0, 1.0 - 1e-6)
    rp = np.clip((positive - floor) / np.maximum(1.0 - floor, 1e-6), 1e-4, 1.0 - 1e-4)
    ell = (np.log(rp) - np.log1p(-rp)).astype(np.float32)
    ec = ell.mean(0, dtype=np.float64).astype(np.float32)
    ell = ell - ec
    es = max(float(np.sqrt(np.mean(ell.astype(np.float64) ** 2))), 1e-8)
    k = len(QUANTILE_INDICES)
    qs = np.asarray(response["quantiles"][fit_rows], np.float32)[:, list(QUANTILE_INDICES)] / SCALE
    qc = qs.mean(0, dtype=np.float64).astype(np.float32)
    qs = qs - qc
    qscale = max(float(np.sqrt(np.mean(qs.astype(np.float64) ** 2))), 1e-8)
    n = len(delta)
    genes = delta.shape[1]
    mat = np.empty((n * (2 + k), genes), np.float32)
    mat[:n] = d / ds
    mat[n : 2 * n] = ell / es
    for i in range(k):
        mat[(2 + i) * n : (3 + i) * n] = qs[:, i] / (np.sqrt(k) * qscale)
    _, _, vt_s = randomized_svd(mat, n_components=RANK, n_iter=N_ITER, random_state=SVD_SEED)
    b_s = vt_s.T.astype(np.float32)
    for name, b, rank in (("B_G", b_g, mean_rank), ("B_S", b_s, RANK)):
        if b.shape[1] != rank or np.abs(b.T.astype(np.float64) @ b.astype(np.float64) - np.eye(rank)).max() > 5e-4:
            raise ValueError(f"{name} orthogonality")
    details = {
        "fit_rows": int(n),
        "mean_rank": mean_rank,
        "shape_rank": RANK,
        "delta_scale": ds,
        "occurrence_logit_scale": es,
        "quantile_scale": qscale,
        "quantile_indices": list(map(int, QUANTILE_INDICES)),
    }
    return b_g, b_s, details


def fold_cache_arrays(cache: dict, basis: np.ndarray, fit_row_mask: np.ndarray, tag: str) -> dict:
    out = dict(cache)
    out["module_basis"] = basis
    desc_gene = cache["descriptor_gene"].astype(np.float32)
    target_gene = cache["target_gene"].astype(np.float32)
    out["descriptor_module"] = np.einsum("icg,gm->icm", desc_gene, basis, optimize=True).astype(
        np.float32
    )
    out["target_module"] = np.einsum("icg,gm->icm", target_gene, basis, optimize=True).astype(np.float32)
    rows = cache["train_descriptor_index"].astype(np.int64)
    loc, scale = family_median_mad(
        np.concatenate(
            (out["descriptor_module"][rows[fit_row_mask]], out["target_module"][fit_row_mask]), axis=0
        )
    )
    out["normalizer_location"] = loc
    out["normalizer_scale"] = scale
    out["fold_tag"] = np.asarray([tag])
    return out


def adapter_from_state(state: dict, basis_dim: int, device) -> CoherentAligner:
    counts = list(map(int, state["panel_counts"]))
    zeros = np.zeros((len(counts), 7, basis_dim), np.float32)
    model = (
        CoherentAligner(
            list(state["basal_keys"]),
            counts,
            zeros,
            zeros.copy(),
            np.zeros(3, np.float32),
            np.ones(3, np.float32),
            basis_dim,
        )
        .to(device)
        .eval()
    )
    model.load_state_dict(state["model_state_dict"])
    return model


def centers(
    source: np.ndarray, target: np.ndarray, basals: np.ndarray, identities: np.ndarray, keep: np.ndarray,
    *, family_normalizer=None,
) -> tuple[list[str], list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Normalization uses one aggregate per outer perturbation identity. PBMC
    # donor/cell-type rows therefore cannot silently become replicates.
    if family_normalizer is None:
        identity_source, identity_target = [], []
        for identity in sorted(set(identities[keep].tolist())):
            rows = keep & (identities == identity)
            identity_source.append(source[rows].mean(0))
            identity_target.append(target[rows].mean(0))
        location, scale = family_median_mad(
            np.concatenate((np.asarray(identity_source), np.asarray(identity_target)))
        )
    else:
        location, scale = family_normalizer
    owner = np.asarray(FAMILY_INDEX)
    source_n = (source - location[owner][None, :, None]) / scale[owner][None, :, None]
    target_n = (target - location[owner][None, :, None]) / scale[owner][None, :, None]
    basal_keys = sorted(set(basals.tolist()))
    counts, source_centers, target_centers = [], [], []
    for basal in basal_keys:
        rows = keep & (basals == basal)
        counts.append(int(rows.sum()))
        if rows.any():
            source_centers.append(source_n[rows].mean(0))
            target_centers.append(target_n[rows].mean(0))
        else:
            source_centers.append(np.zeros(source.shape[1:], np.float32))
            target_centers.append(np.zeros(target.shape[1:], np.float32))
    return (
        basal_keys,
        counts,
        np.asarray(source_centers, np.float32),
        np.asarray(target_centers, np.float32),
        location,
        scale,
    )


def null_losses(
    source_gene: torch.Tensor, target_gene: torch.Tensor, control_mean: torch.Tensor
) -> torch.Tensor:
    delta_pred, delta_target = source_gene[:, 0], target_gene[:, 0]
    mean = 0.5 * (
        torch.nn.functional.smooth_l1_loss(delta_pred, delta_target)
        + (1 - torch.nn.functional.cosine_similarity(delta_pred, delta_target, dim=-1)).mean()
    )
    pred_mu = (control_mean + delta_pred).clamp(0.0, 1.5 * (1 - 2e-6))
    target_mu = (control_mean + delta_target).clamp(0.0, 1.5 * (1 - 2e-6))
    pred_positive = pred_mu / 1.5 + (1 - pred_mu / 1.5) * torch.sigmoid(source_gene[:, 1])
    target_positive = target_mu / 1.5 + (1 - target_mu / 1.5) * torch.sigmoid(target_gene[:, 1])
    positive = torch.nn.functional.binary_cross_entropy(
        pred_positive.clamp(1e-5, 1 - 1e-5), target_positive
    )
    levels = torch.as_tensor(
        [(i + 0.5) / 32 for i in (7, 15, 23, 28, 31)], dtype=source_gene.dtype, device=source_gene.device
    )
    error = target_gene[:, 2:] - monotone_quantiles(source_gene[:, 2:])
    tau = levels[None, :, None]
    quantile = torch.maximum(tau * error, (tau - 1) * error).mean()
    return torch.stack((mean, positive, quantile)).detach().clamp_min(1e-8)


def update_ema(ema: dict[str, torch.Tensor], model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for name, value in model.state_dict().items():
            current = value.detach()
            if name not in ema or not torch.is_floating_point(current):
                ema[name] = current.clone()
            else:
                ema[name].mul_(decay).add_(current, alpha=1.0 - decay)


def forward_single_basal(model, source, basal: int):
    """Exact CoherentAligner forward specialization for a one-basal batch."""
    source_n = model.normalize(source)
    operator = model.operators[basal]
    if operator.rank == 0:
        out = source_n
    else:
        out = model.target_centers[basal] + operator(source_n - model.source_centers[basal])
    return model.denormalize(out)


def coherent_setup(c, keep, shape, device, *, family_normalizer=None):
    dm = np.asarray(c["descriptor_module"], np.float32)
    tm = np.asarray(c["target_module"], np.float32)
    di = np.asarray(c["train_descriptor_index"], np.int64)
    basals = c["train_basal_keys"].astype(str)
    ids = c["train_perturbations"].astype(str)
    if not shape:
        keys, counts, sc, tc, loc, scale = centers(
            dm[di], tm, basals, ids, keep, family_normalizer=family_normalizer
        )
    else:
        src = dm[di]
        if family_normalizer is None:
            a = []
            b = []
            for identity in sorted(set(ids[keep])):
                ix = keep & (ids == identity)
                a.append(src[ix].mean(0))
                b.append(tm[ix].mean(0))
            loc, scale = family_median_mad(np.concatenate((a, b)))
        else:
            loc, scale = family_normalizer
        owner = np.asarray(FAMILY_INDEX)
        sn = (src - loc[owner][None, :, None]) / scale[owner][None, :, None]
        tn = (tm - loc[owner][None, :, None]) / scale[owner][None, :, None]
        keys = sorted(set(basals))
        counts = []
        sc = []
        tc = []
        for key in keys:
            ix = keep & (basals == key)
            counts.append(int(ix.sum()))
            sc.append(sn[ix].mean(0) if ix.any() else np.zeros_like(src[0]))
            tc.append(tn[ix].mean(0) if ix.any() else np.zeros_like(tm[0]))
    lookup = {k: i for i, k in enumerate(keys)}
    bi = np.array([lookup[k] for k in basals])
    rows_by_basal = [np.flatnonzero(keep & (bi == i)) for i in range(len(keys))]
    active = [i for i, v in enumerate(rows_by_basal) if len(v)]
    pools = [rows_by_basal[i] for i in active]
    model = CoherentAligner(
        keys, counts, np.asarray(sc, np.float32), np.asarray(tc, np.float32), loc, scale, dm.shape[-1]
    ).to(device)
    t = {
        k: torch.from_numpy(np.asarray(c[name], np.float32)).to(device)
        for k, name in [
            ("dm", "descriptor_module"),
            ("dg", "descriptor_gene"),
            ("tg", "target_gene"),
            ("basis", "module_basis"),
            ("cm", "train_control_mean"),
        ]
    }
    null = None
    if not shape:
        with torch.no_grad():
            rows = np.flatnonzero(keep)
            null = null_losses(
                t["dg"][torch.as_tensor(di[rows], device=device)],
                t["tg"][torch.as_tensor(rows, device=device)],
                t["cm"][torch.as_tensor(rows, device=device)],
            )
    return model, dict(
        keys=keys,
        counts=counts,
        loc=loc,
        scale=scale,
        bi=bi,
        pools=pools,
        rows_by_basal=rows_by_basal,
        active=active,
        di=di,
        null=null,
        **t,
    )
