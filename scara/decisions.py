import hashlib
import numpy as np
import torch
from torch import nn
from .marginals import feasible, probability, positive_values, implicit_midrank

ACTIONS = np.asarray([0.0, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 3 / 4, 1.0], np.float64)


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(27, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 4)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias[0] = 0.1
        assert sum(p.numel() for p in self.parameters()) == 6212

    def forward(self, x):
        return self.net(x)


def route(raw, normalizer, router, device):
    values = ((np.asarray(raw, np.float32) - normalizer["center"]) / normalizer["scale"]).astype(
        np.float32
    )
    with torch.inference_mode():
        logits = router(torch.as_tensor(values, device=device)).cpu().numpy()
    assert logits.shape == (len(values), 4) and np.isfinite(logits).all()
    selected = logits.argmax(-1)
    return selected, selected >= 2, selected % 2 == 1


FEATURE_NAMES = (
    "candidate_requested_mean_log1p",
    "candidate_actual_occurrence",
    "candidate_population_variance_log1p",
    "candidate_positive_mean_log1p",
    "candidate_positive_population_variance_log1p",
    "candidate_control_midrank_effect",
    "control_mean_log1p",
    "control_occurrence",
    "control_population_variance_log1p",
    "source_endpoint_mean_log1p",
    "adapted_endpoint_mean_log1p",
    "candidate_actual_mean_minus_control_log1p",
    "candidate_occurrence_minus_control",
    "log1p_generated_cells",
    "log1p_control_cells",
    "action",
)


class ActionScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        return self.net(features).squeeze(-1)


class ControlStatistics:
    def __init__(self, controls):
        controls = np.asarray(controls)
        assert controls.ndim == 2 and controls.shape[0] > 0 and controls.shape[1] > 0
        assert np.isfinite(controls).all() and (controls >= 0).all()
        self.cells, self.genes = controls.shape
        self.mean = controls.mean(0, dtype=np.float64)
        self.occurrence = (controls > 0).mean(0)
        self.variance = controls.var(0, dtype=np.float64, ddof=0)
        self.sorted = [np.sort(np.asarray(controls[:, gene], np.float64)) for gene in range(self.genes)]


def features(bank, genes, cells, control, source_mean, adapted_mean):
    """Endpoints use model z units; all feature expression values use log1p."""
    genes = np.asarray(genes, np.int64)
    source_mean, adapted_mean = np.asarray(source_mean), np.asarray(adapted_mean)
    assert cells > 0 and genes.shape == (control.genes,)
    assert source_mean.shape == adapted_mean.shape == (len(genes),)
    assert bank["means"].shape[0] == bank["probabilities"].shape[0] == len(ACTIONS)
    result = np.empty((len(genes), len(ACTIONS), 16), np.float64)
    nonzero = np.empty((len(genes), len(ACTIONS)), bool)
    for local, gene in enumerate(genes):
        for action, alpha in enumerate(ACTIONS):
            positive = positive_values(
                bank["means"][action, gene],
                bank["probabilities"][action, gene],
                bank["quantiles"][:, gene],
                cells,
            )
            actual_positive = positive[positive > 0]
            count = len(actual_positive)
            total = positive.sum(dtype=np.float64)
            mean = total / cells
            variance = (
                np.square(positive - mean).sum(dtype=np.float64) + (cells - len(positive)) * mean * mean
            ) / cells
            result[local, action] = (
                bank["means"][action, gene] * 10.0,
                count / cells,
                variance,
                total / count if count else 0.0,
                actual_positive.var(dtype=np.float64, ddof=0) if count else 0.0,
                implicit_midrank(positive, cells, control.sorted[local]),
                control.mean[local],
                control.occurrence[local],
                control.variance[local],
                source_mean[local] * 10.0,
                adapted_mean[local] * 10.0,
                mean - control.mean[local],
                count / cells - control.occurrence[local],
                np.log1p(cells),
                np.log1p(control.cells),
                alpha,
            )
            nonzero[local, action] = count > 0
    assert np.isfinite(result).all()
    return result, nonzero


def action_bank(background, context, mu_c, mu_g, corrected, occurrence, quantiles):
    mc = np.asarray(mu_c, np.float64)
    mg = np.asarray(mu_g, np.float64)
    corrected = np.asarray(corrected, bool)
    occurrence = np.asarray(occurrence, np.float64)
    quantiles = np.asarray(quantiles, np.float32)
    assert mc.ndim == 1 and mg.shape == corrected.shape == occurrence.shape == mc.shape
    assert quantiles.shape == (5, len(mc))
    means = np.stack([feasible(mc + float(action) * (mg - mc)) for action in ACTIONS])
    probabilities = np.stack(
        [probability(background, context, mean, corrected, occurrence) for mean in means]
    )
    assert np.isfinite(means).all() and np.isfinite(probabilities).all()
    assert (probabilities >= 0).all() and (probabilities <= 1).all()
    return dict(means=means, probabilities=probabilities, quantiles=quantiles)


def basal_stats(cells_log1p):
    values = np.asarray(cells_log1p, np.float32) / 10.0
    positive = values > 0
    count = positive.sum(0)
    pos_mean = values.sum(0, dtype=np.float64) / np.maximum(count, 1)
    pos_std = np.sqrt(
        np.maximum(0.0, ((values - pos_mean) ** 2 * positive).sum(0) / np.maximum(count, 1))
    )
    return np.column_stack((values.mean(0, dtype=np.float64), positive.mean(0), pos_std)).astype(
        np.float32
    )


def router_features(source, target, source_stats, mad, source_count, source_cells, target_cells):
    genes = source.shape[1]
    counts = np.broadcast_to(np.log1p([source_count, source_cells, target_cells]), (genes, 3))
    return np.concatenate(
        (source.T, target, source_stats, target - source_stats, mad.T, counts, np.ones((genes, 1))),
        axis=1,
    ).astype(np.float32)


def sample_genes(zero_birth, *, dataset, fold, identity, context):
    """Two strata, <=256 genes; design weights sum to one (not 50:50)."""
    mask = np.asarray(zero_birth, bool)
    if mask.ndim != 1 or not len(mask):
        raise ValueError("Full gene-axis strata")
    encoded = repr((42, dataset, int(fold), str(identity), str(context))).encode()
    seed = int.from_bytes(hashlib.sha256(encoded).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(mask), np.flatnonzero(~mask)]
    counts = [min(128, len(s)) for s in strata]
    remaining = min(256, len(mask)) - sum(counts)
    for h in range(2):
        extra = min(remaining, len(strata[h]) - counts[h])
        counts[h] += extra
        remaining -= extra
    selected, weights, probabilities = [], [], []
    for s, n in zip(strata, counts):
        if not n:
            continue
        chosen = np.sort(rng.choice(s, n, replace=False))
        selected.extend(chosen)
        weights.extend([len(s) / len(mask) / n] * n)
        probabilities.extend([n / len(s)] * n)
    order = np.argsort(selected, kind="stable")
    return dict(
        genes=np.asarray(selected, np.int64)[order],
        weights=np.asarray(weights, np.float64)[order],
        inclusion_probability=np.asarray(probabilities, np.float64)[order],
        stratum_totals=[len(s) for s in strata],
        stratum_samples=counts,
        seed=seed,
    )
