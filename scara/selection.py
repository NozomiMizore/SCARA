import numpy as np
from scipy.stats import rankdata

FAMILIES = {
    "numeric": (("PDCorr", 1), ("MSE", -1), ("MAE", -1)),
    "pds": (("PDS_L1", 1), ("PDS_L2", 1), ("PDS_cos", 1)),
    "de": (("DEOver", 1), ("DEPrec", 1), ("AUROC", 1), ("AUPRC", 1)),
    "direction": (("DirAgr", 1),),
}


def rank_candidates(items: dict[str, dict[str, float]]) -> dict[str, dict]:
    names = list(items)
    family_scores = {name: {} for name in names}
    for family, members in FAMILIES.items():
        metric_ranks = []
        for metric, direction in members:
            values = np.asarray([direction * items[name][metric] for name in names])
            metric_ranks.append(rankdata(-values, method="average"))
        average = np.asarray(metric_ranks).mean(0)
        for name, value in zip(names, average):
            family_scores[name][family] = float(value)
    return {
        name: {
            "family_ranks": family_scores[name],
            "selector": float(np.mean(list(family_scores[name].values()))),
        }
        for name in names
    }


EXTERNAL_FAMILIES = {
    "numeric": (("PDCorr", True), ("MSE", False), ("MAE", False)),
    "pds": (("PDS_L1", True), ("PDS_L2", True), ("PDS_cos", True)),
    "de": (("DEOver", True), ("DEPrec", True), ("AUROC", True), ("AUPRC", True)),
    "direction": (("DirAgr", True),),
}


def external_ranks(values):
    """Rank validation checkpoints, allowing undefined metric values (NaN)."""
    updates = sorted(values)
    families = {}
    metrics = {}
    for family, members in EXTERNAL_FAMILIES.items():
        rows = []
        for metric, higher in members:
            v = np.asarray([values[u].get(metric, np.nan) for u in updates], np.float64)
            if np.isinf(v).any():
                raise ValueError("Infinite metric is invalid, not statistical NA")
            if not np.isfinite(v).all():
                finite = np.isfinite(v)
                if not finite.any():
                    continue
                worst = np.nanmin(v) - 1 if higher else np.nanmax(v) + 1
                v = np.where(finite, v, worst)
            rank = rankdata(-v if higher else v, method="average")
            rows.append(rank)
            metrics[metric] = rank.tolist()
        if rows:
            families[family] = np.mean(rows, axis=0)
    if not families:
        raise ValueError("No definable selector family")
    score = np.mean(list(families.values()), axis=0)
    chosen = updates[int(np.flatnonzero(score == score.min())[0])]
    return chosen, dict(
        family_scores={k: v.tolist() for k, v in families.items()},
        metric_ranks=metrics,
        overall_score=score.tolist(),
    )


HEAD_FAMILIES = {
    "de": (("AUPRC", 1), ("AUROC", 1), ("DEOver", 1), ("DEPrec", 1), ("ES", 1)),
    "numeric": (("PDCorr", 1), ("MSE", -1), ("MAE", -1)),
    "direction": (("DirAgr", 1), ("LFCSpear", 1)),
    "pds": (("PDS_L1", 1), ("PDS_L2", 1), ("PDS_cos", 1)),
}


TOL = {"PDCorr": 1e-6, "MSE": 1e-9, "PDS_L1": 1e-8, "PDS_L2": 1e-8, "PDS_cos": 1e-8}


def tolerant_ranks(values, direction, tolerance):
    values = np.asarray(values, float)
    order = np.argsort(-values if direction > 0 else values, kind="mergesort")
    ranks = np.empty(len(values), float)
    i = 0
    while i < len(order):
        j = i + 1
        anchor = values[order[i]]
        while j < len(order) and (
            values[order[j]] == anchor or abs(values[order[j]] - anchor) < tolerance
        ):
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2
        i = j
    return ranks


UPDATES = (400, 1000, 2000, 4000)


def rank_trajectory(values_by_update):
    if tuple(sorted(values_by_update)) != UPDATES:
        raise ValueError("all four registered checkpoint metrics required")
    rows = [
        dict(update=u, metrics=values_by_update[u], metric_ranks={}, family_ranks={}) for u in UPDATES
    ]
    unavailable = []
    for family, spec in HEAD_FAMILIES.items():
        ranks = []
        for name, direction in spec:
            values = np.asarray([row["metrics"][name] for row in rows], np.float64)
            if not np.isfinite(values).all():
                unavailable.append(
                    dict(
                        metric=name,
                        reason="common finite metric set; missing in at least one candidate",
                        values=[float(v) if np.isfinite(v) else None for v in values],
                    )
                )
                continue
            rank = (
                tolerant_ranks(values, direction, TOL[name])
                if name in TOL
                else rankdata(-values if direction > 0 else values, method="average")
            )
            ranks.append(rank)
            for row, value in zip(rows, rank):
                row["metric_ranks"][name] = float(value)
        if not ranks:
            raise ValueError("family has no definable common member: " + family)
        for i, row in enumerate(rows):
            row["family_ranks"][family] = float(np.mean([r[i] for r in ranks]))
    for row in rows:
        row["selector_score"] = float(np.mean(list(row["family_ranks"].values())))
    winner = min(rows, key=lambda r: (r["selector_score"], r["update"]))
    return winner, rows, unavailable


def select(dataset, stage, metrics):
    if stage in ("router", "scorer"):
        return rank_trajectory(metrics)[0]["update"]
    if stage not in ("mean", "shape") or sorted(metrics) != [2000, 4000, 6000, 8000]:
        raise ValueError("Expected four validation results for the mean or shape adapter")
    if dataset not in ("pbmc", "nadig"):
        return external_ranks(metrics)[0]
    if any(
        not np.isfinite(row[key])
        for row in metrics.values()
        for group in FAMILIES.values()
        for key, _ in group
    ):
        raise ValueError("Undefined internal adapter selection metric")
    ranked = rank_candidates({str(k): v for k, v in metrics.items()})
    return int(min(ranked, key=lambda k: (ranked[k]["selector"], int(k))))
