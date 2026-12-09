"""Fixed sampling choices for the five benchmarks and deterministic defaults for new keys."""

from functools import lru_cache
from pathlib import Path
import hashlib
import json


@lru_cache(maxsize=None)
def sampling_plan(dataset):
    path = Path(__file__).resolve().parents[1] / "configs" / "sampling" / f"{dataset}.json"
    plan = json.loads(path.read_text(encoding="utf8")) if path.is_file() else {}
    identities = plan.get("identities", [])
    return (dict(identities), {key: i for i, (key, _) in enumerate(identities)},
            plan.get("population_seeds", {}), plan.get("schedule_seed", 42))


def key_seed(*parts):
    payload = "|".join(map(str, parts)).encode("utf8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def fold_of(dataset, identity):
    folds = sampling_plan(dataset)[0]
    if identity in folds:
        return folds[identity]
    return key_seed("fold", dataset, identity) % 5


def schedule_order(dataset, identities):
    _, order, _, seed = sampling_plan(dataset)
    known = sorted((x for x in identities if x in order), key=order.__getitem__)
    new = sorted(x for x in identities if x not in order)
    return known + new, seed


def population_seed(dataset, key, purpose):
    seeds = sampling_plan(dataset)[2].get(key, {})
    if purpose in seeds:
        return seeds[purpose]
    return key_seed("population", dataset, key, purpose)
