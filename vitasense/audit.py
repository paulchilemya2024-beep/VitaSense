"""Train-only mutual information screening, in nats; association is not causation."""
import math
from bisect import bisect_right
from collections import Counter
from .schema import LIFESTYLE, LABS, RDA, SYMPTOMS, NUMERIC, SECONDARY_TARGET, TARGET


def mutual_information(x, y):
    pairs = Counter(zip(x, y))
    cx, cy = Counter(x), Counter(y)
    n = len(x)
    if n == 0 or n != len(y):
        raise ValueError("nonempty equal-length arrays required")
    return sum(count / n * math.log(count * n / (cx[a] * cy[b]))
               for (a, b), count in pairs.items())


def train_shortcut_audit(rows, bins=10):
    if not rows or bins < 2:
        raise ValueError("nonempty training rows and at least 2 bins required")
    y = [r[TARGET] for r in rows]
    columns = LIFESTYLE + SYMPTOMS + LABS + RDA + (
        "symptoms_count", "symptoms_list", SECONDARY_TARGET)
    results = []
    for col in columns:
        x = [r[col] for r in rows]
        if col in NUMERIC:
            ordered = sorted(x)
            cuts = sorted(set(ordered[len(ordered) * i // bins] for i in range(1, bins)))
            x = [bisect_right(cuts, val) for val in x]
        results.append({"feature": col, "mutual_information_nats": round(mutual_information(x, y), 6),
                        "excluded_from_default_tiers": col in ("symptoms_count", "symptoms_list", SECONDARY_TARGET)})
    return sorted(results, key=lambda item: (-item["mutual_information_nats"], item["feature"]))
