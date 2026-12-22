"""Training-only artifact reader and deterministic CV."""
import csv
import hashlib
import io
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from .schema import LIFESTYLE, SYMPTOMS, LABS, RDA, TARGET, SECONDARY_TARGET, LABELS, NUMERIC, CATEGORIES


def load_training(processed):
    root = Path(processed)
    manifest_bytes = (root / "split_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    train_ids, test_ids = manifest["train_ids"], manifest["test_ids"]
    if len(set(train_ids)) != len(train_ids) or len(set(test_ids)) != len(test_ids) or set(train_ids) & set(test_ids):
        raise ValueError("split manifest has duplicate or overlapping IDs")
    content = (root / "train.csv").read_bytes()
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    expected = ("row_id",) + LIFESTYLE + SYMPTOMS + RDA + LABS + (TARGET, SECONDARY_TARGET)
    if reader.fieldnames != list(expected):
        raise ValueError("train.csv header does not match Phase 1 output")
    rows = []
    for raw in reader:
        row = dict(raw)
        if None in row or any(v is None or not v.strip() for v in row.values()):
            raise ValueError("training rows cannot have blank or extra fields")
        for k in NUMERIC:
            row[k] = float(row[k])
            if not math.isfinite(row[k]) or row[k] < 0:
                raise ValueError(f"invalid numeric feature: {k}")
        for k in (*SYMPTOMS, SECONDARY_TARGET):
            if row[k] not in ("0", "1"):
                raise ValueError(f"invalid binary field: {k}")
            row[k] = int(row[k])
        for k, allowed in CATEGORIES.items():
            if row[k] not in allowed:
                raise ValueError(f"invalid category: {k}")
        row["row_id"] = int(row["row_id"])
        rows.append(row)
    if [r["row_id"] for r in rows] != train_ids:
        raise ValueError("training rows differ from locked manifest")
    if dict(Counter(r[TARGET] for r in rows)) != manifest["train_class_counts"]:
        raise ValueError("training class counts differ from manifest")
    if set(r[TARGET] for r in rows) != set(LABELS):
        raise ValueError("training data must contain all expected classes")
    return rows, {
        "source_sha256": manifest["source_sha256"],
        "train_sha256": hashlib.sha256(content).hexdigest(),
        "split_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest()
    }


def stratified_folds(y, n_splits=5, seed=42):
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    groups = defaultdict(list)
    for index, label in enumerate(y):
        groups[label].append(index)
    if not groups or min(map(len, groups.values())) < n_splits:
        raise ValueError("every class needs at least n_splits training records")
    rng = random.Random(seed)
    val_sets = [[] for _ in range(n_splits)]
    offset = 0
    for label in sorted(groups):
        indices = groups[label][:]
        rng.shuffle(indices)
        for i, index in enumerate(indices):
            val_sets[(offset + i) % n_splits].append(index)
        offset = (offset + len(indices)) % n_splits
    universe = set(range(len(y)))
    return [(sorted(universe - set(val)), sorted(val)) for val in val_sets]
