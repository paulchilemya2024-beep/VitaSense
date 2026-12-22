"""Strict source validation and deterministic stratified splitting."""
import csv
import hashlib
import io
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from .schema import *


class DataValidationError(ValueError):
    pass


def parse_row(raw, line):
    def fail(message):
        raise DataValidationError(f"CSV line {line}: {message}")

    if None in raw or any(v is None or not v.strip() for v in raw.values()):
        fail("missing, blank, or extra field")
    row = {k: v.strip() for k, v in raw.items()}
    for col, allowed in CATEGORIES.items():
        if row[col] not in allowed:
            fail(f"invalid category for {col}: {row[col]!r}")
    for col in NUMERIC + BINARY + ("symptoms_count",):
        try:
            v = float(row[col])
        except ValueError:
            fail(f"{col} must be numeric")
        if not math.isfinite(v) or v < 0:
            fail(f"{col} must be finite and nonnegative")
        if col in BINARY or col in ("age", "symptoms_count"):
            if not v.is_integer() or (col in BINARY and v not in (0, 1)):
                fail(f"invalid integer or binary value for {col}")
            v = int(v)
        if col in ("age", "bmi") and v <= 0:
            fail(f"{col} must be positive")
        row[col] = v
    listed = [] if row["symptoms_list"] == "None" else row["symptoms_list"].split(";")
    if len(set(listed)) != len(listed) or set(listed) - SYMPTOM_NAMES:
        fail("unrecognized or duplicate symptom in symptoms_list")
    if row["symptoms_count"] != len(listed):
        fail("symptoms_count disagrees with symptoms_list")
    for col in FLAGS:
        if row[col] != int(col.removeprefix("has_") in listed):
            fail(f"{col} disagrees with symptoms_list")
    row["has_dry_skin"] = int("dry_skin" in listed)
    return row


def load_dataset(path):
    """Read exact bytes once; SHA-256 ties split artifacts to the original data."""
    content = Path(path).read_bytes()
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    if not reader.fieldnames or len(reader.fieldnames) != len(EXPECTED) or set(reader.fieldnames) != set(EXPECTED):
        raise DataValidationError("CSV header does not match the 34-column source schema")
    rows, seen = [], set()
    for index, raw in enumerate(reader):
        row = parse_row(raw, index + 2)
        signature = tuple(row[k] for k in EXPECTED)
        if signature in seen:
            raise DataValidationError(f"duplicate row at CSV line {index + 2}")
        seen.add(signature)
        row["row_id"] = index
        rows.append(row)
    if not rows:
        raise DataValidationError("empty dataset")
    if set(r[TARGET] for r in rows) != set(LABELS):
        raise DataValidationError("one or more expected target classes are missing")
    return rows, hashlib.sha256(content).hexdigest()


def stratified_split(rows, fraction=0.2, seed=42):
    """Allocate exactly round(N*fraction) test rows via largest remainders."""
    if not 0 < fraction < 1:
        raise ValueError("fraction must be between 0 and 1")
    groups = defaultdict(list)
    for row in rows:
        groups[row[TARGET]].append(row["row_id"])
    if len({r["row_id"] for r in rows}) != len(rows):
        raise ValueError("row IDs must be unique")
    quota = {k: len(v) * fraction for k, v in groups.items()}
    counts = {k: math.floor(q) for k, q in quota.items()}
    remainder = round(len(rows) * fraction) - sum(counts.values())
    for label in sorted(groups, key=lambda k: (-(quota[k] - counts[k]), k))[:remainder]:
        counts[label] += 1
    rng = random.Random(seed)
    train, test = [], []
    for label in sorted(groups):
        ids = sorted(groups[label])
        if not 0 < counts[label] < len(ids):
            raise ValueError(f"cannot allocate {label} to both splits")
        rng.shuffle(ids)
        test.extend(ids[:counts[label]])
        train.extend(ids[counts[label]:])
    return sorted(train), sorted(test)


def class_counts(rows):
    return dict(sorted(Counter(r[TARGET] for r in rows).items()))


def audit(rows):
    """Summary for schema quality; not a model or clinical analysis."""
    return {
        "records": len(rows),
        "source_columns": len(EXPECTED),
        "target_counts": class_counts(rows),
        "secondary_target_counts": dict(sorted(Counter(r[SECONDARY_TARGET] for r in rows).items())),
        "alcohol_categories": dict(sorted(Counter(r["alcohol_consumption"] for r in rows).items())),
        "no_symptoms": sum(r["symptoms_list"] == "None" for r in rows),
        "dry_skin": sum(r["has_dry_skin"] for r in rows),
        "numeric_ranges": {k: {"min": min(r[k] for r in rows), "max": max(r[k] for r in rows)} for k in NUMERIC},
        "schema_validation": "passed",
    }


def write_rows(path, rows):
    # Raw symptom list and count are intentionally retained only in original CSV.
    columns = ("row_id",) + LIFESTYLE + SYMPTOMS + RDA + LABS + (TARGET, SECONDARY_TARGET)
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def prepare(source, output, seed=42, fraction=0.2):
    rows, digest = load_dataset(source)
    train_ids, test_ids = stratified_split(rows, fraction, seed)
    training, testing = ([rows[i] for i in ids] for ids in (train_ids, test_ids))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1, "algorithm": "largest_remainder_python_random_v1",
        "source_sha256": digest, "seed": seed, "test_fraction": fraction,
        "train_ids": train_ids, "test_ids": test_ids,
        "train_class_counts": class_counts(training), "test_class_counts": class_counts(testing),
        "feature_tiers": TIERS, "forbidden_features": EXCLUDED,
    }
    manifest_path = out / "split_manifest.json"
    canonical = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if manifest_path.exists() and manifest_path.read_text(encoding="utf-8") != canonical:
        raise DataValidationError("locked split differs; use a new output directory rather than overwriting it")
    manifest_path.write_text(canonical, encoding="utf-8")
    write_rows(out / "train.csv", training)
    write_rows(out / "test.csv", testing)
    (out / "data_audit.json").write_text(json.dumps(audit(rows), indent=2) + "\n", encoding="utf-8")
    from .audit import train_shortcut_audit
    (out / "train_shortcut_audit.json").write_text(json.dumps(train_shortcut_audit(training), indent=2) + "\n", encoding="utf-8")
    return manifest

