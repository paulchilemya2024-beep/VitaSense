import csv
import json
import tempfile
import unittest
from pathlib import Path

from vitasense.audit import mutual_information, train_shortcut_audit
from vitasense.data import DataValidationError, audit, load_dataset, parse_row, prepare, stratified_split
from vitasense.schema import *


def fixture():
    rows = []
    for i in range(50):
        row = {k: "100" for k in RDA + LABS}
        row.update({k: choices[0] for k, choices in CATEGORIES.items()})
        row.update({k: "0" for k in BINARY})
        row.update(age=str(18 + i), bmi="25", alcohol_consumption="None",
                   symptoms_count="1", symptoms_list="dry_skin",
                   disease_diagnosis=LABELS[i // 10])
        rows.append(row)
    return rows


def write_fixture(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXPECTED)
        writer.writeheader()
        writer.writerows(rows)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "input.csv"
        write_fixture(self.source, fixture())

    def test_none_is_preserved_and_dry_skin_recovered(self):
        rows, digest = load_dataset(self.source)
        self.assertEqual(len(digest), 64)
        self.assertEqual(rows[0]["alcohol_consumption"], "None")
        self.assertEqual(rows[0]["has_dry_skin"], 1)
        self.assertEqual(audit(rows)["dry_skin"], 50)

    def test_blank_rejected(self):
        row = fixture()[0]
        row["alcohol_consumption"] = ""
        with self.assertRaisesRegex(DataValidationError, "blank"):
            parse_row(row, 2)

    def test_invalid_flag_rejected(self):
        row = fixture()[0]
        row["has_fatigue"] = "1"
        with self.assertRaisesRegex(DataValidationError, "disagrees"):
            parse_row(row, 2)

    def test_invalid_count_rejected(self):
        row = fixture()[0]
        row["symptoms_count"] = "2"
        with self.assertRaisesRegex(DataValidationError, "disagrees"):
            parse_row(row, 2)

    def test_invalid_numeric_rejected(self):
        row = fixture()[0]
        row["bmi"] = "NaN"
        with self.assertRaisesRegex(DataValidationError, "finite"):
            parse_row(row, 2)

    def test_duplicate_rejected(self):
        data = fixture()
        write_fixture(self.source, data + [data[0]])
        with self.assertRaisesRegex(DataValidationError, "duplicate"):
            load_dataset(self.source)

    def test_split_stratified_and_reproducible(self):
        rows, _ = load_dataset(self.source)
        a, b = stratified_split(rows)
        self.assertEqual((a,b), stratified_split(rows))
        self.assertEqual((len(a), len(b)), (40,10))
        self.assertFalse(set(a) & set(b))
        self.assertEqual(set(a) | set(b), set(range(50)))
        for label in LABELS:
            self.assertEqual(sum(rows[i][TARGET] == label for i in b), 2)

    def test_no_forbidden_features(self):
        for tier in TIERS.values():
            self.assertFalse(set(tier) & set(EXCLUDED))
        self.assertFalse(set(RDA) & set(TIERS["labs"]))
        self.assertFalse(set(LABS) & set(TIERS["symptoms"]))

    def test_mutual_information(self):
        self.assertAlmostEqual(mutual_information([0,0,1,1], [0,1,0,1]), 0)
        self.assertGreater(mutual_information([0,0,1,1], [0,0,1,1]), 0.69)
        rows, _ = load_dataset(self.source)
        self.assertTrue(train_shortcut_audit(rows))

    def test_end_to_end_and_lock(self):
        out = self.root / "processed"
        manifest = prepare(self.source, out)
        self.assertEqual(prepare(self.source, out), manifest)
        for name, expected in (("train.csv", 40), ("test.csv", 10)):
            with (out / name).open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), expected)
            self.assertNotIn("symptoms_list", rows[0])
        self.assertTrue(json.loads((out / "train_shortcut_audit.json").read_text()))
        with self.assertRaisesRegex(DataValidationError, "locked split differs"):
            prepare(self.source, out, seed=43)


if __name__ == "__main__":
    unittest.main()
