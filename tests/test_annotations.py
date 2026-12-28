import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from openpyxl import load_workbook

from src import annotations
from src.common import read


class WorkbookImport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "annotation.xlsx"
        self.ps, self.refs = annotations.sources()
        with patch.object(annotations, "sources", return_value=(self.ps[:3], self.refs)):
            annotations.create(self.path)
        self.wb = load_workbook(self.path)
        self.sheet = self.wb["Questions"]

    def load(self):
        self.wb.save(self.path)
        with patch.object(annotations, "ROOT", self.root), patch.object(
                annotations, "sources", return_value=(self.ps[:3], self.refs)):
            annotations.import_sheet(self.path)
        return read(self.root / "questions.jsonl")

    def fill(self, i, passage):
        for column, value in {"B": passage["passage_id"], "D": "Which fictional marker?",
                              "E": "zircon", "F": passage["text"][:35], "G": "other"}.items():
            self.sheet[f"{column}{i}"] = value

    def test_roundtrip(self):
        self.assertEqual(self.wb.sheetnames, ["Questions", "Passages"])
        self.assertEqual(len(self.sheet.data_validations.dataValidation), 3)
        self.assertIn("MATCH(B9,", self.sheet["C9"].value)
        self.fill(7, self.ps[1])
        self.fill(9, self.ps[0])
        self.sheet["H9"] = "zircon | zirconium"
        self.sheet["J9"] = True
        self.sheet["I9"] = "Test reviewer"
        first, second = self.load()
        self.assertEqual(first["gold_passage_id"], self.ps[1]["passage_id"])
        self.assertFalse(first["human_verified"])
        self.assertTrue(second["human_verified"])
        self.assertEqual(second["accepted_answers"], ["zircon", "zirconium"])
        self.assertEqual(first["source_url"], self.refs[first["gold_passage_id"]]["source_url"])

    def test_wrong_snapshot(self):
        self.wb["Passages"]["D7"] = "Changed source"
        with self.assertRaisesRegex(ValueError, "snapshot"):
            self.load()

    def test_bad_rows(self):
        with self.assertRaisesRegex(ValueError, "No annotations"):
            self.load()
        self.fill(7, self.ps[0])
        self.sheet["J7"] = "TRUE"
        with self.assertRaisesRegex(ValueError, "reviewer"):
            self.load()
        self.sheet["J7"] = False
        self.fill(8, self.ps[0])
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.load()
        self.sheet["B8"] = "Unknown"
        with self.assertRaisesRegex(ValueError, "unknown"):
            self.load()
        self.sheet["F7"] = "This is not a quote."
        with self.assertRaisesRegex(ValueError, "exact quote"):
            self.load()
