import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from src import build_questions as builder
from src.collect_wikipedia import fetch
from src.common import read, write
from src.build_contexts import contexts


class Collection(unittest.TestCase):
    def test_api(self):
        session = Mock()
        page = dict(title="Test animal", lastrevid=42, fullurl="https://example.org",
                    extract="A" * 80 + "\n== Habitat ==\n" + "B" * 90 + "\n== References ==\n" + "C" * 90)
        session.get.return_value.json.return_value = {"query": {"pages": [page]}}
        article = fetch(session, "Alias", "fish")
        self.assertEqual(article["sections"], ["Lead", "Habitat"])
        self.assertEqual(article["revision_id"], 42)
        page["pageprops"] = {"disambiguation": ""}
        with self.assertRaises(ValueError):
            fetch(session, "Alias", "fish")

    def test_annotation(self):
        ps = read("data/processed/passages.jsonl")
        articles = read("data/raw/articles.jsonl")
        rows = list(builder.blank_rows(articles, ps))
        p = ps[1]
        rows[1].update(question="Which fictional marker is used?", question_type="test",
                       gold_answer="synthetic", evidence_quote=p["text"])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sheet = root / "review.csv"
            write(root / "passages.jsonl", ps)
            with sheet.open("w", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            with patch.object(builder, "ROOT", root), patch.object(builder, "SHEET", sheet):
                builder.export()
            q, = read(root / "questions.jsonl")
            self.assertFalse(q["human_verified"])
            self.assertEqual(q["accepted_answers"], ["synthetic"])
            self.assertEqual(q["gold_passage_id"], p["passage_id"])
            cs = list(contexts(q, {x["passage_id"]: x for x in ps}, 42))
            self.assertEqual(len(cs), 5)
            self.assertEqual(cs[-1]["ordered_passage_ids"], [p["passage_id"]])
