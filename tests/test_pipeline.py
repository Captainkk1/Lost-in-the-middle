import tempfile
import unittest
from pathlib import Path

from src.build_contexts import contexts, prompt, validate
from src.common import config, read
from src.inference import fixtures, dataset, fits, save_once, encode
from src.evaluate import normalize, score
from src.plots import summarize


class Pipeline(unittest.TestCase):
    def setUp(self):
        qs, self.ps = fixtures()
        self.q = qs[0]
        self.cs = list(contexts(self.q, self.ps, 42))

    def test_positions(self):
        self.assertEqual(self.cs, list(contexts(self.q, self.ps, 42)))
        self.assertNotEqual(self.cs[0]["ordered_passage_ids"], list(contexts(self.q, self.ps, 17))[0]["ordered_passage_ids"])
        for c, pos in zip(self.cs, [0, 4, 9]):
            ids = c["ordered_passage_ids"].copy()
            self.assertEqual(len(set(ids)), 10)
            self.assertEqual(ids.pop(pos), self.q["gold_passage_id"])
            self.assertEqual(ids, self.cs[0]["distractor_ids"])
        self.assertEqual([len(c["ordered_passage_ids"]) for c in self.cs], [10, 10, 10, 0, 1])

    def test_no_metadata(self):
        for c in self.cs:
            text = prompt(self.q, c, self.ps)
            self.assertIn("Return only the answer itself", text)
            self.assertIn("return only UNKNOWN", text)
            self.assertEqual("using the provided documents" in text, c["condition"] != "closed")
            self.assertEqual(text, prompt(dict(self.q, gold_answer="LEAK", evidence_quote="LEAK"), c, self.ps))
            self.assertEqual(text.count("amber"), int(c["condition"] != "closed"))
            self.assertTrue(text.endswith(self.q["question"]))

    def test_validation(self):
        for change in (dict(evidence_quote="fake"), dict(question="Is it AMBER?"),
                       dict(human_verified=True, reviewer=""), dict(split="dev")):
            with self.assertRaises(ValueError):
                validate([self.q, dict(self.q, question_id="other", **change)], self.ps)

    def test_limit(self):
        cfg = dict(max_tokens=100, max_new_tokens=10)
        self.assertTrue(fits(90, cfg, 120))
        self.assertFalse(fits(91, cfg, 120))
        self.assertFalse(fits(90, cfg, 99))

    def test_scoring(self):
        q = dict(self.q, accepted_answers=["amber", "deep gold"])
        self.assertTrue(score("  Deep-GOLD. ", q)["correct"])
        self.assertFalse(score("amber or blue", q)["correct"])
        self.assertFalse(score("The color of the crest for fixture0 is amber.", q)["correct"])
        self.assertTrue(score("amber or blue", q)["alias_in_nonexact"])
        self.assertFalse(score("ambergris", q)["alias_in_nonexact"])
        self.assertFalse(score("Amber!", q)["alias_in_nonexact"])
        self.assertTrue(score("...", q)["invalid"])
        rows = [dict(c, status="ok", invalid=False, correct=i != 1) for i, c in enumerate(self.cs)]
        table, diff = summarize(rows, self.cs)
        self.assertEqual(diff["middle_penalty"], 1)
        rows[0]["status"] = "oom"
        table, diff = summarize(rows[:-1], self.cs)
        self.assertFalse(diff)
        self.assertEqual(table[0]["errors"], 1)
        self.assertEqual(table[-1]["pending"], 1)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "record.json"
            save_once(path, self.q)
            save_once(path, self.q)
            self.assertEqual(read(path), [self.q])
            with self.assertRaises(ValueError):
                save_once(path, {})

    def test_corpus(self):
        qs, ps = dataset("preview", dict(config(), limit=30))
        articles = {a["article_id"]: a for a in read("data/raw/articles.jsonl")}
        for p in ps.values():
            i, j = p["offsets"]
            self.assertEqual(p["text"], articles[p["article_id"]]["text"][i:j])
            self.assertLessEqual(p["token_count"], 150)
        for q in qs:
            for c in contexts(q, ps, 42):
                for pid in c["distractor_ids"]:
                    self.assertNotEqual(ps[pid]["article_id"], q["species_id"])
                    for a in q["accepted_answers"]:
                        self.assertNotIn(" "+normalize(a)+" ", " "+normalize(ps[pid]["text"])+" ")

    @unittest.skipUnless(Path(".cache/tokenizer.json").exists(), "optional local Qwen tokenizer")
    def test_real_template(self):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(".cache")
        for c in self.cs:
            ids, stats = encode(tok, prompt(self.q, c, self.ps), c, self.ps)
            if c["gold_position"] is not None:
                snippet = tok.decode(ids[stats["gold_token_start"]:stats["gold_token_end"]])
                self.assertIn(self.q["evidence_quote"], snippet)
