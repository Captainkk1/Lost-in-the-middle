"""Build a frozen passage set and editable review sheet from curated leads."""
import argparse
import csv
import re
from pathlib import Path

from .common import read, write, config

ROOT = Path("data/processed")
SHEET = ROOT / "review.csv"


def passages(article, tokenizer, name):
    text = article["text"]
    start = end = 0
    count = 0
    # Greedy packing of complete sentences. Never slice an oversized sentence.
    for match in re.finditer(r".+?(?:[.!?](?=\s|$)|(?=\n|$))", text):
        i, j = match.span()
        if len(tokenizer.encode(text[start:j], add_special_tokens=False)) > 150:
            if end > start:
                chunk = text[start:end]
                yield dict(article_id=article["article_id"],
                           passage_id=f"{article['article_id']}:{article['revision_id']}:{start}",
                           taxon_group=article["taxon_group"], text=chunk, offsets=[start, end],
                           section=article["sections"][text.count("\n", 0, start)],
                           token_count=len(tokenizer.encode(chunk, add_special_tokens=False)),
                           tokenizer=name)
                count += 1
                if count == 6:
                    return
            start = i + len(match[0]) - len(match[0].lstrip())
            if len(tokenizer.encode(text[start:j], add_special_tokens=False)) > 150:
                start = end = j
                continue
        end = j


def blank_rows(articles, ps):
    revisions = {a["article_id"]: a["revision_id"] for a in articles}
    for p in ps:
        key = p["article_id"]
        yield dict(question_id="qa_" + p["passage_id"], species_id=key,
                   taxon_group=p["taxon_group"], question_type="", question="",
                   gold_answer="", accepted_answers="", gold_passage_id=p["passage_id"],
                   evidence_quote="", source_url=f"https://en.wikipedia.org/w/index.php?oldid={revisions[key]}",
                   split="test", human_verified="false", reviewer="", notes="", passage=p["text"])


def build(local, blank=False, passages_only=False):
    from transformers import AutoTokenizer
    cfg = config()
    name = cfg["model"] + "@" + cfg["revision"]
    tok = AutoTokenizer.from_pretrained(local or cfg["model"], revision=cfg["revision"])
    articles = read("data/raw/articles.jsonl")
    ps = [p for a in articles for p in passages(a, tok, name)]
    if passages_only:
        if not ps:
            raise ValueError("No passages available for annotation")
        write(ROOT / "passages.jsonl", ps)
        return
    rows = list(blank_rows(articles, ps)) if blank else []
    drafts = [] if blank else config("configs/drafts.yaml")
    for key, typ, question, answers in drafts:
        a = next(a for a in articles if a["article_id"] == key)
        p = next(p for p in ps if p["article_id"] == key)
        gold = answers.split("|")[0]
        if gold.casefold() not in p["text"].casefold():
            raise ValueError((key, gold, p["text"]))
        quote = p["text"].split(". ")[0] + "."
        if quote not in p["text"] or gold.casefold() not in quote.casefold():
            quote = p["text"]
        rows.append(dict(question_id="qa_" + key, species_id=key, taxon_group=a["taxon_group"],
                         question_type=typ, question=question, gold_answer=gold,
                         accepted_answers=answers, gold_passage_id=p["passage_id"],
                         evidence_quote=quote, source_url=f"https://en.wikipedia.org/w/index.php?oldid={a['revision_id']}",
                         split="test", human_verified="false", reviewer="", notes="", passage=p["text"]))
    if not rows:
        raise ValueError("No passages available for annotation")
    write(ROOT / "passages.jsonl", ps)
    with SHEET.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(len(ps), "passages,", len(rows), "review rows")


def export():
    from .build_contexts import validate
    with SHEET.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if any(r[k].strip() for k in
                ("question", "gold_answer", "accepted_answers", "evidence_quote", "reviewer"))
                or r["human_verified"].strip().lower() != "false"]
    if not rows:
        raise ValueError("No questions yet. Fill in at least one row of review.csv.")
    ps = {p["passage_id"]: p for p in read(ROOT / "passages.jsonl")}
    sources = {p["gold_passage_id"]: p for p in blank_rows(read("data/raw/articles.jsonl"), ps.values())}
    for row in rows:
        original = sources[row["gold_passage_id"]]
        if any(row[k] != original[k] for k in ("species_id", "taxon_group", "source_url")):
            raise ValueError(f"Source mismatch: {row['question_id']}")
        if not all(row[k].strip() for k in ("question_id", "question_type", "split")):
            raise ValueError(f"Missing question ID, type or split: {row['gold_passage_id']}")
        if row.pop("passage") != ps[row["gold_passage_id"]]["text"]:
            raise ValueError("Passage edited in review sheet")
        row["human_verified"] = {"true": True, "false": False}[row["human_verified"].strip().lower()]
        row["accepted_answers"] = [s.strip() for s in (row["accepted_answers"] or row["gold_answer"]).split("|")]
    validate(rows, ps)
    write(ROOT / "questions.jsonl", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-tokenizer")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export", action="store_true")
    mode.add_argument("--passages-only", action="store_true")
    mode.add_argument("--blank", action="store_true", help="Create one empty question row per passage")
    args = parser.parse_args()
    if not args.export:
        if SHEET.exists():
            parser.error("Back up and move review.csv before rebuilding, or use --export")
        build(args.local_tokenizer, args.blank, args.passages_only)
    if not args.blank and not args.passages_only:
        export()
