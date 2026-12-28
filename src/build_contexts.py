import random

from .evaluate import normalize

POSITIONS = {"start": 0, "middle": 4, "end": 9}
ANSWER_FORMAT = ("Return only the answer itself as a word, a short phrase, or a number. "
                 "Do not write a full sentence. Do not include an explanation, a label, "
                 "a document number, or a citation.")
BASELINE = ("Answer the question using the provided documents. " + ANSWER_FORMAT +
            " If the documents do not support an answer, return only UNKNOWN.")
CLOSED = (ANSWER_FORMAT + " If you do not know the answer, return only UNKNOWN.")


def validate(rows, ps):
    splits, seen = {}, set()
    for q in rows:
        key, species = q["question_id"], q["species_id"]
        p = ps[q["gold_passage_id"]]
        answers = {normalize(a) for a in q["accepted_answers"]}
        if (key in seen or splits.setdefault(species, q["split"]) != q["split"]
                or species != p["article_id"] or not q["evidence_quote"].strip()
                or q["evidence_quote"] not in p["text"] or "" in answers
                or normalize(q["gold_answer"]) not in answers
                or any(f" {a} " in f" {normalize(q['question'])} " for a in answers)
                or not q["question"].strip() or type(q["human_verified"]) is not bool
                or (q["human_verified"] and not q["reviewer"].strip())):
            raise ValueError(f"Invalid annotation, duplicate or split leakage: {key}")
        seen.add(key)


def contexts(q, ps, seed):
    gold = q["gold_passage_id"]
    banned = [normalize(a) for a in q["accepted_answers"] + [q["species_id"]]]
    # Prefer introductions from distinct, related articles.
    pool = {}
    for pid, p in ps.items():
        article = p["article_id"]
        if article == q["species_id"] or article in pool:
            continue
        text = " " + normalize(p["text"]) + " "
        if not any(" " + word + " " in text for word in banned):
            pool[article] = pid
    rng = random.Random(f"{seed}:{q['question_id']}")
    ids = sorted(pool.values())
    rng.shuffle(ids)
    ids.sort(key=lambda pid: ps[pid]["taxon_group"] != q["taxon_group"])
    if len(ids) < 9:
        raise ValueError("Insufficient distractors")
    for condition, pos in {**POSITIONS, "closed": None, "oracle": 0}.items():
        ds = ids[:9] if condition in POSITIONS else []
        order = ds.copy()
        if pos is not None:
            order.insert(pos, gold)
        yield dict(question_id=q["question_id"], context_id=f"{q['question_id']}-{condition}",
                   seed=seed, ordered_passage_ids=order, gold_position=pos,
                   distractor_ids=ds, condition=condition)


def prompt(q, ctx, ps):
    docs = [f"Document {i}: {ps[pid]['text']}"
            for i, pid in enumerate(ctx["ordered_passage_ids"], 1)]
    return "\n\n".join([BASELINE if docs else CLOSED, *docs, "Question: " + q["question"]])
