"""Run the hand-written parser/scorer tests of files/lim_experiment.py standalone (no data, no vLLM, no `regex`).
Executes the paper's metric (regex -> re) and section 7 of lim_experiment.py up to the test loop."""
import re, sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project folder that contains files/
ns = {"__name__": "t"}
exec(open(os.path.join(ROOT, "scratch/gold/metrics.py")).read().replace("import regex", "import re as regex"), ns)
src = open(os.path.join(ROOT, sys.argv[1] if len(sys.argv) > 1 else "files/lim_experiment.py")).read()
lines = src.splitlines()
ns["CITE_CONDS"] = next(eval(l.split("=", 1)[1]) for l in lines if l.startswith("CITE_CONDS"))
tok = src[src.index("def token_subspan"):src.index("def has_answer")]
sec = src[src.index("# ===== 7. PARSE AND SCORE"):src.index('print(f"{len(tests)} parser/scorer tests passed")')]
exec(tok, ns); exec(sec, ns)
print(f"{len(ns['tests'])} parser/scorer tests passed")

# ---------- fix round 2: files/rescore_all.py fixed mode (parser copy, extended score, numfail) ----------
import importlib.util
spec = importlib.util.spec_from_file_location("rescore_all", os.path.join(ROOT, "files/rescore_all.py"))
ra = importlib.util.module_from_spec(spec); spec.loader.exec_module(ra)
# body() copies in analyze_random.py / top3_chk.py (numpy-free part only)
bodies = {}
for p, end in (("files/analyze_random.py", "def load("), ("results_2026-12-29_top3/top3_chk.py", "C=(")):
    s = open(os.path.join(ROOT, p)).read()
    bns = {"re": re}; exec(s[s.index("# same rules as files/rescore_all.py"):s.index(end)], bns); bodies[p] = bns["body"]
def ext(o, c): return ra.score(o, c, G2, GI, False)
G2, GI = ["Paris"], 4
t2 = 0
def chk(cond, msg):
    global t2
    assert cond, msg; t2 += 1
# (1) prose line starting with "Documents [15] ..." is KEPT in the extended score (qid 962 style)
o = "Documents: [15], [16], [18]\nAnswer: <five tools>\nDocuments [15] mentions five steps: Pre-evaluation, strategic planning."
chk(ra.score(o, "cite_top3", ["Pre-evaluation"], 14, False)["ext"] == 100, "qid 962 prose kept")
o = "- **Document [1]**: This document discusses Paris.\nAnswer: unknown\nDocument: [1]"
chk(ext(o, "answer_first")["ext"] == 100, "'- **Document [1]**: ...' prose kept")
# (2) preamble before "Answer:" is kept in ext (qid 2585 style)
o = 'Document [10] states: "the group has a population of 10,605."\n\nAnswer: Not provided.  \nDocument: [10]'
r = ra.score(o, "answer_first", ["10,605"], 9, False)
chk(r["ext"] == 100 and r["main"] == 0 and r["cite"] == 100, "preamble kept in ext")
# (3) trailing citation list stripped from the answer (main and ext), first number counts (qid 410 style)
o = "Answer: Paris is the capital. Document: [1], [2], [3], [17]"
p_ = ra.parse(o, "answer_first", False)
chk(p_["answer"] == "Paris is the capital." and p_["cited"] == 1, f"trailing list stripped: {p_}")
chk("Document" not in ra.extended_text(o, "answer_first", False) and "17" not in ra.extended_text(o, "answer_first", False), "list stripped from ext")
chk(ra.parse("Answer: 17. Documents: [5], [9]", "answer_first", False)["answer"] == "17.", "plural list stripped")
# free-prose declaration is NOT a citation (policy, qid 585 style)
o = "Answer: It was written in 1979. The document that contains the answer is [5]."
p_ = ra.parse(o, "answer_first", False)
chk(p_["cited"] is None and p_["answer"].endswith("is [5]."), f"prose declaration not a citation: {p_}")
# fallback branches strip inline citations too
chk(ra.parse("Document: [5]\nAnswer:\nParis (Document [5])", "cite_first", False)["answer"] == "Paris", "next-line fallback")
chk(ra.parse("Paris. Document: [5]", "cite_first", False)["answer"] == "Paris.", "rest[0] fallback")
chk(ra.parse("Paris. Document: [5]", "cite_first", True)["answer"] == "Paris. Document: [5]", "legacy fallback unchanged")
# qid 1438: empty first Answer line after stripping -> next-line fallback
p_ = ra.parse("Document: [5]\nAnswer: Document: [5]\nAnswer: Thomas Jefferson was the third president.", "cite_first", False)
chk("Thomas Jefferson" in p_["answer"] and p_["cited"] == 5, f"qid 1438: {p_}")
# (4) "Answer: 0" is a numeric answer, not a document number; stricter row needs the number among the cited
chk(ra.score("Documents: 4, 17, 20\nAnswer: 0", "cite_top3", ["3"], 4, False)["numfail"] == 0, "Answer: 0 not numfail (fixed)")
chk(ra.score("Documents: 4, 17, 20\nAnswer: 0", "cite_top3", ["3"], 4, True)["numfail"] == 100, "legacy numfail unchanged")
r = ra.score("Documents: 4, 17, 20\nAnswer: 17", "cite_top3", ["3"], 4, False)
chk(r["numfail"] == 100 and r["numfail_cited"] == 100, "17 among cited")
r = ra.score("Documents: 4, 17, 20\nAnswer: 12", "cite_top3", ["3"], 4, False)
chk(r["numfail"] == 100 and r["numfail_cited"] == 0, "12 not among cited")
# (5) pure citation lines still dropped
for line in ("Documents: [5], [9], [10]", "Document: [3]", "**Documents:** [5], [2], [9]", "Document: 5", "Document [12]",
             "Document: [5] and [9].", "Documents: 4, 17, 20"):
    chk(ra.CITE_LINE.match(line), f"pure citation line dropped: {line}")
    chk(ra.extended_text(line + "\nAnswer: London", "cite_first", False).strip() == "London", f"ext without {line}")
for line in ("Document [5] states: Paris", "Documents [15] mentions five steps", "- **Document [1]**: This document discusses"):
    chk(not ra.CITE_LINE.match(line), f"prose line kept: {line}")
# (6) inline "Paris. Document: [5]" still parsed
p_ = ra.parse("Answer: Paris. Document: [5]", "answer_first", False)
chk(p_["answer"] == "Paris." and p_["cited"] == 5, f"inline citation: {p_}")
chk(ra.score("Answer: Paris. Document: [5]", "answer_first", G2, GI, False)["cite"] == 100, "inline citation credit")
# body() copies agree with rescore_all's extended_text on every case above
cases = ["Documents: [15], [16], [18]\nAnswer: x\nDocuments [15] mentions y", "Preamble 10,605.\n\nAnswer: none\nDocument: [10]",
         "<think>\n\n</think>\n\nDocument: [5]\n**Answer:** Paris. Document: [1], [2]", "Answer: \u20b9 39.97 lakh"]
for c in cases:
    for p, b in bodies.items():
        chk(b(c) == ra.extended_text(c, "cite_first", False), f"{p} body() differs on {c!r}")
# parser copy in rescore_all.py (fixed) == files/lim_experiment.py parse() on the hand-written tests
for out, cond, golds, gi, _ in ns["tests"]:
    a, b = ns["parse"](out, cond), ra.parse(out, cond, False)
    chk(a == b, f"parser copies differ on {out!r}: {a} vs {b}")
print(f"{t2} rescore_all fixed-mode tests passed")
