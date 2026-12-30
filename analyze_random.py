"""Main test of runs_random.sh: is the loss of cite-first at the last position smaller with unrelated documents?
Usage (from ~/lim_v2, with LIM_REPO_DIR and LIM_WORK set): python analyze_random.py ROUND2_RESULTS TOP3_RESULTS RANDOM_RESULTS"""
import json, os, re, string, sys
import numpy as np
r2, t3, rd = sys.argv[1:4]
os.environ.update(LIM_RUN_INFERENCE="False", LIM_ANALYZE="False", LIM_PILOT="False")
ns = {"__name__": "lim"}
try:
    exec(compile(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lim_experiment.py")).read(), "lim", "exec"), ns)
except SystemExit:
    pass
S, G, P = ns["score"], ns["GOLDS"], ns["POSITIONS"]
C = ("direct", "cite_first", "answer_first", "cite_top3")
def norm(s):
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())
# same rules as files/rescore_all.py (fixed mode)
THINK = re.compile(r"<think>.*?</think>", re.S)
# PURE citation lines only ("Document: [5]", "Documents: [2], [5], [9]"); prose lines starting "Document [5] states ..." are kept
CITE_LINE = re.compile(r"^\W*(?:documents?\W*:?\s*(?:\[?\s*\d+\s*\]?(?:[\s,;:&*.]|and)*)+)+$", re.I)
# trailing citation field, also a list: "Paris. Document: [5]", "... Document: [1], [2], [3]"
INLINE_DOC = re.compile(r"\s*\(?\s*\**\s*documents?\s*\**\s*:?\s*\**\s*\[?\s*\d+\s*\]?(?:\s*(?:,|;|&|and)?\s*\[?\s*\d+\s*\]?)*"
                        r"\s*\**\s*\)?\s*\.?\s*$", re.I)
ANS_LABEL = re.compile(r"(?im)^\W*answer\W*:\s*")
def body(o):   # extended score, every citation condition: whole output minus citation lines/fields minus the "Answer:" label(s)
    o = THINK.sub("", o)
    o = "\n".join(INLINE_DOC.sub("", l) for l in o.splitlines() if not CITE_LINE.match(l.strip()))
    return ANS_LABEL.sub("", o)
def load(paths):
    line, whole, hit = {}, {}, {}
    for p in paths:
        for l in open(p):
            r = json.loads(l)
            if r["cond"] not in C: continue
            k = r["cond"], r["qid"], r["gold_index"]; s = S(r["output"], r["cond"], G[r["qid"]], r["gold_index"])
            o = r["output"]; t = norm(o if r["cond"] == "direct" else body(o))
            line[k], whole[k] = 100. * bool(s["correct"]), 100. * any(norm(a) and norm(a) in t for a in G[r["qid"]])
            hit[k] = 100. * bool(s.get("in_top3") if r["cond"] == "cite_top3" else s["cite_correct"])
    Q = sorted({q for _, q, _ in line})
    mk = lambda D: {c: np.array([[D[c, q, g] for g in P] for q in Q]) for c in C}
    return Q, mk(line), mk(whole), mk(hit)
idx = np.random.default_rng(0).integers(0, 1000, (10_000, 1000))
def ci(v):
    lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5]); return f"{v.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]" + ("*" if lo > 0 or hi < 0 else "")
for m in ("1.7B", "4B"):
    f = f"Qwen3-{m}__20docs-%s__main.jsonl"
    Q, L0, W0, H0 = load([f"{r2}/{f % 'retrieved'}", f"{t3}/{f % 'retrieved'}"]); Q1, L1, W1, H1 = load([f"{rd}/{f % 'random'}"])
    assert Q == Q1 and len(Q) == 1000
    print(f"\n######## {m}, random distractors, {len(Q)} questions")
    for tag, A0, A1 in (("first line", L0, L1), ("whole answer", W0, W1)):
        print(f"[{tag}]")
        for c in C: print(f"  {c:12s}", *(f"{x:5.1f}" for x in A1[c].mean(0)), f"| avg {A1[c].mean():.1f}")
        a, b = (A["cite_first"][:, -1] - A["direct"][:, -1] for A in (A0, A1))
        print(f"  position 20, cite_first - direct: retrieved {ci(a)} | random {ci(b)} | MAIN random - retrieved {ci(b - a)}")
        a, b = (A["cite_top3"][:, -1] - A["cite_first"][:, -1] for A in (A0, A1))
        print(f"  position 20, cite_top3 - cite_first: retrieved {ci(a)} | random {ci(b)}")
        for c in C[1:]: print(f"  average, {c} - direct, random: {ci((A1[c] - A1['direct']).mean(1))}")
    for c in C[1:]: print(f"gold cited %, {c:12s} retrieved", *(f"{x:.0f}" for x in H0[c].mean(0)), "| random", *(f"{x:.0f}" for x in H1[c].mean(0)))
