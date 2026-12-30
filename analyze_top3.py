"""Does cite-top-3 (name three likely documents, then answer) repair cite-first?

Same 1,000 questions, documents and settings as round 2. Direct and cite-first come from round 2.
Decided before the runs:
- Main test: average accuracy over the 5 positions, cite-top-3 minus cite-first (95% CI above 0 = better).
- It is only a real fix if it is ALSO better than direct on average.
- Secondary: accuracy with the gold document last, and the middle gap.
- Mechanism: how often the gold document is among the named ones, and accuracy when it is or is not.
Differences below 5 points are called small, as in the other tests. Four models x two orders are reported, all of them.
Usage: python analyze_top3.py ROUND2_RESULTS TOP3_RESULTS main|pilot
"""
import glob, json, os, re, sys
import numpy as np

round2_dir, top3_dir, mode = sys.argv[1:4]
os.environ.update(LIM_RUN_INFERENCE="False", LIM_ANALYZE="False", LIM_PILOT=str(mode == "pilot"), LIM_SWAP_LABELS="")
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lim_experiment.py")).read()
ns = {"__name__": "lim"}
try:
    exec(compile(src, "lim_experiment.py", "exec"), ns)      # data, gold answers and scorer; stops before the analysis
except SystemExit:
    pass
score, GOLDS, P = ns["score"], ns["GOLDS"], ns["POSITIONS"]
CONDS = ("direct", "cite_first", "cite_top3")

def load(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r["cond"] in CONDS:
            out[r["cond"], r["qid"], r["gold_index"]] = {**score(r["output"], r["cond"], GOLDS[r["qid"]], r["gold_index"]), "cut": bool(r["truncated"])}
    return out

summary = {}
for path in sorted(glob.glob(f"{top3_dir}/*__{mode}*.jsonl"), key=lambda p: (float(re.search(r"Qwen3-([\d.]+)B", p).group(1)), p)):
    name = os.path.basename(path)
    d = {**load(os.path.join(round2_dir, name)), **load(path)}
    qs = sorted({q for c, q, g in d if c == "cite_top3"})
    get = lambda c, k: np.array([[float(d[c, q, g][k]) for g in P] for q in qs])
    A = {c: 100 * get(c, "correct") for c in CONDS}
    print(f"\n######## {name}: {len(qs)} questions")
    for c in CONDS:
        print(f"{c:11s} accuracy by position:", *(f"{x:5.1f}" for x in A[c].mean(0)), f"| average {A[c].mean():.1f}")
    hit, first, ok = get("cite_top3", "in_top3"), get("cite_top3", "cite_correct"), A["cite_top3"]
    one = get("cite_first", "cite_correct")
    print("gold cited, cite_first :", *(f"{100*x:5.1f}" for x in one.mean(0)))
    print("gold in the top 3      :", *(f"{100*x:5.1f}" for x in hit.mean(0)), "| named first:", *(f"{100*x:5.1f}" for x in first.mean(0)))
    print(f"cite_top3 accuracy: {ok[first == 1].mean():.1f} if gold is first, {ok[(hit == 1) & (first == 0)].mean():.1f} if second or third, {ok[hit == 0].mean():.1f} if not named")
    print(f"cite_top3 format ok {100*get('cite_top3', 'format_ok').mean():.1f}%, cut by the token limit {100*get('cite_top3', 'cut').mean():.1f}%")
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(qs), (10_000, len(qs)))
    gap = lambda m: m[:, len(P) // 2] - (m[:, 0] + m[:, -1]) / 2
    for ref in ("cite_first", "direct"):
        D = ok - A[ref]
        for title, v in ((f"average, top3 - {ref}" + (" (MAIN)" if ref == "cite_first" else ""), D.mean(1)),
                         (f"gold last, top3 - {ref}", D[:, -1]), (f"middle gap, top3 - {ref}", gap(ok) - gap(A[ref]))):
            lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5])
            print(f"   {title}: {v.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]")
            summary[f"{name[:-6]} | {title}"] = [round(float(x), 2) for x in (v.mean(), lo, hi)]
json.dump(summary, open(os.path.join(top3_dir, "..", f"summary_top3__{mode}.json"), "w"), indent=1)
