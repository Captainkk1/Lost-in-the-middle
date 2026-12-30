"""Number experiment: is the last document cited less because it is LAST, or because its number is 20?

2 x 2 design, same questions: gold document at position 10 or 20, with the number [10] or [20] printed on it.
Cells where number = position come from round 2; the other two come from runs with LIM_SWAP_LABELS=10,20.
In both, all other documents, their order and the prompt are identical.

Decided before the runs:
- Main outcome: cite-first citation accuracy (the model cites the number printed on the gold document).
- Position effect = mean over both numbers of (position 20 - position 10).
- Number effect   = mean over both positions of (number 20 - number 10).
- An effect is supported if its 95% CI is below 0. If the CI lies inside +-5 points, the effect is small.
- Answer accuracy (cite-first and direct) is secondary.
Usage: python analyze_labels.py ROUND2_RESULTS SWAP_RESULTS main|pilot
"""
import glob, json, os, re, sys
import numpy as np

ordered_dir, swap_dir, mode = sys.argv[1:4]
os.environ.update(LIM_RUN_INFERENCE="False", LIM_ANALYZE="False", LIM_PILOT=str(mode == "pilot"), LIM_SWAP_LABELS="")
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lim_experiment.py")).read()
ns = {"__name__": "lim"}
try:
    exec(compile(src, "lim_experiment.py", "exec"), ns)      # data, gold answers and scorer; stops before the analysis
except SystemExit:
    pass
score, GOLDS = ns["score"], ns["GOLDS"]

def load(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r["cond"] in ("cite_first", "direct") and r["gold_index"] in (9, 19):
            number = r.get("gold_label", r["gold_index"] + 1)
            s = score(r["output"], r["cond"], GOLDS[r["qid"]], number - 1)
            out[r["cond"], r["gold_index"] + 1, number, r["qid"]] = (s["cite_correct"], s["correct"], s["cited"])
    return out

summary = {}
for path in sorted(glob.glob(f"{swap_dir}/*-swap10-20__{mode}*.jsonl"),
                   key=lambda p: (float(re.search(r"Qwen3-([\d.]+)B", p).group(1)), p)):
    name = os.path.basename(path)
    d = {**load(os.path.join(ordered_dir, name.replace("-swap10-20", ""))), **load(path)}
    qs = sorted(q for c, p, n, q in d if (c, p, n) == ("cite_first", 20, 10))
    print(f"\n######## {name}: {len(qs)} questions")
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(qs), (10_000, len(qs)))
    for cond, col, title in (("cite_first", 0, "citation accuracy (main)"), ("cite_first", 1, "answer accuracy, cite first"), ("direct", 1, "answer accuracy, direct")):
        X = {(p, n): 100 * np.array([d[cond, p, n, q][col] for q in qs]) for p in (10, 20) for n in (10, 20)}
        print(title, "|", "  ".join(f"position {p} number {n}: {X[p, n].mean():.1f}" for p, n in X))
        eff = {"position effect": (X[20, 10] + X[20, 20] - X[10, 10] - X[10, 20]) / 2,
               "number effect": (X[10, 20] + X[20, 20] - X[10, 10] - X[20, 10]) / 2,
               "out-of-order numbers": (X[10, 20] + X[20, 10] - X[10, 10] - X[20, 20]) / 2}
        for e, v in eff.items():
            lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5])
            print(f"   {e}: {v.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]")
            summary[f"{name[:-6]} | {title} | {e}"] = [round(float(x), 2) for x in (v.mean(), lo, hi)]
json.dump(summary, open(os.path.join(swap_dir, "..", f"summary_labels__{mode}.json"), "w"), indent=1)
