"""CPU-only rescoring of every saved model output (round 2, top-3, random distractors). Standard library only.

Usage (from the project root):
  python3 -I files/rescore_all.py --legacy   # regression gate only: OLD scoring (both bugs) must reproduce the saved summaries
  python3 -I files/rescore_all.py            # gate first, then FIXED scoring -> results_2026-12-31_rescored/tables.{md,json}

Fixed vs legacy scoring (the only differences):
  1. main score: a citation written at the end of a line ("Paris. Document: [5]", "Paris (Document [5])",
     "... Document: [1], [2], [3], [17]") is parsed as the citation (DOC_ANY accepts "Document: [N]"; the first number
     counts) and the whole trailing citation field is removed from the parsed answer, also in the next-line and
     first-non-citation-line fallbacks. A prose declaration such as "The document that contains the answer is [5]." is
     NOT a citation (policy) and stays in the answer.
  2. extended score: whole output minus citation lines/fields, by the SAME rule for cite_first, answer_first and cite_top3:
     drop PURE citation lines (CITE_LINE: label + numbers only; prose lines starting with "Document [5] states ..." are
     kept), strip trailing inline citation fields (INLINE_DOC), and remove only the "Answer:" label token(s); text before
     "Answer:" is kept. (Legacy: kept everything after the first "answer\\W*?:\\W*", which dropped the preamble and ate
     symbols such as "₹", and did not strip answer_first at all.) direct: whole output (both modes).
  3. cite_top3 number-only failure: the number must be 1..20 (legacy <= 20 also counted "Answer: 0").
Internal values are unrounded; tables.json stores 4 decimals, tables.md rounds once to 1 decimal.
"""
import argparse, gzip, json, os, random, re, string, sys
from operator import itemgetter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R2 = os.path.join(ROOT, "results_2026-12-29_round2")
T3 = os.path.join(ROOT, "results_2026-12-29_top3")
RD = os.path.join(ROOT, "results_2026-12-30_random")
OUT = os.path.join(ROOT, "results_2026-12-31_rescored")
GOLD = os.path.join(ROOT, "scratch/gold/qa_data/20_total_documents/nq-open-20_total_documents_gold_at_0.jsonl.gz")
ORACLE = os.path.join(ROOT, "scratch/gold/qa_data/nq-open-oracle.jsonl.gz")
P = [1, 5, 10, 15, 20]                       # 1-based gold positions; gold_index in the files is 0-based
C4 = ("direct", "cite_first", "answer_first", "cite_top3")
CITE_CONDS = ("cite_first", "answer_first", "cite_top3")
MODELS = ("1.7B", "4B", "8B", "14B")
SETTINGS = [(m, o) for m in MODELS for o in ("retrieved", "shuffled")] + [("1.7B", "random"), ("4B", "random")]
COMPARISONS = [("cite_first", "direct"), ("cite_top3", "cite_first"), ("cite_top3", "direct"), ("cite_first", "answer_first")]
N_BOOT, BOOT_SEED = 2000, 0

# ---------- the paper's metric (scratch/gold/metrics.py, with stdlib re instead of `regex`) ----------
_PUNC = set(string.punctuation)
_ART = re.compile(r"\b(a|an|the)\b")
def normalize_answer(s):
    return " ".join(_ART.sub(" ", "".join(ch for ch in s.lower() if ch not in _PUNC)).split())
def best_subspan_em(pred, golds):
    p = normalize_answer(pred)
    return float(any(normalize_answer(g) in p for g in golds))

# ---------- parser: copy of files/lim_experiment.py section 7; legacy=True is the code before the fix ----------
THINK = re.compile(r"<think>.*?</think>", re.S)
ANS_LINE = re.compile(r"^\W*answer\W*:\s*(.*)$", re.I)
DOC_LINE = re.compile(r"^\W*document\W*:?\s*\[?\s*(\d+)", re.I)
DOC_ANY_OLD = re.compile(r"document\s*\[?\s*(\d+)\s*\]?", re.I)
DOC_ANY = re.compile(r"document\s*:?\s*\[?\s*(\d+)\s*\]?", re.I)
# Citation field at the END of a line ("Paris. Document: [5]", "Paris (Document [5])", "... Document: [1], [2], [3], [17]"):
# not part of the answer; the whole trailing list is removed. Citation credit: the first cited number counts (DOC_LINE /
# DOC_ANY). Policy: a free-prose declaration without the word "document" right before the number ("The document that
# contains the answer is [5].") is NOT parsed as a citation and stays in the answer text.
INLINE_DOC = re.compile(r"\s*\(?\s*\**\s*documents?\s*\**\s*:?\s*\**\s*\[?\s*\d+\s*\]?(?:\s*(?:,|;|&|and)?\s*\[?\s*\d+\s*\]?)*"
                        r"\s*\**\s*\)?\s*\.?\s*$", re.I)
TOP3_LINE = re.compile(r"^\W*documents?\W*:?\s*(\W*\d.*)$", re.I)
# A PURE citation line: after the "Document(s)" label only numbers, brackets, commas, "and", "&", "*", ".", ":" and spaces
# ("Document: [5]", "**Documents:** [5], [2], [9]"). Prose lines that merely start with "Document [5] states: ..." are kept.
CITE_LINE = re.compile(r"^\W*(?:documents?\W*:?\s*(?:\[?\s*\d+\s*\]?(?:[\s,;:&*.]|and)*)+)+$", re.I)
ANS_LABEL = re.compile(r"(?im)^\W*answer\W*:\s*")

def parse(output, cond, legacy):
    text = THINK.sub("", output).strip()
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if cond not in CITE_CONDS:
        first = lines[0] if lines else ""
        m = ANS_LINE.match(first)
        if m:
            first = m.group(1).strip().strip("*").strip()
            if not first and len(lines) > 1:
                first = lines[1]
        return {"answer": first, "cited": None, "format_ok": bool(lines)}
    if cond == "cite_top3":
        doc = next((i for i, l in enumerate(lines) if TOP3_LINE.match(l)), None)
        nums = [int(x) for x in re.findall(r"\d+", TOP3_LINE.match(lines[doc]).group(1))][:3] if doc is not None else []
        a = parse("\n".join(l for i, l in enumerate(lines) if i != doc), "cite_first", legacy)["answer"]
        ok = len(set(nums)) == 3 and any(ANS_LINE.match(l) for l in lines)
        return {"answer": a, "cited": nums[0] if nums else None, "cited_all": nums, "format_ok": ok}
    answer, cited = None, None
    for i, l in enumerate(lines):
        m = ANS_LINE.match(l)
        if m and answer is None:
            answer = (m.group(1) if legacy else INLINE_DOC.sub("", m.group(1))).strip().strip("*").strip()
            if not answer and i + 1 < len(lines) and not DOC_LINE.match(lines[i + 1]):
                answer = lines[i + 1] if legacy else INLINE_DOC.sub("", lines[i + 1]).strip()
        d = DOC_LINE.match(l)
        if d and cited is None:
            cited = int(d.group(1))
    format_ok = answer is not None and cited is not None
    if cited is None:
        d = (DOC_ANY_OLD if legacy else DOC_ANY).search(text)
        cited = int(d.group(1)) if d else None
    if answer is None:
        rest = [l for l in lines if not DOC_LINE.match(l)]
        answer = (rest[0] if legacy else INLINE_DOC.sub("", rest[0]).strip()) if rest else ""
    return {"answer": answer, "cited": cited, "format_ok": format_ok}

def extended_text(output, cond, legacy):
    if cond not in CITE_CONDS:                       # direct / baselines: the whole output
        return output
    if legacy:                                       # old analyze_random.py / top3_chk*.py rule
        if cond == "answer_first":
            return output
        m = re.search(r"answer\W*?:\W*", output, re.I)
        return output[m.end():] if m else output
    # fixed: whole output minus citation lines/fields minus the "Answer:" label(s); text before "Answer:" is kept
    o = THINK.sub("", output)
    o = "\n".join(INLINE_DOC.sub("", l) for l in o.splitlines() if not CITE_LINE.match(l.strip()))
    return ANS_LABEL.sub("", o)

ONLY_NUM = re.compile(r"^\W*(\d+)\W*$")
def score(output, cond, golds, gold_index, legacy):
    p = parse(output, cond, legacy)
    r = {"main": 100. * best_subspan_em(p["answer"], golds),
         "ext": 100. * best_subspan_em(extended_text(output, cond, legacy), golds)}
    if cond in CITE_CONDS:
        r["cite"] = 100. * (p["cited"] == gold_index + 1)
    if cond == "cite_top3":
        r["top3"] = 100. * (gold_index + 1 in p["cited_all"])
        m = ONLY_NUM.match(p["answer"])
        n = int(m.group(1)) if m else None
        # "Answer: 0" is a real numeric answer, not a document number: fixed mode needs 1 <= n <= 20
        r["numfail"] = 100. * bool(m and (n <= 20 if legacy else 1 <= n <= 20) and not r["main"])
        # stricter: the number is also one of the (up to) 3 cited document numbers
        r["numfail_cited"] = 100. * bool(m and 1 <= n <= 20 and n in p["cited_all"] and not r["main"])
    return r

# ---------- data ----------
def load_gz(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]

def read_rows(paths):
    rows = {}
    for p in paths:
        with open(p) as f:
            for l in f:
                r = json.loads(l)
                rows[r["key"]] = r                   # the pipeline keeps the LAST row per key
    return list(rows.values())

def setting_paths(m, o):
    f = f"Qwen3-{m}__20docs-{o}__main.jsonl"
    if o == "random":
        return [os.path.join(RD, f)]
    return [os.path.join(R2, "results", f), os.path.join(T3, f)]

def score_setting(rows, golds, legacy):
    """-> {cond: {qid: [score dict per position]}}, baselines {cond: {qid: score dict}}"""
    S, B = {c: {} for c in C4}, {"closedbook": {}, "oracle": {}}
    for r in rows:
        c, q = r["cond"], r["qid"]
        if c in B:
            B[c][q] = score(r["output"], c, golds[q], 0, legacy)
        else:
            S[c].setdefault(q, [None] * len(P))[P.index(r["gold_index"] + 1)] = score(r["output"], c, golds[q], r["gold_index"], legacy)
    return S, B

def mean(v):
    return sum(v) / len(v)

def percentile(sorted_v, pct):                      # numpy's default (linear interpolation)
    k = (len(sorted_v) - 1) * pct / 100.
    lo = int(k); hi = min(lo + 1, len(sorted_v) - 1)
    return sorted_v[lo] + (sorted_v[hi] - sorted_v[lo]) * (k - lo)

_IDX = {}
def boot_ci(v):
    n = len(v)
    if n not in _IDX:
        rng = random.Random(BOOT_SEED)
        _IDX[n] = [itemgetter(*[rng.randrange(n) for _ in range(n)]) for _ in range(N_BOOT)]
    b = sorted(sum(g(v)) / n for g in _IDX[n])
    return [mean(v), percentile(b, 2.5), percentile(b, 97.5)]

# ---------- tables for one scoring mode ----------
def analyse(legacy, golds, clean_flag, want_ci):
    T = {}
    for m, o in SETTINGS:
        st = f"{m}|{o}"
        S, B = score_setting(read_rows(setting_paths(m, o)), golds, legacy)
        Q = sorted(S["direct"])
        for c in C4:
            assert sorted(S[c]) == Q and all(None not in S[c][q] for q in Q), f"{st} {c}: missing cells"
        assert len(Q) == 1000 and sorted(B["oracle"]) == Q and sorted(B["closedbook"]) == Q, st
        col = lambda c, k, qs=Q: [[S[c][q][i][k] for q in qs] for i in range(len(P))]
        t = {"n": len(Q), "acc": {}, "baseline": {}, "citation": {}, "cf_given_cite": {}, "top3_numfail": {}, "top3_numfail_cited": {}, "diff": {}, "clean": {}}
        for sc in ("main", "ext"):
            for c in C4:
                v = [mean(x) for x in col(c, sc)]
                t["acc"][f"{c}|{sc}"] = {**{str(p): x for p, x in zip(P, v)}, "mean": mean(v)}
        for b in ("closedbook", "oracle"):
            t["baseline"][b] = mean([B[b][q]["main"] for q in Q])
        for c in CITE_CONDS:
            t["citation"][f"{c}|first"] = {str(p): mean(x) for p, x in zip(P, col(c, "cite"))}
        t["citation"]["cite_top3|gold_in_top3"] = {str(p): mean(x) for p, x in zip(P, col("cite_top3", "top3"))}
        for sc in ("main", "ext"):
            for where, pos in (("20", [4]), ("pooled", range(len(P)))):
                cells = [S["cite_first"][q][i] for q in Q for i in pos]
                ok = [x[sc] for x in cells if x["cite"]]; bad = [x[sc] for x in cells if not x["cite"]]
                wrong = [x for x in cells if not x[sc]]
                t["cf_given_cite"][f"{where}|{sc}"] = {
                    "n_cite_right": len(ok), "n_correct_given_cite_right": int(sum(ok) / 100), "acc_given_cite_right": mean(ok) if ok else None,
                    "n_cite_wrong": len(bad), "n_correct_given_cite_wrong": int(sum(bad) / 100), "acc_given_cite_wrong": mean(bad) if bad else None,
                    "n_answer_wrong": len(wrong), "n_wrong_answers_with_wrong_cite": sum(not x["cite"] for x in wrong), "share_wrong_answers_with_wrong_cite": (100. * sum(not x["cite"] for x in wrong) / len(wrong)) if wrong else None}
        t["top3_numfail"] = {str(p): mean(x) for p, x in zip(P, col("cite_top3", "numfail"))}
        t["top3_numfail_cited"] = {str(p): mean(x) for p, x in zip(P, col("cite_top3", "numfail_cited"))}
        for sub, qs in (("all", Q), ("clean", [q for q in Q if clean_flag[q]])):
            for sc in ("main", "ext"):
                per = {c: col(c, sc, qs) for c in C4}
                avg = {c: [mean(x) for x in zip(*per[c])] for c in C4}      # per question, 5-position mean
                if sub == "clean":
                    t["clean"]["n"] = len(qs)
                    for c in C4:
                        t["clean"][f"{c}|{sc}"] = {**{str(p): mean(x) for p, x in zip(P, per[c])}, "mean": mean(avg[c])}
                for a, b in COMPARISONS:
                    targets = [("mean", [x - y for x, y in zip(avg[a], avg[b])])]
                    targets += [(str(p), [x - y for x, y in zip(per[a][i], per[b][i])]) for i, p in enumerate(P)
                                if sub == "all" or p == 20]
                    for pos, d in targets:
                        key = f"{sub}|{a}-{b}|{pos}|{sc}"
                        t["diff"][key] = boot_ci(d) if want_ci else [mean(d)]
        T[st] = t
    return T

# ---------- regression gate (legacy scoring vs saved summaries) ----------
def gate(L):
    rows = []
    def chk(label, got, exp):
        rows.append((label, got, exp, abs(got - exp) < 0.05 + 1e-9))
    summ = json.load(open(os.path.join(R2, "summary__main.json")))
    fig = json.load(open(os.path.join(T3, "figdata.json")))
    for m, o in SETTINGS:
        if o == "random":
            continue
        s, t = summ[f"Qwen3-{m} | 20 docs, {o}"], L[f"{m}|{o}"]
        for c in ("direct", "cite_first", "answer_first"):
            for p in P:
                chk(f"{m}|{o} | {c} | pos {p} | main acc (summary)", t["acc"][f"{c}|main"][str(p)], 100 * s["acc"][f"{c}@{p}"]["acc"])
        for b in ("closedbook", "oracle"):
            chk(f"{m}|{o} | {b} | - | main acc (summary)", t["baseline"][b], 100 * s["acc"][b]["acc"])
        for k, v in s["citation"].items():
            c, p = k.split("@")
            chk(f"{m}|{o} | {c} | pos {p} | citation acc (summary)", t["citation"][f"{c}|first"][p], 100 * v)
        for p, v in zip(P, fig[f"{m}|{o}"]["line"]["cite_top3"]):
            chk(f"{m}|{o} | cite_top3 | pos {p} | main acc (figdata)", t["acc"]["cite_top3|main"][str(p)], v)
        for c in C4:                         # extra: legacy extended ("whole") values
            for p, v in zip(P, fig[f"{m}|{o}"]["whole"][c]):
                chk(f"{m}|{o} | {c} | pos {p} | ext acc (figdata)", t["acc"][f"{c}|ext"][str(p)], v)
    # extra: random-distractor analysis (both scores, citation rates rounded to 1 point there)
    txt = open(os.path.join(RD, "analysis_main.txt")).read()
    for m in ("1.7B", "4B"):
        blk = txt.split(f"######## {m}, random distractors")[1].split("########")[0]
        for tag, sc in (("[first line]", "main"), ("[whole answer]", "ext")):
            part = blk.split(tag)[1]
            for c in C4:
                vals = [float(x) for x in re.search(rf"^  {c}\s+(.*?)\|", part, re.M).group(1).split()]
                for p, v in zip(P, vals):
                    chk(f"{m}|random | {c} | pos {p} | {sc} acc (analysis_main.txt)", L[f"{m}|random"]["acc"][f"{c}|{sc}"][str(p)], v)
        for c in CITE_CONDS:
            ln = re.search(rf"^gold cited %, {c}\s+retrieved (.*?)\| random (.*)$", blk, re.M)
            key = "cite_top3|gold_in_top3" if c == "cite_top3" else f"{c}|first"
            for o, grp in (("retrieved", 1), ("random", 2)):
                for p, v in zip(P, ln.group(grp).split()):
                    got = L[f"{m}|{o}"]["citation"][key][str(p)]
                    rows.append((f"{m}|{o} | {c} | pos {p} | citation % (analysis_main.txt, integer)", got, float(v), round(got) == float(v) or abs(got - float(v)) <= 0.5))
    bad = [r for r in rows if not r[3]]
    groups = {}
    for lab, _, _, ok in rows:
        g = lab.split(" | ")[-1]
        groups.setdefault(g, [0, 0]); groups[g][0] += ok; groups[g][1] += 1
    print("REGRESSION GATE (legacy scoring vs saved results)")
    print(f"{'check':60s} {'pass':>6s} {'total':>6s}")
    for g, (k, n) in groups.items():
        print(f"{g:60s} {k:6d} {n:6d}")
    print(f"{'ALL':60s} {len(rows) - len(bad):6d} {len(rows):6d}  -> {'PASS' if not bad else 'FAIL'}")
    for lab, got, exp, _ in bad:
        print(f"  MISMATCH {lab}: got {got:.2f}, expected {exp:.2f}")
    return not bad, len(rows)

# ---------- output ----------
def flat(T):
    """{label: value} for every point estimate, used for the changes-vs-legacy section."""
    out = {}
    for st, t in T.items():
        for k, v in t["acc"].items():
            c, sc = k.split("|")
            for p, x in v.items():
                out[f"{st} | {c} | pos {p} | {sc} acc"] = x
        for b, x in t["baseline"].items():
            out[f"{st} | {b} | - | main acc"] = x
        for k, v in t["citation"].items():
            for p, x in v.items():
                out[f"{st} | {k} | pos {p} | citation"] = x
        for k, v in t["cf_given_cite"].items():
            w, sc = k.split("|")
            for kk, x in v.items():
                if x is not None:
                    out[f"{st} | cite_first | pos {w} | {sc} {kk}"] = x
        for p, x in t["top3_numfail"].items():
            out[f"{st} | cite_top3 | pos {p} | number-only format failure %"] = x
        for p, x in t.get("top3_numfail_cited", {}).items():
            out[f"{st} | cite_top3 | pos {p} | number-only failure, number among cited %"] = x
        for k, v in t["clean"].items():
            if k != "n":
                c, sc = k.split("|")
                for p, x in v.items():
                    out[f"{st} (clean) | {c} | pos {p} | {sc} acc"] = x
        for k, v in t["diff"].items():
            sub, cmp_, pos, sc = k.split("|")
            out[f"{st}{' (clean)' if sub == 'clean' else ''} | {cmp_} | pos {pos} | {sc} diff"] = v[0]
    return out

def fmt_ci(v):
    star = "*" if len(v) == 3 and (v[1] > 0 or v[2] < 0) else ""
    return f"{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]{star}"

def round_floats(x, nd=4):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: round_floats(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [round_floats(v, nd) for v in x]
    return x

def write_md(T, Lflat, Fflat, path, n_gate):
    W = []
    w = W.append
    sname = lambda st: f"Qwen3-{st.split('|')[0]}, {st.split('|')[1]} distractors"
    scn = {"main": "main score (parsed answer field, paper rule)", "ext": "extended score (whole output minus citation lines/fields)"}
    w("# Corrected rescoring of all saved outputs (2026-12-31)\n")
    w("Produced by `python3 -I files/rescore_all.py` (CPU only, standard library). All numbers are accuracy in percent over "
      "1,000 main-sample questions unless stated. Positions are 1-based positions of the gold document among 20.\n")
    w("Scoring fixes vs the earlier summaries: (1) a citation field at the end of a line (\"... Document: [N]\", "
      "\"(Document [N])\", or a trailing list \"... Document: [1], [2], [3]\") is parsed as the citation (the first number "
      "counts) and removed from the answer, also in the parser's fallback branches; (2) the extended score is the whole "
      "output minus citation lines/fields, by one rule for all citation conditions: drop only PURE citation lines "
      "(\"Document: [5]\", \"Documents: [5], [9], [10]\"; prose lines that start with \"Document [5] states ...\" are kept), "
      "strip trailing inline citation fields, and remove only the `Answer:` label (text before it is kept; symbols such as ₹ "
      "are kept); (3) cite_top3 number-only failures count only numbers 1–20. "
      "direct and the baselines are unaffected (their extended score is still the whole output). "
      "Citation policy: a free-prose declaration without the word \"Document\" right before the number (\"The document "
      "that contains the answer is [5].\") is NOT counted as a citation and stays in the answer text. "
      f"Values are computed at full precision and rounded once for display (1 decimal). "
      f"The regression gate (legacy mode checks {n_gate} selected summary cells against the saved results) passed "
      "before these tables were written.\n")
    w("Bootstrap: paired over questions, 2,000 resamples, seed 0, percentile 95% CI; `*` = CI excludes 0. No multiple-comparison correction.\n")
    w("## 1. Headline: 5-position mean accuracy\n")
    for o in ("retrieved", "shuffled", "random"):
        for sc in ("main", "ext"):
            w(f"### {o} distractors, {scn[sc]}\n")
            w("| setting | direct | cite_first | answer_first | cite_top3 | closed-book (main) | oracle (main) |")
            w("|---|---|---|---|---|---|---|")
            for st, t in T.items():
                if st.endswith(o):
                    w(f"| {sname(st)} | " + " | ".join(f"{t['acc'][f'{c}|{sc}']['mean']:.1f}" for c in C4)
                      + f" | {t['baseline']['closedbook']:.1f} | {t['baseline']['oracle']:.1f} |")
            w("")
    for st, t in T.items():
        w(f"## {sname(st)} (n = {t['n']})\n")
        w("### Accuracy by gold position\n")
        w("| condition | score | " + " | ".join(f"pos {p}" for p in P) + " | mean |")
        w("|---|---|" + "---|" * (len(P) + 1))
        for sc in ("main", "ext"):
            for c in C4:
                v = t["acc"][f"{c}|{sc}"]
                w(f"| {c} | {sc} | " + " | ".join(f"{v[str(p)]:.1f}" for p in P) + f" | {v['mean']:.1f} |")
        w(f"\nBaselines (main score): closed-book {t['baseline']['closedbook']:.1f}, oracle {t['baseline']['oracle']:.1f}.\n")
        w("### Citation accuracy by gold position (% of outputs whose citation is the gold document)\n")
        w("| condition | measure | " + " | ".join(f"pos {p}" for p in P) + " |")
        w("|---|---|" + "---|" * len(P))
        for k, v in t["citation"].items():
            c, meas = k.split("|")
            w(f"| {c} | {'first cited number' if meas == 'first' else 'gold among the 3 cited'} | " + " | ".join(f"{v[str(p)]:.1f}" for p in P) + " |")
        w("\n### cite_first: answer accuracy given citation right / wrong\n")
        w("| positions | score | cite right: correct/n (rate) | cite wrong: correct/n (rate) | wrong answers with wrong citation |")
        w("|---|---|---|---|---|")
        for k, v in t["cf_given_cite"].items():
            where, sc = k.split("|")
            r = lambda x: "–" if x is None else f"{x:.1f}%"
            w(f"| {'pos 20' if where == '20' else 'pooled (all 5)'} | {sc} | {v['n_correct_given_cite_right']}/{v['n_cite_right']} ({r(v['acc_given_cite_right'])}) | "
              f"{v['n_correct_given_cite_wrong']}/{v['n_cite_wrong']} ({r(v['acc_given_cite_wrong'])}) | "
              f"{v['n_wrong_answers_with_wrong_cite']}/{v['n_answer_wrong']} ({r(v['share_wrong_answers_with_wrong_cite'])}) |")
        w("\n### cite_top3 format failures: answer is only a number and does not match a gold answer (% of outputs)\n")
        w("| definition | " + " | ".join(f"pos {p}" for p in P) + " |")
        w("|---|" + "---|" * len(P))
        w("| number 1–20 | " + " | ".join(f"{t['top3_numfail'][str(p)]:.1f}" for p in P) + " |")
        w("| number 1–20 and among the 3 cited documents | " + " | ".join(f"{t['top3_numfail_cited'][str(p)]:.1f}" for p in P) + " |\n")
        w("### Paired differences, points, mean [95% CI] (all questions)\n")
        w("| comparison | score | " + " | ".join(f"pos {p}" for p in P) + " | 5-pos mean |")
        w("|---|---|" + "---|" * (len(P) + 1))
        for sc in ("main", "ext"):
            for a, b in COMPARISONS:
                w(f"| {a} − {b} | {sc} | " + " | ".join(fmt_ci(t["diff"][f"all|{a}-{b}|{x}|{sc}"]) for x in [str(p) for p in P] + ["mean"]) + " |")
        cl = t["clean"]
        w(f"\n### Clean subset (no retrieved distractor's title+text contains a gold answer; n = {cl['n']})\n")
        if st.endswith("random"):
            w("(Subset defined by the RETRIEVED distractors, for comparability; the random distractors contain no whole-token "
              "gold answer by construction (31/1000 questions still have a substring match under the scoring rule).)\n")
        w("| condition | score | " + " | ".join(f"pos {p}" for p in P) + " | mean |")
        w("|---|---|" + "---|" * (len(P) + 1))
        for sc in ("main", "ext"):
            for c in C4:
                v = cl[f"{c}|{sc}"]
                w(f"| {c} | {sc} | " + " | ".join(f"{v[str(p)]:.1f}" for p in P) + f" | {v['mean']:.1f} |")
        w("\n| comparison (clean) | score | pos 20 | 5-pos mean |")
        w("|---|---|---|---|")
        for sc in ("main", "ext"):
            for a, b in COMPARISONS:
                w(f"| {a} − {b} | {sc} | {fmt_ci(t['diff'][f'clean|{a}-{b}|20|{sc}'])} | {fmt_ci(t['diff'][f'clean|{a}-{b}|mean|{sc}'])} |")
        w("")
    is_count = lambda k: k.rsplit(" ", 1)[-1].startswith("n_")
    lab = lambda k: k.replace(" | ", " · ").replace("|", " ")      # keep the markdown table intact
    w("## Changes vs legacy scoring\n")
    w("Label = setting · condition · position · measure. Legacy = scoring before the fixes (reproduces the saved summaries).\n")
    w("### Percentages and percentage-point differences (every cell whose 1-decimal display changes or that moved by ≥ 0.1 point)\n")
    w("| cell | legacy | fixed | change |")
    w("|---|---|---|---|")
    n = 0
    for k in Fflat:
        if is_count(k) or k not in Lflat:
            continue
        a, b = Lflat[k], Fflat[k]
        if f"{a:.1f}" != f"{b:.1f}" or abs(b - a) >= 0.1 - 1e-9:
            w(f"| {lab(k)} | {a:.2f} | {b:.2f} | {b - a:+.2f} |"); n += 1
    w(f"\n{n} percentage cells changed.\n")
    w("Note: 1.7B random · cite_first · pos 5 (qid 1438): the output is \"Document: [5]\\nAnswer: Document: [5]\\nAnswer: Thomas "
      "Jefferson ...\"; stripping \"Document: [5]\" from the first Answer line leaves it empty, so the parser's next-line "
      "fallback takes the following line, which contains the gold answer.\n")
    w("### Counts (cite_first, number of outputs) that changed\n")
    w("| cell | legacy | fixed | change |")
    w("|---|---|---|---|")
    nc = 0
    for k in Fflat:
        if is_count(k) and Lflat.get(k) != Fflat[k]:
            a, b = Lflat[k], Fflat[k]
            w(f"| {lab(k)} | {a} | {b} | {b - a:+d} |"); nc += 1
    w(f"\n{nc} counts changed.")
    open(path, "w").write("\n".join(W) + "\n")
    return n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy", action="store_true", help="old scoring (both bugs); run the regression gate only")
    args = ap.parse_args()
    ref = load_gz(GOLD)
    assert len(ref) == 2655 and len(load_gz(ORACLE)) == 2655
    golds = [[a for a in d["answers"] if normalize_answer(a)] for d in ref]
    assert all(golds)
    clean = [not any(best_subspan_em(c["title"] + " " + c["text"], golds[q]) for c in d["ctxs"] if not c["isgold"]) for q, d in enumerate(ref)]
    L = analyse(True, golds, clean, want_ci=False)
    ok, n_gate = gate(L)
    if not ok:
        sys.exit(1)
    if args.legacy:
        return
    F = analyse(False, golds, clean, want_ci=True)
    viol = [(st, k, p) for st, t in F.items() for c in C4 for p in [str(x) for x in P] + ["mean"]
            for k in [c] if t["acc"][f"{c}|ext"][p] < t["acc"][f"{c}|main"][p]]
    print("cells with extended < main (fixed):", viol or "none")
    os.makedirs(OUT, exist_ok=True)
    json.dump(round_floats({"legacy": L, "fixed": F, "notes": __doc__}), open(os.path.join(OUT, "tables.json"), "w"), indent=1, ensure_ascii=False)
    n = write_md(F, flat(L), flat(F), os.path.join(OUT, "tables.md"), n_gate)
    print(f"wrote {OUT}/tables.md and tables.json; {n} percentage cells changed vs legacy")
    for o in ("retrieved",):
        for sc in ("main", "ext"):
            print(f"\n5-position mean accuracy, {o}, {sc} score")
            print(f"{'setting':16s}" + "".join(f"{c:>14s}" for c in C4))
            for st, t in F.items():
                if st.endswith(o):
                    print(f"{st:16s}" + "".join(f"{t['acc'][f'{c}|{sc}']['mean']:14.1f}" for c in C4))

if __name__ == "__main__":
    main()
