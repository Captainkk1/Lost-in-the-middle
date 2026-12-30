# Figures from the final rescored tables (results_2026-12-31_rescored/tables.json, "fixed" scoring).
# Run from the repository folder: python3 figures/make_figures_v2.py   (needs matplotlib; reads results/tables.json)
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

H = os.path.dirname(os.path.abspath(__file__))
T = json.load(open(os.path.join(H, "..", "results", "tables.json")))["fixed"]
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": "#bbbbbb",
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": "#191919",
                     "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
M = ("1.7B", "4B", "8B", "14B"); X = [1, 5, 10, 15, 20]
COND = {"direct": ("#257de0", "o", "Direct"), "cite_first": ("#f47230", "s", "Cite first"),
        "answer_first": ("#00b894", "^", "Answer, then cite"), "cite_top3": ("#f2a600", "D", "Cite top 3")}
INK2 = "#666666"; GRID = "#ececec"

def wilson(p, n=1000, z=1.959964):
    p = p / 100; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return 100 * (c - h), 100 * (c + h)

def style(a):
    a.grid(axis="y", color=GRID, lw=1); a.set_axisbelow(True); a.set_xticks(X)

# ---------- Fig 1: accuracy by gold position, retrieved distractors, main score ----------
fig, ax = plt.subplots(1, 4, figsize=(13, 3.9), sharey=True)
for a, m in zip(ax, M):
    t = T[f"{m}|retrieved"]; style(a)
    for k, (c, (col, mk, lab)) in enumerate(COND.items()):
        v = t["acc"][f"{c}|main"]; dx = (k - 1.5) * 0.35
        xs = [p + dx for p in X]; ys = [v[str(p)] for p in X]
        for x, y in zip(xs, ys):
            lo, hi = wilson(y); a.plot([x, x], [lo, hi], color=col, lw=1.4, alpha=0.8, solid_capstyle="round")
        a.plot(xs, ys, color=col, marker=mk, lw=2, ms=6.5, mec="white", mew=1)
    a.set_title(f"Qwen3-{m}", fontsize=11, fontweight="bold")
    b = t["baseline"]
    a.text(0.02, 0.03, f"closed-book {b['closedbook']:.1f} · oracle {b['oracle']:.1f}",
           transform=a.transAxes, fontsize=8, color=INK2)
    a.set_xlabel("Position of the gold document (of 20)")
ax[0].set_ylabel("Accuracy (%)"); ax[0].set_ylim(30, 82)
h = [Line2D([], [], color=c, marker=k, lw=2, ms=7, mec="white", label=l) for c, k, l in COND.values()]
fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, 1.01))
fig.tight_layout(rect=(0, 0, 1, .84))
fig.text(.5, .875, "Accuracy by gold-document position, with 95% Wilson CI (retrieved distractors, n = 1,000 per point; points offset horizontally for legibility)", ha="center", fontsize=10, color=INK2); fig.savefig(f"{H}/fig1_accuracy_by_position.png", dpi=200); plt.close(fig)

# ---------- Fig 2: difference from Direct, with paired-bootstrap 95% CI ----------
fig, ax = plt.subplots(1, 4, figsize=(13, 3.9), sharey=True)
for a, m in zip(ax, M):
    t = T[f"{m}|retrieved"]; style(a); a.axhline(0, color=INK2, lw=1.2, ls=(0, (6, 4)))
    for c, off in (("cite_first", -0.5), ("cite_top3", 0.5)):
        col, mk, _ = COND[c]
        for p in X:
            v, lo, hi = t["diff"][f"all|{c}-direct|{p}|main"]
            a.plot([p + off] * 2, [lo, hi], color=col, lw=2, solid_capstyle="round")
            a.plot(p + off, v, color=col, marker=mk, ms=7, mec="white", mew=1)
    v = t["diff"]["all|cite_first-direct|20|main"][0]
    a.annotate(f"{v:+.1f}", (20 - 0.5, v), xytext=(-30, -4), textcoords="offset points", fontsize=9, color="#191919")
    a.set_title(f"Qwen3-{m}", fontsize=11, fontweight="bold"); a.set_xlabel("Position of the gold document (of 20)")
ax[0].set_ylabel("Difference from Direct\n(percentage points)")
h = [Line2D([], [], color=COND[c][0], marker=COND[c][1], lw=2, ms=7, mec="white", label=COND[c][2] + " − Direct")
     for c in ("cite_first", "cite_top3")]
fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, 1.01))
fig.tight_layout(rect=(0, 0, 1, .84))
fig.text(.5, .875, "Paired difference with 95% bootstrap CI (retrieved distractors, main score)", ha="center", fontsize=10, color=INK2); fig.savefig(f"{H}/fig2_difference_from_direct.png", dpi=200); plt.close(fig)

# ---------- Fig 3: control with random (unrelated) distractors, 1.7B and 4B ----------
DIS = {"retrieved": ("#257de0", "o", "Similar distractors (retrieved)"), "random": ("#ec4647", "s", "Unrelated distractors (random)")}
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.15]})
for a, m in zip(ax[:2], ("1.7B", "4B")):
    style(a)
    for o, (col, mk, _) in DIS.items():
        v = T[f"{m}|{o}"]["citation"]["cite_first|first"]
        a.plot(X, [v[str(p)] for p in X], color=col, marker=mk, lw=2, ms=7, mec="white", mew=1)
        a.annotate(f"{v['20']:.1f}%", (20, v["20"]), xytext=(6, -3), textcoords="offset points", fontsize=9)
    a.set_ylim(0, 105); a.set_xlim(0, 23.5); a.set_title(f"Qwen3-{m}: citation accuracy (Cite first)", fontsize=11, fontweight="bold")
    a.set_xlabel("Position of the gold document (of 20)")
ax[0].set_ylabel("Cites the gold document (%)")
a = ax[2]; a.axvline(0, color=INK2, lw=1.2, ls=(0, (6, 4))); a.grid(axis="x", color=GRID, lw=1); a.set_axisbelow(True)
ys, labs = [], []
for i, m in enumerate(("1.7B", "4B")):
    for j, o in enumerate(("retrieved", "random")):
        y = -(i * 2.6 + j); col, mk, _ = DIS[o]
        v, lo, hi = T[f"{m}|{o}"]["diff"]["all|cite_first-direct|20|main"]
        a.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round"); a.plot(v, y, color=col, marker=mk, ms=8, mec="white", mew=1)
        a.annotate(f"{v:+.1f} [{lo:+.1f}, {hi:+.1f}]", (v, y), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=1))
        ys.append(y); labs.append(f"{m} · {o}")
a.set_yticks(ys); a.set_yticklabels(labs); a.set_xlim(-24, 8); a.set_ylim(min(ys) - 0.6, max(ys) + 0.8)
a.set_title("Cite first − Direct at position 20", fontsize=11, fontweight="bold"); a.set_xlabel("Percentage points (95% CI)")
h = [Line2D([], [], color=c, marker=k, lw=2, ms=7, mec="white", label=l) for c, k, l in DIS.values()]
fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, 1.01))
fig.tight_layout(rect=(0, 0, 1, .9), w_pad=3); fig.savefig(f"{H}/fig3_random_control.png", dpi=200); plt.close(fig)

# ---------- Fig 4: answer accuracy when the citation is right vs wrong (Cite first, position 20) ----------
RW = {"right": ("#257de0", "Cited the gold document"), "wrong": ("#8c8c8c", "Cited another document")}
fig, a = plt.subplots(figsize=(8, 3.9)); a.grid(axis="y", color=GRID, lw=1); a.set_axisbelow(True)
w = 0.36
for i, m in enumerate(M):
    v = T[f"{m}|retrieved"]["cf_given_cite"]["20|main"]
    for k, (key, (col, _)) in enumerate(RW.items()):
        acc = v[f"acc_given_cite_{key}"]; n = v[f"n_cite_{key}"]; c = v[f"n_correct_given_cite_{key}"]
        x = i + (k - 0.5) * (w + 0.03)
        a.bar(x, acc, width=w, color=col, edgecolor="white", linewidth=2)
        a.text(x, acc + 1.5, f"{acc:.1f}%", ha="center", fontsize=9)
        a.text(x, 3, f"{c}/{n}", ha="center", fontsize=8, color="white", fontweight="bold")
a.set_xticks(range(4)); a.set_xticklabels([f"Qwen3-{m}" for m in M]); a.set_ylim(0, 105)
a.set_ylabel("Answer accuracy (%)")
a.set_title("Cite first, gold at position 20 (retrieved): accuracy by citation", fontsize=11, fontweight="bold")
h = [plt.Rectangle((0, 0), 1, 1, color=c, label=l) for c, l in RW.values()]
a.legend(handles=h, loc="upper left", frameon=False, ncol=2, bbox_to_anchor=(0, -0.1))
fig.tight_layout(); fig.savefig(f"{H}/fig4_accuracy_by_citation.png", dpi=200); plt.close(fig)
print("ok")
