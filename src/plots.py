"""Report available cases and matched comparisons separately."""
import csv
import sys
from pathlib import Path

from .common import read
from .build_contexts import POSITIONS


def summarize(rows, contexts):
    by_id = {r["context_id"]: r for r in rows}
    expected = {c["context_id"] for c in contexts}
    if len(by_id) != len(rows) or not by_id.keys() <= expected:
        raise ValueError("Duplicate or unexpected record")
    conditions = [*POSITIONS, "closed", "oracle"]
    ok = {k: {r["question_id"]: r for r in rows if r["condition"] == k and r["status"] == "ok"}
          for k in conditions}
    paired = set.intersection(*(set(group) for group in ok.values()))
    table = []
    for k, group in ok.items():
        subset = [r for r in rows if r["condition"] == k]
        n = len(group)
        flagged = [r.get("alias_in_nonexact") for r in group.values()]
        table.append(dict(condition=k, n_ok=n, errors=len(subset)-n,
                          alias_in_nonexact=sum(flagged) if None not in flagged else None,
                          pending=sum(c["condition"] == k for c in contexts)-len(subset),
                          invalid_rate=sum(r["invalid"] for r in group.values())/n if n else None,
                          accuracy=sum(r["correct"] for r in group.values())/n if n else None,
                          n_paired=len(paired),
                          paired_accuracy=sum(group[i]["correct"] for i in paired)/len(paired) if paired else None))
    diff = {}
    if paired:
        a, b, c = [row["paired_accuracy"] for row in table[:3]]
        diff = dict(start_minus_middle=a-b, end_minus_middle=c-b, middle_penalty=(a+c)/2-b)
    return table, diff


def report(out):
    import matplotlib.pyplot as plt
    meta = read(out / "manifest.json")[0]
    if meta["mode"] == "preview":
        raise ValueError("Preview has no model outputs")
    rows = [read(f)[0] for f in sorted((out / "records").glob("*.json"))]
    table, diff = summarize(rows, read(out / "contexts.jsonl"))
    with (out / "summary.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        print(row)
    print(diff or "No complete pairs")
    (out / "contrasts.txt").write_text(str(diff), encoding="utf8")
    if diff:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(["Start (1)", "Middle (5)", "End (10)"],
                [r["paired_accuracy"] for r in table[:3]], "o-", color="#06736c")
        ax.set(ylim=(-.02, 1.02), ylabel="Normalized exact match",
               title=f"{meta['mode']} · {meta['config']['model']} · n={table[0]['n_paired']}")
        ax.grid(axis="y", alpha=.25)
        fig.tight_layout()
        fig.savefig(out / "accuracy.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
