"""Populate the Excel template in Colab and import reviewed questions by passage ID."""
import argparse
from pathlib import Path
from textwrap import wrap

from openpyxl import load_workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.workbook.defined_name import DefinedName
from openpyxl.workbook.properties import CalcProperties

from .build_contexts import validate
from .build_questions import ROOT, blank_rows
from .common import read, write

TEMPLATE = Path(__file__).resolve().parents[1] / "configs/annotation_template.xlsx"
FIRST = 7
TYPES = "scientific_name,range,habitat,feeding,anatomy,reproduction,taxonomy,other"
FONT = "Helvetica Neue"


def sources():
    ps = read(ROOT / "passages.jsonl")
    articles = read("data/raw/articles.jsonl")
    if not ps or len({p["passage_id"] for p in ps}) != len(ps):
        raise ValueError("Missing or duplicate passage IDs")
    return ps, {r["gold_passage_id"]: r for r in blank_rows(articles, ps)}


def dropdown(ws, column, last, source):
    rule = DataValidation(type="list", formula1=source, allow_blank=True,
                          showErrorMessage=True, error="Choose a value from the list.")
    ws.add_data_validation(rule)
    rule.add(f"{column}{FIRST}:{column}{last}")


def create(path):
    if path.exists():
        raise FileExistsError(f"Choose a new path to protect existing annotations: {path}")
    ps, refs = sources()
    wb = load_workbook(TEMPLATE)
    q, p = wb["Questions"], wb["Passages"]
    last = FIRST + len(ps) - 1
    wb.calculation = CalcProperties(calcMode="autoNoTable", iterate=True, iterateCount=100,
                                    iterateDelta=0.001, fullCalcOnLoad=True)
    for sheet, end in [(p, "H"), (q, "K")]:
        sheet.freeze_panes = "C7"
        sheet.auto_filter.ref = f"B6:{end}{last}"
        sheet.sheet_view.showGridLines = False
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
        sheet.page_setup.orientation = "landscape"
        sheet.page_setup.fitToWidth = 1
        sheet.page_setup.fitToHeight = 0
        sheet.print_title_rows = "1:6"
        margin = sheet.page_margins
        margin.left = margin.right = margin.top = margin.bottom = .25
    wb.defined_names.add(DefinedName("PassageIDs", attr_text=f"'Passages'!$B$7:$B${last}"))
    dropdown(q, "B", last, "PassageIDs")
    dropdown(q, "G", last, f'"{TYPES}"')
    dropdown(q, "J", last, '"FALSE,TRUE"')
    q.conditional_formatting.add(f"J7:J{last}", FormulaRule(
        formula=['AND(UPPER(J7&"")="TRUE",OR(B7="",D7="",E7="",F7="",G7="",I7=""))'],
        fill=PatternFill("solid", fgColor="FFD7CC")))
    for i, item in enumerate(ps, FIRST):
        pid = item["passage_id"]
        url = refs[pid]["source_url"]
        values = [pid, item["article_id"].replace("_", " "), item["text"], item["taxon_group"],
                  item["section"], item["token_count"], url.partition("oldid=")[2]]
        for j, value in enumerate(values, 2):
            cell = p.cell(i, j, value)
            if isinstance(value, str):
                cell.data_type = "s"
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            cell.font = Font(name=FONT, size=10, color="233B50")
            if i % 2:
                cell.fill = PatternFill("solid", fgColor="EDF4F7")
        p[f"H{i}"].hyperlink = url
        p[f"H{i}"].font = Font(name=FONT, size=10, color="15599B", underline="single")
        lines = sum(max(1, len(wrap(line, 88))) for line in item["text"].splitlines())
        p.row_dimensions[i].height = max(55, 15 * (lines + 1))
        q.row_dimensions[i].height = 210
        for j in range(2, 12):
            cell = q.cell(i, j)
            linked = j == 3
            cell.font = Font(name=FONT, size=10, color="14633E" if linked else "164E92")
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            cell.fill = PatternFill("solid", fgColor="EDF4F7" if linked else ("FFF2C9" if i % 2 else "FFF8E4"))
            if not linked:
                cell.number_format = "@"
        q[f"C{i}"] = (f'=IF(B{i}="","",INDEX(Passages!$D$7:$D${last},'
                      f'MATCH(B{i},PassageIDs,0)))')
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    print(f"{len(ps)} passages. Add questions to {path}.")


def import_sheet(path):
    ps, refs = sources()
    lookup = {p["passage_id"]: p for p in ps}
    wb = load_workbook(path, read_only=True)
    rows, seen = [], set()
    try:
        for name, end in [("Passages", 8), ("Questions", 11)]:
            if name not in wb.sheetnames:
                raise ValueError(f"Missing sheet: {name}")
            header = next(wb[name].iter_rows(min_row=6, max_row=6, min_col=2, max_col=end, values_only=True))
            expected = (("Passage ID", "Article", "Passage text", "Taxonomic group", "Section", "Tokens", "Wikipedia revision")
                        if name == "Passages" else ("Passage ID", "Selected passage", "Question", "Gold answer",
                        "Evidence quote", "Question type", "Other accepted answers", "Reviewer", "Human verified", "Notes"))
            if header != expected:
                raise ValueError(f"Restore the original headers and column order in {name}")
        inventory = set()
        for pid, _, text in wb["Passages"].iter_rows(min_row=FIRST, min_col=2, max_col=4, values_only=True):
            if pid is None and text is None:
                continue
            if pid in inventory or pid not in lookup or text != lookup[pid]["text"]:
                raise ValueError(f"Wrong snapshot or edited passage: {pid}")
            inventory.add(pid)
        if inventory != set(lookup):
            raise ValueError("The workbook and the ZIP have different passages")
        for i, cells in enumerate(wb["Questions"].iter_rows(min_row=FIRST, min_col=2, max_col=11), FIRST):
            # The calculated display in C may have no cached value in an uploaded XLSX.
            inputs = [cells[0], *cells[2:]]
            if any(c.data_type in ("f", "e") for c in inputs):
                raise ValueError(f"Questions row {i}: use plain values in input cells")
            pid, question, gold, quote, kind, aliases, reviewer, verified, notes = [
                "" if c.value is None else str(c.value).strip() for c in inputs]
            flag = verified.lower()
            if not any([pid, question, gold, quote, kind, aliases, reviewer, notes]) and flag in ("", "false"):
                continue
            if pid not in refs or pid in seen:
                raise ValueError(f"Questions row {i}: unknown or repeated passage ID {pid!r}")
            if not all([question, gold, quote, kind]) or flag not in ("", "false", "true"):
                raise ValueError(f"Questions row {i}: check question, gold answer, quote, type and review status")
            if quote not in lookup[pid]["text"]:
                raise ValueError(f"Questions row {i}: copy the exact quote from the passage")
            if flag == "true" and not reviewer:
                raise ValueError(f"Questions row {i}: verified questions require a reviewer")
            answers = list(dict.fromkeys([gold] + [s.strip() for s in aliases.split("|") if s.strip()]))
            row = dict(refs[pid], question=question, gold_answer=gold, accepted_answers=answers,
                       question_type=kind, evidence_quote=quote, reviewer=reviewer,
                       human_verified=flag == "true", notes=notes)
            del row["passage"]
            rows.append(row)
            seen.add(pid)
    finally:
        wb.close()
    if not rows:
        raise ValueError("No annotations found. Fill at least one row in Questions.")
    validate(rows, lookup)
    write(ROOT / "questions.jsonl", rows)
    print(len(rows), "questions,", sum(q["human_verified"] for q in rows), "reviewed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["create", "import"])
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    (create if args.action == "create" else import_sheet)(args.path)
