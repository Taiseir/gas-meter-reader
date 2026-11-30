"""
excel_report.py - put the readings of a folder of day folders into one Excel workbook.

write_workbook(parent) reads every <parent>/<day>/readings.csv (written by
main.py --by-folder) and writes <parent>/readings.xlsx with:
  Readings  one row per photo: day, time taken, image (link to the photo),
            reading, meter type, note, annotated picture (link, if made), and a
            check note (row shaded) where a reading is higher than the readings
            after it or lower than those before it (a meter only counts up, so
            that one is probably misread). Sorted by time, filters on, header
            frozen.
  By day    per day: photos, readings, too dark, first and last reading, gas
            used during the day (last - first), and since the day before.
  Chart     the readings over time.
The workbook is rebuilt from the CSVs each time, so it always matches them.
Needs openpyxl (requirements.txt).
"""
import csv
import datetime
from pathlib import Path

CSV_NAME = "readings.csv"
ANNOTATED_DIR = "annotated"
WORKBOOK_NAME = "readings.xlsx"


def _load_rows(parent, csv_name=CSV_NAME):
    rows = []
    for folder in sorted(p for p in Path(parent).iterdir() if p.is_dir()):
        path = folder / csv_name
        if not path.exists():
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["_day"] = folder.name
                rows.append(r)
    for r in rows:
        try:
            r["_taken"] = datetime.datetime.strptime(r.get("taken_at", ""), "%Y-%m-%d %H:%M:%S")
        except ValueError:
            r["_taken"] = None
        try:
            r["_reading"] = int(r.get("reading_cubic_feet") or "")
        except ValueError:
            r["_reading"] = None
    rows.sort(key=lambda r: (r["_taken"] or datetime.datetime.max, r["_day"], r.get("photos", "")))
    return rows


def write_workbook(parent, csv_name=CSV_NAME, annotated_dir=ANNOTATED_DIR, name=WORKBOOK_NAME):
    """Build <parent>/<name> from the day folders' CSVs. Returns its path, or None
    if there is nothing to put in it."""
    from openpyxl import Workbook
    from openpyxl.chart import Reference, ScatterChart, Series
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    parent = Path(parent)
    rows = _load_rows(parent, csv_name)
    if not rows:
        return None
    wb = Workbook()
    bold = Font(bold=True, color="FFFFFF")
    head_fill = PatternFill("solid", fgColor="305496")
    link = Font(color="0563C1", underline="single")
    warn = PatternFill("solid", fgColor="FCE4D6")

    def header(ws, names, widths):
        ws.append(names)
        for i, (cell, w) in enumerate(zip(ws[1], widths), 1):
            cell.font, cell.fill = bold, head_fill
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            ws.column_dimensions[get_column_letter(i)].width = w
        ws.freeze_panes = "A2"

    # Readings
    ws = wb.active
    ws.title = "Readings"
    header(ws, ["Day", "Taken at", "Image", "Reading (cubic feet)", "Meter", "Note", "Annotated picture",
                "Check"], [12, 20, 16, 20, 15, 26, 18, 34])
    checks = _checks(rows)
    for k, r in enumerate(rows):
        photo = r.get("photos", "")
        check = checks.get(k, "")
        day = datetime.datetime.strptime(r["_day"], "%Y-%m-%d").date() if _is_day(r["_day"]) else r["_day"]
        ws.append([day, r["_taken"], photo, r["_reading"], r.get("meter", ""), r.get("note", ""), None, check])
        n = ws.max_row
        ws.cell(n, 1).number_format = "yyyy-mm-dd"
        ws.cell(n, 2).number_format = "yyyy-mm-dd hh:mm:ss"
        ws.cell(n, 4).number_format = "#,##0"
        if photo and len(photo.split()) == 1:
            c = ws.cell(n, 3)
            c.hyperlink, c.font = f"{r['_day']}/{photo}", link
            pic = parent / r["_day"] / annotated_dir / (Path(photo).stem + ".jpg")
            if pic.exists():
                c = ws.cell(n, 7, "open")
                c.hyperlink, c.font = f"{r['_day']}/{annotated_dir}/{pic.name}", link
        if check:
            for cell in ws[n]:
                cell.fill = warn
    ws.auto_filter.ref = f"A1:H{ws.max_row}"
    last_row = ws.max_row

    # By day
    days = {}
    for r in rows:
        d = days.setdefault(r["_day"], {"photos": 0, "dark": 0, "vals": []})
        d["photos"] += 1
        d["dark"] += r.get("note") == "too dark to read"
        if r["_reading"] is not None:
            d["vals"].append((r["_taken"], r["_reading"]))
    wd = wb.create_sheet("By day")
    header(wd, ["Day", "Photos", "Readings", "Too dark", "First reading", "First at", "Last reading", "Last at",
                "Used during the day (cubic feet)", "Since the day before (cubic feet)"],
           [12, 9, 10, 10, 15, 20, 15, 20, 18, 18])
    last_before = None
    for day in sorted(days):
        d = days[day]
        vals = d["vals"]
        first = vals[0] if vals else (None, None)
        last = vals[-1] if vals else (None, None)
        used = last[1] - first[1] if vals else None
        since = last[1] - last_before if vals and last_before is not None else None
        wd.append([datetime.datetime.strptime(day, "%Y-%m-%d").date() if _is_day(day) else day,
                   d["photos"], len(vals), d["dark"], first[1], first[0], last[1], last[0], used, since])
        n = wd.max_row
        wd.cell(n, 1).number_format = "yyyy-mm-dd"
        for col in (5, 7, 9, 10):
            wd.cell(n, col).number_format = "#,##0"
        for col in (6, 8):
            wd.cell(n, col).number_format = "yyyy-mm-dd hh:mm"
        if vals:
            last_before = last[1]

    # Chart: reading over time (rows without a reading leave gaps)
    if any(r["_reading"] is not None and r["_taken"] for r in rows):
        wc = wb.create_sheet("Chart")
        ch = ScatterChart()
        ch.title = "Meter reading over time"
        ch.style = 13
        ch.x_axis.title = "Taken at"
        ch.y_axis.title = "Reading (cubic feet)"
        ch.x_axis.number_format = "mm-dd hh:mm"
        ch.y_axis.number_format = "#,##0"
        ch.x_axis.delete = False
        ch.y_axis.delete = False
        s = Series(Reference(ws, min_col=4, min_row=2, max_row=last_row),
                   Reference(ws, min_col=2, min_row=2, max_row=last_row), title="Reading")
        s.marker.symbol = "circle"
        s.marker.size = 4
        s.marker.graphicalProperties.solidFill = "305496"
        s.marker.graphicalProperties.line.solidFill = "305496"
        s.graphicalProperties.line.noFill = True
        ch.varyColors = False
        ch.series.append(s)
        ch.legend = None
        ch.width, ch.height = 30, 14
        wc.add_chart(ch, "A1")

    out = parent / name
    wb.save(out)
    return out


CHECK_WINDOW = 2  # readings on each side a reading is compared with


def _checks(rows):
    """{row index: why it looks misread}. A meter only counts up, so a reading
    higher than the next CHECK_WINDOW readings, or lower than the previous ones,
    is probably wrong. Comparing with neighbours on both sides means one
    misread doesn't get the correct readings after it flagged too."""
    seq = [(k, r["_reading"]) for k, r in enumerate(rows) if r["_reading"] is not None]
    out = {}
    for j, (k, v) in enumerate(seq):
        before = [x for _, x in seq[max(0, j - CHECK_WINDOW):j]]
        after = [x for _, x in seq[j + 1:j + 1 + CHECK_WINDOW]]
        if after and v > max(after):
            out[k] = f"higher than the readings after it ({max(after):,})"
        elif before and v < min(before):
            out[k] = f"lower than the readings before it ({min(before):,})"
    return out


def _is_day(name):
    try:
        datetime.datetime.strptime(name, "%Y-%m-%d")
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        print(write_workbook(p) or f"No {CSV_NAME} files under {p}")
