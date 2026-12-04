"""Draw the difference in paired macro-F1 drops on both evaluation collections."""

import csv
from pypdfium2 import PdfDocument
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas


from ..paths import OUTPUT as RESULTS


OUTPUT = RESULTS / "preparecoffee-bowl-gru-robustness"
INK, MUTED, GRID = "#172C3D", "#42596A", "#DBE5EB"
EFFECT, INCONCLUSIVE = "#146D82", "#576979"
COLLECTIONS = (("pretrain", "Pretraining test episodes"), ("target", "Target test episodes"))


def plot():
    with OUTPUT.with_suffix(".csv").open(newline="") as source:
        records = list(csv.DictReader(source))
    records = [r for r in records if r["evaluation_collection"] in ("pretrain", "target")]
    extent = max(abs(float(r[k])) for r in records
                 for k in ("extra_drop_ci_lower_pp", "extra_drop_ci_upper_pp"))
    tick = 1 if extent <= 4 else 2 if extent <= 8 else 5
    bound = tick * (int(extent / tick) + 1)
    canvas = Canvas(str(OUTPUT.with_suffix(".pdf")), pagesize=(1040, 482))
    canvas.setTitle("PrepareCoffee bowl perturbation | target versus pretraining GRU")

    def text(label, x, y, size=11, color=INK, bold=False, center=False):
        canvas.setFillColor(HexColor(color))
        canvas.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        (canvas.drawCentredString if center else canvas.drawString)(x, y, label)

    def line(x0, y0, x1, y1, color, weight=1):
        canvas.setStrokeColor(HexColor(color))
        canvas.setLineWidth(weight)
        canvas.line(x0, y0, x1, y1)

    text("Does the bowl affect the target GRU more?", 36, 442, 23, bold=True)
    text("Difference in clean-to-bowl macro-F1 drop · Matched PrepareCoffee replay pairs", 36, 415, 12, MUTED)
    for column, (key, title) in enumerate(COLLECTIONS):
        rows = [r for r in records if r["evaluation_collection"] == key]
        if not rows:
            continue
        left = 36 + column * 503
        x0, x1 = left + 113, left + 462

        def x(value):
            return x0 + (x1 - x0) * (value + bound) / (2 * bound)

        n, k = int(rows[0]["episodes"]), int(rows[0]["kitchens"])
        text(title, left, 375, 15, bold=True)
        text(f"{n} episodes · {k} kitchen layout–style combinations", left, 357, 10, MUTED)
        text("Stride / window", left, 319, 9, MUTED, bold=True)
        for grid in range(-bound, bound + 1, tick):
            label = f"{grid:+g}" if grid else "0"
            text(label, x(grid), 106, 9, MUTED, center=True)
            line(x(grid), 122, x(grid), 327, "#859AA7" if grid == 0 else GRID, 1 if grid == 0 else .6)
        for index, row in enumerate(rows):
            y = 302 - 27 * index
            lo, hi, effect = (float(row[key]) for key in (
                "extra_drop_ci_lower_pp", "extra_drop_ci_upper_pp", "target_minus_pretrain_drop_pp",
            ))
            color = EFFECT if lo > 0 or hi < 0 else INCONCLUSIVE
            timing = f"{float(row['stride_seconds']):g} / {float(row['window_seconds']):g} s"
            text(timing, left, y - 4, 11)
            line(x(lo), y, x(hi), y, color, 1.8)
            for edge in (lo, hi):
                line(x(edge), y - 3.4, x(edge), y + 3.4, color, 1.3)
            canvas.setFillColor(HexColor(color))
            canvas.circle(x(effect), y, 4, fill=1, stroke=0)
        text("Extra target drop (percentage points)", (x0+x1)/2, 83, 10.5, MUTED, center=True)

    line(36, 64, 1004, 64, GRID, .75)
    text("Positive values indicate a larger drop for the target GRU. Bars show paired 95% bootstrap intervals.", 36, 44, 10, MUTED)
    text("Intervals resample kitchens on the pretraining collection and episodes within each kitchen on the target collection.", 36, 26, 9, MUTED)
    canvas.showPage()
    canvas.save()
    with PdfDocument(OUTPUT.with_suffix(".pdf")) as pdf:
        pdf[0].render(scale=1.9).to_pil().save(OUTPUT.with_suffix(".png"))


if __name__ == "__main__":
    plot()
