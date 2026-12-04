"""Plot the recorded AWS training, validation, and selected-checkpoint test losses."""

from argparse import ArgumentParser
import json
from pathlib import Path

from pypdfium2 import PdfDocument
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas


from ..paths import AWS, OUTPUT
TIMINGS = ((2, 2), (5, 5), (8, 8), (0.5, 2), (0.5, 5), (0.5, 8), (0.5, 0.5))
PAGES = (
    ("pretrain", "gru", "Pretraining · GRU"),
    ("pretrain", "causal_ms_tcn_pp", "Pretraining · Causal MS-TCN++"),
    ("target", "gru", "Target · GRU"),
    ("target", "causal_ms_tcn_pp", "Target · Causal MS-TCN++"),
)

WIDTH, HEIGHT = 1120, 604
INK = "#172C3D"
MUTED = "#42596A"
TRAIN = "#1C6097"
VALIDATION = "#A54E1D"
TEST = "#78439A"
GRID = "#DBE5EB"


def label(canvas, text, x, y, size, *, bold=False, color=INK, align="left"):
    canvas.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    canvas.setFillColor(HexColor(color))
    draw = {"left": canvas.drawString, "center": canvas.drawCentredString, "right": canvas.drawRightString}
    draw[align](x, y, text)


def stroke(canvas, color, width, dash=()):
    canvas.setStrokeColor(HexColor(color))
    canvas.setLineWidth(width)
    canvas.setDash(list(dash))


def diamond(canvas, x, y, size):
    canvas.setFillColor(HexColor(TEST))
    stroke(canvas, "#FFFFFF", 0.9)
    shape = canvas.beginPath()
    shape.moveTo(x, y + size)
    shape.lineTo(x + size, y)
    shape.lineTo(x, y - size)
    shape.lineTo(x - size, y)
    shape.close()
    canvas.drawPath(shape, fill=1, stroke=1)


def draw_panel(canvas, index, timing, run, max_loss, ticks):
    column, row = index % 4, index // 4
    left, top = 36 + column * 266, 493 - row * 206
    panel_width, panel_height = 250, 187
    bottom = top - panel_height
    canvas.setFillColor(HexColor("#FFFFFF"))
    stroke(canvas, GRID, 0.8)
    canvas.roundRect(left, bottom, panel_width, panel_height, 7, fill=1, stroke=1)
    stride, window = timing
    label(canvas, f"{stride:g} s stride · {window:g} s window", left + 13, top - 20, 12.5, bold=True)
    if run is None:
        label(canvas, "No completed AWS run", left + panel_width / 2, bottom + 78, 12, color=MUTED, align="center")
        return

    epoch, loss = run["selected_epoch"], run["test_loss"]
    label(canvas, f"Test loss {loss:.2f} at epoch {epoch}", left + 13, top - 37, 10.5, color=TEST)
    x0, x1 = left + 34, left + panel_width - 14
    y0, y1 = bottom + 30, top - 56

    def x(value):
        return x0 + (x1 - x0) * (value - 1) / 19

    def y(value):
        return y0 + (y1 - y0) * value / max_loss

    assert all(max(record["train"], record["val"], loss) <= max_loss for record in run["epochs"]), run["run"]
    for value in ticks:
        stroke(canvas, GRID, 0.6)
        canvas.line(x0, y(value), x1, y(value))
        label(canvas, f"{value:g}", x0 - 7, y(value) - 3, 8.8, color=MUTED, align="right")
    for value in (1, 5, 10, 15, 20):
        label(canvas, str(value), x(value), y0 - 14, 8.8, color=MUTED, align="center")

    stroke(canvas, "#C5AECE", 0.75, (2, 3))
    canvas.line(x(epoch), y0, x(epoch), y1)
    for metric, color, dash in (("train", TRAIN, ()), ("val", VALIDATION, (5, 3))):
        path = canvas.beginPath()
        records = run["epochs"]
        path.moveTo(x(records[0]["epoch"]), y(records[0][metric]))
        for record in records[1:]:
            path.lineTo(x(record["epoch"]), y(record[metric]))
        stroke(canvas, color, 1.8, dash)
        canvas.drawPath(path)
    diamond(canvas, x(epoch), y(loss), 4.5)


def render(history, destination):
    data = json.loads(history.read_text())
    destination.parent.mkdir(parents=True, exist_ok=True)
    runs = {(r["dataset"], r["arch"], r["stride"], r["window"]): r for r in data["runs"]}
    canvas = Canvas(str(destination.with_suffix(".pdf")), pagesize=(WIDTH, HEIGHT), pageCompression=1)
    canvas.setTitle("RoboCasa AWS loss curves | GRU and causal MS-TCN++")
    canvas.setSubject("Training and validation loss by epoch, with one test value at the selected checkpoint")
    for dataset, arch, title in PAGES:
        canvas.setFillColor(HexColor("#F6F9FB"))
        canvas.rect(0, 0, WIDTH, HEIGHT, fill=1, stroke=0)
        canvas.setLineCap(1)
        canvas.setLineJoin(1)
        label(canvas, f"{title} loss curves", 36, 558, 28, bold=True)
        label(canvas, "RoboCasa AWS runs · Loss by training epoch", 36, 534, 12.5, color=MUTED)
        for x, name, color, dash in (
            (36, "Training", TRAIN, ()),
            (155, "Validation", VALIDATION, (5, 3)),
        ):
            stroke(canvas, color, 1.8, dash)
            canvas.line(x, 513, x + 23, 513)
            label(canvas, name, x + 30, 509.5, 10.5, color=MUTED)
        diamond(canvas, 293, 513, 4.5)
        label(canvas, "Held-out test at selected checkpoint", 307, 509.5, 10.5, color=MUTED)

        max_loss, ticks = (3.5, (0, 1, 2, 3)) if arch == "gru" else (20, (0, 5, 10, 15, 20))
        for index, (stride, window) in enumerate(TIMINGS):
            draw_panel(canvas, index, (stride, window), runs.get((dataset, arch, stride, window)), max_loss, ticks)

        label(canvas, "Checkpoints were selected using validation macro-F1. Each diamond is the one saved test loss for that run.",
              36, 62, 10, color=MUTED)
        description = (
            "GRU loss is class-weighted cross-entropy. The loss axis is shared across both GRU pages."
            if arch == "gru"
            else "MS-TCN++ sums class-weighted cross-entropy across four stages. The loss axis is shared across both MS-TCN++ pages."
        )
        label(canvas, description, 36, 44, 10, color=MUTED)
        canvas.showPage()
    canvas.save()

    with PdfDocument(destination.with_suffix(".pdf")) as pdf:
        assert len(pdf) == len(PAGES)
        for index, (dataset, arch, title) in enumerate(PAGES):
            page = pdf[index]
            text = page.get_textpage().get_text_range()
            expected_panels = sum((dataset, arch, *timing) in runs for timing in TIMINGS)
            assert text.count("Test loss ") == expected_panels, title
            filename = f"{destination.name}-{dataset}-{'gru' if arch == 'gru' else 'mstcnpp'}.png"
            page.render(scale=1.8).to_pil().save(destination.with_name(filename))
    print(f"Plotted {len(runs)} completed AWS runs across {len(PAGES)} pages.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path, nargs="?", default=AWS / "loss-history.json")
    parser.add_argument("--output", type=Path, default=OUTPUT / "robocasa-aws-loss-curves")
    args = parser.parse_args()
    render(args.history, args.output)
