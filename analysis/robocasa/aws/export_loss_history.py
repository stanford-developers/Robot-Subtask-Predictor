"""Export epoch losses and the held-out test loss from saved 30-class AWS runs."""

from argparse import ArgumentParser
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import torch

from ..paths import AWS


TIMINGS = {(2, 2), (5, 5), (8, 8), (.5, 2), (.5, 5), (.5, 8), (.5, .5)}
ARCHITECTURES = ("gru", "causal_ms_tcn_pp")


def export(root):
    latest, incomplete = {}, []
    for config_path in sorted(root.glob("*/run_config.json")):
        run = config_path.parent
        cfg = json.loads(config_path.read_text())
        experiment = cfg.get("experiment", cfg)
        arch = cfg.get("architecture", "gru")
        classes = cfg.get("model", {}).get("num_classes") or len(experiment.get("class_names") or [])
        if arch not in ARCHITECTURES or classes != 30 or experiment.get("smoke_test"):
            continue
        if experiment.get("history_mode") == "full":
            continue
        dataset = experiment.get("dataset_split") or ("pretrain" if "pretrain" in experiment.get("dataset_id", "") else "target")
        stride = experiment.get("effective_stride_seconds", experiment.get("requested_stride_seconds", experiment.get("stride_seconds")))
        window = experiment.get("effective_window_seconds", experiment.get("window_seconds"))
        if stride is None and experiment.get("stride_frames"):
            stride = experiment["stride_frames"] / experiment["fps"]
        if window is None and experiment.get("history_frames"):
            window = experiment["history_frames"] / experiment["fps"]
        if (stride, window) not in TIMINGS:
            continue

        files = {name: run / name for name in ("history.csv", "best_model.pt", "val_metrics.json", "test_metrics.json")}
        missing = [name for name, path in files.items() if not path.is_file()]
        if missing:
            incomplete.append(dict(run=run.name, missing=missing))
            continue
        val = json.loads(files["val_metrics.json"].read_text())
        test = json.loads(files["test_metrics.json"].read_text())
        with files["history.csv"].open(newline="") as file:
            history = [
                dict(epoch=int(row["epoch"]), train=float(row["train_loss"]), val=float(row["val_loss"]),
                     val_f1=float(row["val_macro_f1"]))
                for row in csv.DictReader(file)
            ]
        checkpoint = torch.load(files["best_model.pt"], map_location="cpu", weights_only=True, mmap=True)
        epoch = int(checkpoint["epoch"])
        selected = history[epoch - 1]
        if not (selected["epoch"] == epoch and math.isclose(selected["val_f1"], val["macro_f1"], abs_tol=1e-7)
                and math.isclose(selected["val"], val["loss"], abs_tol=1e-6)):
            raise ValueError(f"Saved validation metrics do not match checkpoint epoch in {run.name}")
        if not math.isfinite(test["loss"]):
            raise ValueError(f"Non-finite test loss in {run.name}")
        modified = datetime.fromtimestamp(files["test_metrics.json"].stat().st_mtime, timezone.utc).isoformat()
        key = (dataset, arch, stride, window)
        if key not in latest or modified > latest[key]["test_modified_utc"]:
            latest[key] = dict(dataset=dataset, arch=arch, stride=stride, window=window, run=run.name,
                               epochs=history, selected_epoch=epoch, test_loss=test["loss"],
                               test_macro_f1=test["macro_f1"], test_windows=test["windows"],
                               test_modified_utc=modified)

    return dict(runs=[latest[key] for key in sorted(latest)], pending=incomplete)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=AWS / "loss-history.json")
    args = parser.parse_args()
    data = export(args.runs)
    if not data["runs"]:
        raise SystemExit(f"No completed 30-class runs under {args.runs}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Exported {len(data['runs'])} timing settings to {args.output}.")
