"""Compute the saved-checkpoint train-to-test loss gap for each GRU setting."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean

from ..paths import AWS


def inspect(data):
    gaps = {}
    for run in data["runs"]:
        if run["arch"] != "gru":
            continue
        epoch = run["selected_epoch"]
        selected = run["epochs"][epoch - 1]
        if selected["epoch"] != epoch:
            raise ValueError(f"{run['run']}: validation and checkpoint epochs differ")
        key = (run["stride"], run["window"], run["dataset"])
        gaps[key] = run["test_loss"] - selected["train"]
    print("stride_s,window_s,pretraining_gap,target_gap")
    for stride, window in sorted({(stride, window) for stride, window, _ in gaps}):
        scores = [gaps.get((stride, window, dataset)) for dataset in ("pretrain", "target")]
        print(f"{stride:g},{window:g}," + ",".join(f"{value:.4f}" if value is not None else "" for value in scores))
    for dataset in ("pretrain", "target"):
        values = [value for key, value in gaps.items() if key[2] == dataset]
        if values:
            print(f"{dataset}: mean test-minus-training loss {mean(values):.4f} over {len(values)} settings")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path, nargs="?", default=AWS / "loss-history.json")
    args = parser.parse_args()
    inspect(json.loads(args.history.read_text()))
