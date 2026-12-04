"""Stage the frozen cohort and AWS checkpoints from a RoboCasa dataset checkout."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import shutil

import pyarrow.parquet as parquet

from .settings import CHECKPOINTS, COHORT, ROOT


def kitchen(row):
    return int(row["layout_id"]), int(row["style_id"])


def read_splits(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def copy_checkpoints(runs_dir, manifest):
    reference_paths = {}
    for row in manifest:
        name, collection = row["run"], row["dataset"]
        run = runs_dir / name
        split_path = run / "episode_splits.csv"
        reference = reference_paths.setdefault(collection, split_path)
        if reference != split_path and reference.read_bytes() != split_path.read_bytes():
            raise ValueError(f"{name} has a different kitchen split")
        destination = ROOT / "checkpoints" / name
        destination.mkdir(parents=True, exist_ok=True)
        for file in ("best_model.pt", "run_config.json", "episode_splits.csv"):
            shutil.copy2(run / file, destination / file)
    return {collection: read_splits(path) for collection, path in reference_paths.items()}


def stage_episodes(data_dir, cohort, splits):
    seen = {kitchen(row) for rows in splits.values() for row in rows if row["split"] != "test"}
    for collection, selection in cohort["selection"].items():
        dataset = data_dir / collection / "PrepareCoffee" / "lerobot"
        reference = {
            int(row["local_episode_id"]): row
            for row in splits[collection]
            if row["task"] == "PrepareCoffee" and row["split"] == "test"
        }
        paths = {path.stem: path for path in (dataset / "data").rglob("episode_*.parquet")}
        with (dataset / "meta" / "tasks.jsonl").open() as source:
            labels = {row["task_index"]: row["task"] for row in map(json.loads, source)}

        for item in selection:
            index = int(item["local_episode_id"])
            name = f"episode_{index:06d}"
            row = reference.get(index)
            if row is None or kitchen(row) != kitchen(item) or kitchen(row) in seen:
                raise ValueError(f"{collection}/{name} is outside the shared kitchen holdout")
            table = parquet.read_table(paths[name], columns=["frame_index", "annotation.human.subtask"])
            count = int(item["n_frames"])
            if table["frame_index"].to_pylist() != list(range(count)):
                raise ValueError(f"{collection}/{name} is out of sync with the frozen cohort")

            destination = ROOT / "episodes" / collection / name
            destination.mkdir(parents=True, exist_ok=True)
            for file in ("ep_meta.json", "model.xml.gz", "states.npz"):
                shutil.copy2(dataset / "extras" / name / file, destination / file)
            annotations = [labels[int(index)] for index in table["annotation.human.subtask"].to_pylist()]
            (destination / "labels.json").write_text(json.dumps(annotations) + "\n")
        print(f"{collection}: staged {len(selection)} held-out episodes.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--data", type=Path, default=Path("robocasa_data"))
    args = parser.parse_args()
    splits = copy_checkpoints(args.runs, json.loads(CHECKPOINTS.read_text()))
    stage_episodes(args.data, json.loads(COHORT.read_text()), splits)
