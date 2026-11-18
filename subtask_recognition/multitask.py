"""Multi-task data with local annotation dictionaries and global episode IDs."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from download_multi_compositetasks_target import DATASETS, dataset_paths, dataset_status
from download_preparecoffee import read_jsonl
from .data import EXCLUDED_SUBTASKS, load_dataset, split_episodes
from .training import metrics_from_confusion


@dataclass
class MultiTaskData:
    datasets: dict
    episodes: dict
    table: pd.DataFrame
    class_names: tuple
    vocabulary: pd.DataFrame
    fingerprint: str
    fps: float

    def prepare_features(self, caches, global_ids):
        """Cache by task and original episode ID, return paths keyed by global ID."""
        selected = self.table.loc[self.table.episode_id.isin(global_ids)]
        paths = {}
        for task, rows in selected.groupby("task", sort=True):
            local_paths = caches[task].prepare(rows.local_episode_id.tolist())
            paths.update({int(row.episode_id): local_paths[int(row.local_episode_id)]
                          for row in rows.itertuples()})
        return paths


def load_task_datasets(data_dir, selected_tasks, split="target", check_videos=True):
    """Load one published split; numeric annotation IDs remain dataset-local."""
    if split not in ("pretrain", "target"):
        raise ValueError("Dataset split must be pretrain or target")
    if isinstance(selected_tasks, str):
        raise ValueError('Use a list of task names, for example ["PrepareCoffee", "DeliverStraw"].')
    tasks = sorted(selected_tasks)
    if not tasks or len(tasks) != len(set(tasks)) or set(tasks) - set(DATASETS):
        raise ValueError(f"Choose unique task names from: {list(DATASETS)}")
    data_dir = Path(data_dir).expanduser().resolve()
    roots = {task: dataset_paths(data_dir, task, split)[0] for task in tasks}
    problems = []
    for task, root in roots.items():
        complete, reason = dataset_status(root, task)
        if not complete:
            problems.append(f"{task}: {reason}")
    if problems:
        raise ValueError(f"Download selected {split} datasets with download_multi_compositetasks_target.py "
                         f"(--data-dir {data_dir}, --splits {split}) first:\n" + "\n".join(problems))

    # Only IDs used in the actual subtask column are classes, never the whole dictionary.
    instructions = {}
    digest = hashlib.sha256()
    for task, root in roots.items():
        info = json.loads((root / "meta/info.json").read_text())
        texts = {int(row["task_index"]): row["task"] for row in read_jsonl(root / "meta/tasks.jsonl")}
        used = set()
        digest.update(task.encode())
        for name in ("info.json", "tasks.jsonl", "episodes.jsonl"):
            digest.update((root / "meta" / name).read_bytes())
        for row in sorted(read_jsonl(root / "meta/episodes.jsonl"), key=lambda row: row["episode_index"]):
            eid = int(row["episode_index"])
            path = root / info["data_path"].format(episode_index=eid, episode_chunk=eid // int(info["chunks_size"]))
            values = pq.read_table(path, columns=["annotation.human.subtask"])[0].to_numpy()
            used.update(int(value) for value in values)
            digest.update(np.asarray(values, dtype="<i8").tobytes())
        unknown = used - set(texts)
        if unknown:
            raise ValueError(f"{task}: annotation IDs missing from tasks.jsonl: {unknown}")
        instructions[task] = sorted({texts[value] for value in used if texts[value] not in EXCLUDED_SUBTASKS})
        if not instructions[task]:
            raise ValueError(f"{task}: no active subtask annotations")

    # Qualifying by task avoids silently merging different task semantics.
    vocabulary = pd.DataFrame([
        dict(task=task, instruction=text, class_name=f"{task}: {text}")
        for task in tasks for text in instructions[task]
    ])
    vocabulary.index.name = "class_id"
    vocabulary = vocabulary.reset_index()
    datasets, episodes, tables = {}, {}, []
    for task, root in roots.items():
        dataset = load_dataset(root, check_videos=check_videos, class_names=instructions[task], task_name=task)
        local_to_global = vocabulary.loc[vocabulary.task == task, "class_id"].to_numpy(dtype=np.int64)
        for episode in dataset.episodes.values():
            active = episode.labels >= 0
            episode.labels[active] = local_to_global[episode.labels[active]]
        dataset.raw_to_class = {raw: int(local_to_global[label]) for raw, label in dataset.raw_to_class.items()}
        table = dataset.table.copy().rename(columns={"episode_id": "local_episode_id"})
        table["task"] = task
        table["episode_id"] = np.arange(len(episodes), len(episodes) + len(table))
        for row in table.itertuples():
            episodes[int(row.episode_id)] = dataset.episodes[int(row.local_episode_id)]
        tables.append(table)
        datasets[task] = dataset
    rates = {dataset.fps for dataset in datasets.values()}
    if len(rates) != 1:
        raise ValueError("All selected datasets must use the same FPS")
    return MultiTaskData(datasets, episodes, pd.concat(tables, ignore_index=True),
                         tuple(vocabulary.class_name), vocabulary, digest.hexdigest(), rates.pop())



def load_target_tasks(data_dir, selected_tasks, check_videos=True):
    """Load <data_dir>/target/<TaskName>/lerobot/."""
    return load_task_datasets(data_dir, selected_tasks, split="target", check_videos=check_videos)


def load_pretrain_tasks(data_dir, selected_tasks, check_videos=True):
    """Load <data_dir>/pretrain/<TaskName>/lerobot/."""
    return load_task_datasets(data_dir, selected_tasks, split="pretrain", check_videos=check_videos)


def split_pretrain_tasks(dataset, train_fraction=0.6, val_fraction=0.2, seed=42):
    """Assign fractions of the union of kitchen pairs, shared across all tasks.

    Counts are rounded down, with at least one group per split. The remaining
    groups go to testing. Fractions describe kitchens, not episode proportions.
    """
    if (not np.isfinite(train_fraction) or not np.isfinite(val_fraction)
            or train_fraction <= 0 or val_fraction <= 0 or train_fraction + val_fraction >= 1):
        raise ValueError("Use positive finite training/validation fractions with sum below one")
    groups = len(dataset.table.groupby(["layout_id", "style_id"]))
    if groups < 3:
        raise ValueError("At least three distinct kitchen pairs are needed")
    train_count = max(1, int(np.floor(groups * train_fraction)))
    val_count = max(1, int(np.floor(groups * val_fraction)))
    return split_target_tasks(dataset, train_count, val_count, seed)


def split_target_tasks(dataset, train_kitchens=6, val_kitchens=2, seed=42):
    # One assignment across tasks prevents the same kitchen leaking between splits.
    table, ids = split_episodes(dataset.table, train_kitchens, val_kitchens, seed)
    counts = pd.crosstab(table.task, table.split).reindex(columns=["train", "val", "test"], fill_value=0)
    if (counts == 0).any().any():
        raise ValueError(f"Every selected task needs episodes in every split. Adjust the split.\n{counts}")
    return table, ids


def per_task_metrics(metrics, dataset):
    predictions = metrics["predictions"].merge(dataset.table[["episode_id", "task"]],
                                               on="episode_id", validate="many_to_one")
    rows = []
    for task, group in predictions.groupby("task", sort=True):
        confusion = np.zeros((len(dataset.class_names), len(dataset.class_names)), dtype=np.int64)
        np.add.at(confusion, (group.actual.to_numpy(), group.predicted.to_numpy()), 1)
        scores = metrics_from_confusion(confusion)
        class_ids = dataset.vocabulary.loc[dataset.vocabulary.task == task, "class_id"].to_numpy()
        # Predictions into other tasks count as errors; F1 averages this task's classes.
        rows.append(dict(task=task, windows=len(group), accuracy=scores["accuracy"],
                         macro_f1=float(scores["per_class_f1"][class_ids].mean())))
    return pd.DataFrame(rows), predictions
