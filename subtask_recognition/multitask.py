"""Multi-task data with local annotation dictionaries and global episode IDs."""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from download_multi_compositetasks_target import DATASETS, dataset_paths, dataset_status
from download_preparecoffee import read_jsonl
from .data import EXCLUDED_SUBTASKS, load_dataset, split_episodes
from .training import metrics_from_confusion
from .labels import INSTRUCTION_ALIASES, label_policy


@dataclass
class MultiTaskData:
    datasets: dict
    episodes: dict
    table: pd.DataFrame
    class_names: tuple
    vocabulary: pd.DataFrame
    fingerprint: str
    fps: float
    label_policy: dict = field(default_factory=dict)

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
    policy = label_policy(tasks)
    digest = hashlib.sha256(json.dumps(policy, sort_keys=True).encode())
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
        aliases = INSTRUCTION_ALIASES.get(task, {})
        instructions[task] = sorted({aliases.get(texts[value], texts[value])
                                     for value in used if texts[value] not in EXCLUDED_SUBTASKS})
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
        dataset = load_dataset(root, check_videos=check_videos, class_names=instructions[task], task_name=task,
                               instruction_aliases=INSTRUCTION_ALIASES.get(task))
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
                         tuple(vocabulary.class_name), vocabulary, digest.hexdigest(), rates.pop(), policy)



def load_target_tasks(data_dir, selected_tasks, check_videos=True):
    """Load <data_dir>/target/<TaskName>/lerobot/."""
    return load_task_datasets(data_dir, selected_tasks, split="target", check_videos=check_videos)


def load_pretrain_tasks(data_dir, selected_tasks, check_videos=True):
    """Load <data_dir>/pretrain/<TaskName>/lerobot/."""
    return load_task_datasets(data_dir, selected_tasks, split="pretrain", check_videos=check_videos)


def split_pretrain_tasks(dataset, train_fraction=0.6, val_fraction=0.2, seed=42, stride_frames=1):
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
    return split_target_tasks(dataset, train_count, val_count, seed, stride_frames=stride_frames)


def _endpoint_classes(dataset, episode_id, stride_frames):
    labels = dataset.episodes[int(episode_id)].labels
    ends = np.unique(np.r_[np.arange(0, len(labels), stride_frames), len(labels) - 1])
    return set(int(x) for x in labels[ends] if x >= 0)


def split_target_tasks(dataset, train_kitchens=6, val_kitchens=2, seed=42,
                       stride_frames=1, max_attempts=4096):
    """Find one seeded shared assignment with task and endpoint-class coverage.

    Small search spaces are exhausted; large ones use bounded seeded sampling.
    No validation/test performance is involved in choosing the assignment.
    """
    if not isinstance(stride_frames, (int, np.integer)) or stride_frames < 1:
        raise ValueError("Prediction stride must be a positive integer")
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    # Validate counts with the original splitter; retain its assignment if valid.
    original, _ = split_episodes(dataset.table, train_kitchens, val_kitchens, seed)
    groups = sorted(dataset.table.groupby(["layout_id", "style_id"]).groups)
    group_index = {group: i for i, group in enumerate(groups)}
    tasks = sorted(dataset.table.task.unique())
    names = [f"task: {task}" for task in tasks] + list(dataset.class_names)
    coverage = np.zeros((len(groups), len(names)), dtype=bool)
    task_index = {task: i for i, task in enumerate(tasks)}
    for row in dataset.table.itertuples():
        g = group_index[(row.layout_id, row.style_id)]
        coverage[g, task_index[row.task]] = True
        for label in _endpoint_classes(dataset, row.episode_id, stride_frames):
            coverage[g, len(tasks) + label] = True
    scarce = np.flatnonzero(coverage.sum(axis=0) < 3)
    if len(scarce):
        details = "; ".join(f"{names[i]} ({int(coverage[:, i].sum())} kitchen groups)" for i in scarce)
        raise ValueError("Cannot cover every task/class in three disjoint kitchen splits at this stride: "
                         + details + ". Use a smaller stride or revise the vocabulary/data selection.")

    def valid(assignment):
        return all(coverage[assignment == split].any(axis=0).all() for split in range(3))

    original_groups = original.drop_duplicates(["layout_id", "style_id"]).set_index(["layout_id", "style_id"])
    assignment = np.array([("train", "val", "test").index(original_groups.loc[g, "split"]) for g in groups])
    rng = np.random.default_rng(seed)
    possibilities = comb(len(groups), train_kitchens) * comb(len(groups) - train_kitchens, val_kitchens)
    if not valid(assignment):
        found = False
        if possibilities <= 100_000:
            # Seeded order makes the exhaustive choice deterministic for a seed.
            order = rng.permutation(len(groups)).tolist()
            for train in combinations(order, train_kitchens):
                remaining = [g for g in order if g not in train]
                for val in combinations(remaining, val_kitchens):
                    assignment = np.full(len(groups), 2)
                    assignment[list(train)] = 0
                    assignment[list(val)] = 1
                    if valid(assignment):
                        found = True
                        break
                if found:
                    break
        else:
            for _ in range(max_attempts):
                order = rng.permutation(len(groups))
                assignment = np.full(len(groups), 2)
                assignment[order[:train_kitchens]] = 0
                assignment[order[train_kitchens:train_kitchens + val_kitchens]] = 1
                if valid(assignment):
                    found = True
                    break
        if not found:
            reason = ("No feasible assignment exists for the requested kitchen counts"
                      if possibilities <= 100_000 else
                      f"No covering assignment found in {max_attempts} seeded attempts (not a proof of infeasibility)")
            raise ValueError(reason + ". Adjust kitchen counts, stride, or selected tasks/classes.")
    result = dataset.table.copy()
    result["split"] = [("train", "val", "test")[assignment[group_index[(r.layout_id, r.style_id)]]]
                       for r in result.itertuples()]
    ids = {name: sorted(result.loc[result.split == name, "episode_id"].astype(int))
           for name in ("train", "val", "test")}
    return result, ids


def select_task_episodes(dataset, episodes_df, split_ids, samples, smoke_test=False):
    """Select full splits or a deterministic class-covering smoke subset.

    Two train episodes and one val/test episode per task are minimums, not caps.
    Coverage is checked on the actual prediction windows, not just frame labels.
    """
    present = {int(eid): set(int(x) for x in rows.label)
               for eid, rows in samples.groupby("episode_id")}
    selected = {}
    for split in ("train", "val", "test"):
        ids = set(split_ids[split])
        chosen = []
        for task in sorted(dataset.datasets):
            candidates = sorted(episodes_df.loc[(episodes_df.task == task)
                                & episodes_df.episode_id.isin(ids), "episode_id"].astype(int))
            required = set(dataset.vocabulary.loc[dataset.vocabulary.task == task, "class_id"].astype(int))
            available = set().union(*(present.get(eid, set()) for eid in candidates))
            missing = sorted(required - available)
            if not candidates or missing:
                names = [dataset.class_names[label] for label in missing]
                raise ValueError(f"{split}/{task}: missing prediction-window classes {names}; "
                                 "adjust the shared split or prediction stride before extraction.")
            if not smoke_test:
                chosen.extend(candidates)
                continue
            uncovered, picked = set(required), []
            while uncovered:
                eid = max(candidates, key=lambda e: (len(present.get(e, set()) & uncovered), -e))
                picked.append(eid)
                candidates.remove(eid)
                uncovered -= present.get(eid, set())
            minimum = 2 if split == "train" else 1
            picked.extend(candidates[:max(0, minimum - len(picked))])
            chosen.extend(picked)
        selected[split] = sorted(chosen)
    return selected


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
