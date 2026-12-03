import json
from collections import OrderedDict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from download_preparecoffee import CAMERAS, dataset_status, read_jsonl


CLASS_NAMES = (
    "pick up the mug from the cabinet",
    "place the mug under the coffee machine dispenser",
    "press the start button on the coffee machine",
)
EXCLUDED_SUBTASKS = ("task complete",)
EXCLUDED_LABEL = -1


@dataclass
class Episode:
    labels: np.ndarray
    timestamps: np.ndarray
    video_paths: tuple
    task_description: str


@dataclass
class PrepareCoffeeData:
    root: Path
    info: dict
    raw_to_class: dict
    episodes: dict
    table: pd.DataFrame

    @property
    def fps(self):
        return float(self.info["fps"])


def load_dataset(root, check_videos=True, class_names=CLASS_NAMES, task_name=None, instruction_aliases=None):
    root = Path(root).expanduser().resolve()
    if task_name is None:
        complete, reason = dataset_status(root)
    else:
        from download_multi_compositetasks_target import dataset_status as target_status
        complete, reason = target_status(root, task_name)
    if not complete:
        script = "download_preparecoffee.py" if task_name is None else "download_multi_compositetasks_target.py"
        raise ValueError(f"Dataset unavailable at {root}: {reason}. Run {script} first.")
    info = json.loads((root / "meta/info.json").read_text())
    texts = {int(row["task_index"]): row["task"] for row in read_jsonl(root / "meta/tasks.jsonl")}
    aliases = instruction_aliases or {}
    class_ids = {name: index for index, name in enumerate(class_names)}
    raw_to_class = {raw_id: class_ids[aliases.get(text, text)]
                    for raw_id, text in texts.items() if aliases.get(text, text) in class_ids}
    missing = set(class_names) - {aliases.get(texts[raw], texts[raw]) for raw in raw_to_class}
    if missing:
        raise ValueError(f"Class instructions missing from dataset dictionary: {sorted(missing)}")
    decoded_labels = dict(raw_to_class)
    decoded_labels.update({raw_id: EXCLUDED_LABEL for raw_id, text in texts.items()
                           if text in EXCLUDED_SUBTASKS})
    episodes, rows = {}, []
    metadata = sorted(read_jsonl(root / "meta/episodes.jsonl"), key=lambda row: row["episode_index"])
    for entry in tqdm(metadata, desc="Checking episodes"):
        episode_id = int(entry["episode_index"])
        fields = dict(episode_index=episode_id, episode_chunk=episode_id // int(info["chunks_size"]))
        table = pq.read_table(root / info["data_path"].format(**fields), columns=[
            "episode_index", "frame_index", "timestamp", "annotation.human.subtask",
            "annotation.human.task_description",
        ])
        frames = table["frame_index"].to_numpy()
        timestamps = table["timestamp"].to_numpy()
        raw_labels = table["annotation.human.subtask"].to_numpy()
        descriptions = np.unique(table["annotation.human.task_description"].to_numpy())
        if (len(frames) != entry["length"] or len(frames) == 0
                or not np.array_equal(frames, np.arange(len(frames)))
                or not np.all(table["episode_index"].to_numpy() == episode_id)
                or not np.allclose(timestamps, frames / float(info["fps"]), atol=1e-5)
                or len(descriptions) != 1 or not set(raw_labels).issubset(decoded_labels)):
            raise ValueError(f"Invalid annotation sequence in episode {episode_id}")
        paths = tuple(root / info["video_path"].format(video_key=key, **fields) for key in CAMERAS)
        if check_videos:
            for path in paths:
                capture = cv2.VideoCapture(str(path))
                try:
                    if (not capture.isOpened()
                            or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != len(frames)
                            or not np.isclose(capture.get(cv2.CAP_PROP_FPS), info["fps"], atol=0.01)):
                        raise ValueError(f"Video frame count or FPS does not match annotations: {path}")
                finally:
                    capture.release()
        kitchen = json.loads((root / "extras" / f"episode_{episode_id:06d}" / "ep_meta.json").read_text())
        episodes[episode_id] = Episode(
            labels=np.array([decoded_labels[int(value)] for value in raw_labels], dtype=np.int64),
            timestamps=timestamps, video_paths=paths, task_description=texts[int(descriptions[0])],
        )
        rows.append(dict(episode_id=episode_id, n_frames=len(frames),
                         duration_seconds=len(frames) / float(info["fps"]),
                         layout_id=kitchen["layout_id"], style_id=kitchen["style_id"]))
    frame = pd.DataFrame(rows)
    if frame["n_frames"].sum() != info["total_frames"]:
        raise ValueError("Recorded frame total does not match dataset metadata")
    return PrepareCoffeeData(root, info, raw_to_class, episodes, frame)


def round_seconds(value):
    try:
        seconds = Decimal(str(value))
        if not seconds.is_finite():
            raise ValueError("Duration must be finite")
        seconds = seconds.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    except (InvalidOperation, TypeError) as error:
        raise ValueError("Enter a duration in seconds, such as 1.50") from error
    if seconds <= 0:
        raise ValueError("Duration must be at least 0.01 seconds after rounding")
    return float(seconds)


def seconds_to_frames(seconds, fps):
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("FPS must be positive and finite")
    frames = Decimal(str(round_seconds(seconds))) * Decimal(str(fps))
    return max(1, int(frames.quantize(Decimal("1"), rounding=ROUND_HALF_UP)))


def split_episodes(episodes, train_kitchens=6, val_kitchens=2, seed=42):
    groups = sorted(episodes.groupby(["layout_id", "style_id"]).groups)
    if min(train_kitchens, val_kitchens) < 1 or train_kitchens + val_kitchens >= len(groups):
        raise ValueError("Allocate at least one kitchen group to each of train, validation, and test")
    order = np.random.default_rng(seed).permutation(len(groups))
    destinations = (["train"] * train_kitchens + ["val"] * val_kitchens
                    + ["test"] * (len(groups) - train_kitchens - val_kitchens))
    assignment = {groups[index]: name for index, name in zip(order, destinations)}
    result = episodes.copy()
    result["split"] = [assignment[(row.layout_id, row.style_id)] for row in result.itertuples()]
    ids = {name: sorted(result.loc[result["split"] == name, "episode_id"].astype(int).tolist())
           for name in ("train", "val", "test")}
    return result, ids


def split_episodes_by_count(episodes, train_episodes=70, val_episodes=15, seed=42):
    counts = dict(train=train_episodes, val=val_episodes,
                  test=len(episodes) - train_episodes - val_episodes)
    if min(counts.values()) < 1 or episodes["episode_id"].duplicated().any():
        raise ValueError("Choose positive split sizes and unique episode IDs")
    groups = [sorted(group["episode_id"].astype(int).tolist())
              for _, group in episodes.groupby(["layout_id", "style_id"], sort=True)]
    np.random.default_rng(seed).shuffle(groups)
    groups.sort(key=len, reverse=True)
    ids = {name: [] for name in counts}
    for group in groups:
        eligible = [name for name in counts if counts[name] - len(ids[name]) >= len(group)]
        if not eligible:
            raise ValueError("Exact episode counts cannot fit whole kitchen groups; adjust the split sizes")
        destination = max(eligible, key=lambda name: counts[name] - len(ids[name]))
        ids[destination].extend(group)
    ids = {name: sorted(values) for name, values in ids.items()}
    assignment = {episode_id: name for name, values in ids.items() for episode_id in values}
    result = episodes.copy()
    result["split"] = result["episode_id"].map(assignment)
    return result, ids


def make_windows(dataset, split_table, stride_frames):
    if stride_frames < 1:
        raise ValueError("Prediction stride must include at least one frame")
    rows = []
    for row in split_table.itertuples():
        episode = dataset.episodes[row.episode_id]
        endpoints = sorted(set(range(0, row.n_frames, stride_frames)) | {row.n_frames - 1})
        rows.extend(dict(split=row.split, episode_id=row.episode_id, end_frame=end,
                         timestamp=float(episode.timestamps[end]), label=int(episode.labels[end]))
                    for end in endpoints if episode.labels[end] != EXCLUDED_LABEL)
    return pd.DataFrame(rows, columns=["split", "episode_id", "end_frame", "timestamp", "label"])


def select_samples(samples, episode_ids):
    return samples.loc[samples["episode_id"].isin(episode_ids)].reset_index(drop=True)


def class_weights(samples, num_classes=len(CLASS_NAMES)):
    if not samples["label"].isin(range(num_classes)).all():
        raise ValueError("Training windows must contain active-subtask labels only")
    counts = np.bincount(samples["label"].to_numpy(dtype=np.int64), minlength=num_classes)
    if np.any(counts == 0):
        raise ValueError(f"Every class needs training windows; missing class IDs: {np.flatnonzero(counts == 0).tolist()}. "
                         "Use more training episodes, a smaller stride, or a different kitchen split.")
    return torch.tensor(len(samples) / (num_classes * counts), dtype=torch.float32)


class CachedSubtaskDataset(Dataset):
    def __init__(self, samples, cache_paths, window_frames, num_classes=len(CLASS_NAMES)):
        if window_frames < 1:
            raise ValueError("Window must include at least one frame")
        if not samples["label"].isin(range(num_classes)).all():
            raise ValueError("Feature windows must contain active-subtask labels only")
        self.samples = samples.reset_index(drop=True).copy()
        self.offsets = np.arange(-(int(window_frames) - 1), 1, dtype=np.int64)
        self.cache_paths = {int(eid): cache_paths[int(eid)] for eid in set(self.samples["episode_id"])}
        self.features = OrderedDict()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples.iloc[index]
        episode_id, end_frame = int(row["episode_id"]), int(row["end_frame"])
        if episode_id not in self.features:
            self.features[episode_id] = np.load(self.cache_paths[episode_id], mmap_mode="r", allow_pickle=False)
        self.features.move_to_end(episode_id)
        if len(self.features) > 16:
            self.features.popitem(last=False)
        indices = np.maximum(end_frame + self.offsets, 0)
        return dict(features=torch.from_numpy(np.array(self.features[episode_id][indices],
                                                      dtype=np.float32, copy=True)),
                    label=torch.tensor(int(row["label"]), dtype=torch.long),
                    episode_id=episode_id, end_frame=end_frame)
