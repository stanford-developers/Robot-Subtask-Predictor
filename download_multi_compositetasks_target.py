"""Download eight selected RoboCasa365 tasks, human pretraining and target data.

The historical filename is retained. Default output is
<data-dir>/<pretrain|target>/<TaskName>/lerobot/ (16 datasets in total).

Requires Python 3.9+ and only the standard library. Keep download_preparecoffee.py
beside this file: its existing streaming downloader is reused.
"""

import argparse
import json
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from download_preparecoffee import CAMERAS, download_archive, read_jsonl


# Official registry: https://github.com/robocasa/robocasa/blob/main/
# robocasa/models/assets/box_links/box_links_ds.json (checked 2026-11-16).
# Both pretrain/composite and target/composite lerobot.tar entries are included.
DATASETS = {
    "LoadDishwasher": {"pretrain": "8kz74wy4atopdlghj0broqu3fwixqs3b",
                       "target": "k1qxg8rgjs0le1cnv98xylysh9t0dd8z"},
    "WashLettuce": {"pretrain": "5lwd8syx0wrim6jz8g4km267s7bsvsyz",
                    "target": "jmcowh1gtmshr52sc55p2ww265y97doh"},
    "KettleBoiling": {"pretrain": "kd5n5f2n026z8v9rroxkx5rek6zqnicw",
                      "target": "r3rwnzdw6caab3vivwv6uknl9sr8ru6j"},
    "PrepareCoffee": {"pretrain": "beg5nc516vyihz0gt0zwtn78zncmgt68",
                      "target": "6h5x8zxnzdd20h9kz7h85mz1bfo3u1lv"},
    "PreSoakPan": {"pretrain": "1xlv8w13i4vgmp3jht3zfv3gzlrcaeie",
                   "target": "krqwe33yytnrse06xchr5e41sap41xfv"},
    "GetToastedBread": {"pretrain": "0wluf4r2skmp6c3nach7ylajtkg3auof",
                        "target": "zxh96llta6cdh9amc9wo2hbdu7u706q1"},
    "DeliverStraw": {"pretrain": "l16sxw1kzwyr20cdp4ajp2qvrzfcdwi1",
                     "target": "tza1gj7kvysu3b7v7pe3ccsi4by8qkey"},
    "RinseSinkBasin": {"pretrain": "nudgium0aqxihejjjarla8jovh07y82i",
                       "target": "blk33oaca11933xgre1sxemmtluo46eo"},
}
SPLITS = ("pretrain", "target")


def dataset_url(task, split="target"):
    return f"https://utexas.box.com/shared/static/{DATASETS[task][split]}.tar"


def dataset_paths(root, task, split):
    directory = root / split / task
    return directory / "lerobot", root / split / f"{task}.tar"


def dataset_status(root, task):
    """Check metadata, subtask labels, and every expected nonempty episode file.

    This checks structure, not full video decoding or Parquet contents.
    """
    try:
        info = json.loads((root / "meta/info.json").read_text())
        episodes = read_jsonl(root / "meta/episodes.jsonl")
        labels = read_jsonl(root / "meta/tasks.jsonl")
        if task not in {entry["task"] for entry in labels}:
            return False, f"metadata does not identify {task}"
        if not episodes or len(episodes) != info["total_episodes"]:
            return False, "incomplete episode metadata"
        ids = [int(episode["episode_index"]) for episode in episodes]
        if len(set(ids)) != len(ids) or min(ids) < 0:
            return False, "duplicate or negative episode IDs"
        if "annotation.human.subtask" not in info["features"]:
            return False, "missing subtask annotations"
        chunks_size = int(info["chunks_size"])
        if chunks_size <= 0:
            return False, "invalid chunks_size"
        for episode_id in ids:
            fields = dict(episode_index=episode_id, episode_chunk=episode_id // chunks_size)
            paths = [root / info["data_path"].format(**fields)]
            paths.extend(root / info["video_path"].format(video_key=camera, **fields)
                         for camera in CAMERAS)
            paths.append(root / "extras" / f"episode_{episode_id:06d}" / "ep_meta.json")
            for path in paths:
                if not path.resolve().is_relative_to(root.resolve()):
                    return False, f"metadata path escapes dataset: {path}"
                if not path.is_file() or path.stat().st_size == 0:
                    return False, f"missing or empty file: {path}"
        return True, f"{len(episodes)} episodes, {len(episodes) * len(CAMERAS)} videos"
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        return False, str(error)


def check_link(url):
    """Read only a 512-byte TAR header, even if the server ignores Range."""
    request = urllib.request.Request(url, headers={
        "User-Agent": "RoboCasa-target-downloader/1.0",
        "Range": "bytes=0-511",
        "Accept-Encoding": "identity",
    })
    with urllib.request.urlopen(request, timeout=60) as response:
        header = response.read(512)
        tarfile.TarInfo.frombuf(header, encoding="utf-8", errors="surrogateescape")
        content_range = response.headers.get("Content-Range", "")
        size = content_range.rsplit("/", 1)[-1] if content_range else None
        if not content_range and response.status == 200:
            size = response.headers.get("Content-Length")
        return int(size) if size and size.isdigit() else None


def extract_archive(archive, destination, task):
    with tempfile.TemporaryDirectory(prefix=".target-extract-", dir=destination.parent) as folder:
        staging = Path(folder).resolve()
        with tarfile.open(archive) as bundle:
            members = bundle.getmembers()
            for member in members:
                path = (staging / member.name).resolve()
                if not path.is_relative_to(staging) or not (member.isfile() or member.isdir()):
                    raise ValueError(f"Unsupported archive entry: {member.name}")
            if hasattr(tarfile, "data_filter"):
                bundle.extractall(staging, members=members, filter="data")
            else:
                bundle.extractall(staging, members=members)
        extracted = staging / "lerobot"
        complete, reason = dataset_status(extracted, task)
        if not complete:
            raise ValueError(f"Extracted dataset is incomplete: {reason}")
        if destination.exists():
            # Repair all files from the validated archive, including stale metadata.
            shutil.copytree(extracted, destination, dirs_exist_ok=True)
        else:
            extracted.rename(destination)
    complete, reason = dataset_status(destination, task)
    if not complete:
        raise ValueError(f"Dataset needs attention at {destination}: {reason}")
    return reason


def ensure_dataset(root, task, remove_archive=False, split="target"):
    destination, archive = dataset_paths(root, task, split)
    directory = destination.parent
    complete, reason = dataset_status(destination, task)
    if complete:
        print(f"{task}: already available ({reason})\n  {destination}")
    else:
        directory.mkdir(parents=True, exist_ok=True)
        if archive.is_file() and tarfile.is_tarfile(archive):
            print(f"{task}: reusing {archive.name}", flush=True)
        else:
            print(f"{task}: downloading official {split} archive", flush=True)
            download_archive(dataset_url(task, split), archive)
        print(f"{task}: extracting and validating", flush=True)
        reason = extract_archive(archive, destination, task)
        print(f"{task}: ready ({reason})\n  {destination}")
    if remove_archive and archive.exists():
        archive.unlink()
        print(f"  Removed validated dataset's archive: {archive.name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "robocasa_data",
                        help="Dataset destination (default: robocasa_data beside this script).")
    parser.add_argument("--tasks", nargs="+", choices=DATASETS, default=list(DATASETS),
                        help="Optional subset; defaults to all eight tasks.")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS),
                        help="Download pretrain, target, or both (default: both).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print URLs and paths; no network or writes.")
    mode.add_argument("--check-links", action="store_true", help="Probe 512 bytes per archive; no dataset downloads or writes.")
    mode.add_argument("--check-only", action="store_true", help="Validate local datasets; no network or writes.")
    parser.add_argument("--remove-archives", action="store_true",
                        help="Delete TAR files only after the corresponding dataset validates.")
    args = parser.parse_args(argv)
    if args.remove_archives and (args.dry_run or args.check_links or args.check_only):
        parser.error("--remove-archives is only available when downloading")
    root = args.data_dir.expanduser().resolve()
    failures = []
    sizes = []
    tasks = list(dict.fromkeys(args.tasks))
    splits = list(dict.fromkeys(args.splits))
    for task, split in ((task, split) for task in tasks for split in splits):
        label = f"{task}/{split}"
        destination, _ = dataset_paths(root, task, split)
        try:
            if args.dry_run:
                print(f"{label}\n  URL: {dataset_url(task, split)}\n  Destination: {destination}")
            elif args.check_links:
                size = check_link(dataset_url(task, split))
                sizes.append(size)
                suffix = f"; archive {size / 1e9:.3f} GB" if size is not None else "; size unavailable"
                print(f"{label}: valid TAR header{suffix}", flush=True)
            elif args.check_only:
                complete, reason = dataset_status(destination, task)
                print(f"{label}: {'OK' if complete else 'MISSING/INCOMPLETE'} ({reason})")
                if not complete:
                    failures.append(label)
            else:
                print(f"Processing {label}", flush=True)
                ensure_dataset(root, task, args.remove_archives, split=split)
        except (OSError, ValueError, KeyError, tarfile.TarError, RuntimeError) as error:
            print(f"{label}: ERROR: {error}", file=sys.stderr, flush=True)
            failures.append(label)
    if sizes and all(size is not None for size in sizes) and not failures:
        print(f"Total archive size: {sum(sizes) / 1e9:.3f} GB")
    if failures:
        print(f"Failed: {', '.join(failures)}. Rerun to retry; completed datasets are reused.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Rerun to retry; complete datasets and archives are reused.", file=sys.stderr)
        sys.exit(130)
