"""Download the ten selected RoboCasa365 human target datasets.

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
# Only target/composite/<task>/<date>/lerobot.tar entries are included.
DATASETS = {
    "PrepareCoffee": "6h5x8zxnzdd20h9kz7h85mz1bfo3u1lv",
    "KettleBoiling": "r3rwnzdw6caab3vivwv6uknl9sr8ru6j",
    "PreSoakPan": "krqwe33yytnrse06xchr5e41sap41xfv",
    "LoadDishwasher": "k1qxg8rgjs0le1cnv98xylysh9t0dd8z",
    "WashLettuce": "jmcowh1gtmshr52sc55p2ww265y97doh",
    "StackBowlsCabinet": "ifg8homjllollqodp7atye0mzq7bsazb",
    "SetUpCuttingStation": "pqckoqqbkthmoph3zm3vmmyq1st3owrh",
    "GetToastedBread": "zxh96llta6cdh9amc9wo2hbdu7u706q1",
    "SteamInMicrowave": "orr1n70ald5dsep2kpdfnxo7jogcjqls",
    "StoreLeftoversInBowl": "n69gzwudustsz0hc3txhqzhclnbpab6r",
}


def dataset_url(task):
    return f"https://utexas.box.com/shared/static/{DATASETS[task]}.tar"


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


def ensure_dataset(root, task, remove_archive=False):
    directory = root / f"{task}_target"
    destination = directory / "lerobot"
    archive = root / f"{task}_target.tar"
    complete, reason = dataset_status(destination, task)
    if complete:
        print(f"{task}: already available ({reason})\n  {destination}")
    else:
        directory.mkdir(parents=True, exist_ok=True)
        if archive.is_file() and tarfile.is_tarfile(archive):
            print(f"{task}: reusing {archive.name}", flush=True)
        else:
            print(f"{task}: downloading official target archive", flush=True)
            download_archive(dataset_url(task), archive)
        print(f"{task}: extracting and validating", flush=True)
        reason = extract_archive(archive, destination, task)
        print(f"{task}: ready ({reason})\n  {destination}")
    if remove_archive and archive.exists():
        archive.unlink()
        print(f"  Removed validated dataset's archive: {archive.name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent,
                        help="Dataset destination (default: script directory).")
    parser.add_argument("--tasks", nargs="+", choices=DATASETS, default=list(DATASETS),
                        help="Optional subset; defaults to all ten tasks.")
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
    for task in tasks:
        try:
            if args.dry_run:
                print(f"{task}\n  URL: {dataset_url(task)}\n  Destination: {root / (task + '_target') / 'lerobot'}")
            elif args.check_links:
                size = check_link(dataset_url(task))
                sizes.append(size)
                suffix = f"; archive {size / 1e9:.3f} GB" if size is not None else "; size unavailable"
                print(f"{task}: valid TAR header{suffix}", flush=True)
            elif args.check_only:
                complete, reason = dataset_status(root / f"{task}_target" / "lerobot", task)
                print(f"{task}: {'OK' if complete else 'MISSING/INCOMPLETE'} ({reason})")
                if not complete:
                    failures.append(task)
            else:
                ensure_dataset(root, task, args.remove_archives)
        except (OSError, ValueError, KeyError, tarfile.TarError, RuntimeError) as error:
            print(f"{task}: ERROR: {error}", file=sys.stderr, flush=True)
            failures.append(task)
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
