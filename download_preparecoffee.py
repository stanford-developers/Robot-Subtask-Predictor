import argparse
import json
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


DATASETS = {
    "pretrain": "https://utexas.box.com/shared/static/beg5nc516vyihz0gt0zwtn78zncmgt68.tar",
    "target": "https://utexas.box.com/shared/static/6h5x8zxnzdd20h9kz7h85mz1bfo3u1lv.tar",
}
CAMERAS = (
    "observation.images.robot0_agentview_left",
    "observation.images.robot0_agentview_right",
    "observation.images.robot0_eye_in_hand",
)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def dataset_status(root):
    try:
        info = json.loads((root / "meta/info.json").read_text())
        episodes = read_jsonl(root / "meta/episodes.jsonl")
        labels = read_jsonl(root / "meta/tasks.jsonl")
        if "PrepareCoffee" not in {entry["task"] for entry in labels}:
            return False, "metadata does not identify PrepareCoffee"
        if not episodes or len(episodes) != info["total_episodes"]:
            return False, "incomplete episode metadata"
        ids = [int(episode["episode_index"]) for episode in episodes]
        if len(set(ids)) != len(ids):
            return False, "duplicate episode IDs"
        if "annotation.human.subtask" not in info["features"]:
            return False, "missing subtask annotations"
        for episode_id in ids:
            fields = {
                "episode_index": episode_id,
                "episode_chunk": episode_id // int(info["chunks_size"]),
            }
            paths = [root / info["data_path"].format(**fields)]
            paths.extend(
                root / info["video_path"].format(video_key=camera, **fields)
                for camera in CAMERAS
            )
            paths.append(root / "extras" / f"episode_{episode_id:06d}" / "ep_meta.json")
            for path in paths:
                if not path.is_file() or path.stat().st_size == 0:
                    return False, f"missing or empty file: {path}"
        return True, f"{len(episodes)} episodes, {len(episodes) * len(CAMERAS)} videos"
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as error:
        return False, str(error)


def download_archive(url, destination):
    partial = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(1, 4):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "PrepareCoffee-downloader/1.0"})
            with urllib.request.urlopen(request, timeout=90) as response, partial.open("wb") as output:
                total = int(response.headers.get("Content-Length", 0))
                downloaded = 0
                last_update = 0
                while block := response.read(1024 * 1024):
                    output.write(block)
                    downloaded += len(block)
                    now = time.monotonic()
                    if now - last_update >= 1:
                        progress = f"{downloaded / 1_000_000:.1f} MB"
                        if total:
                            progress += f" / {total / 1_000_000:.1f} MB ({downloaded / total:.0%})"
                        print(f"\rDownloading {destination.name}: {progress}", end="", flush=True)
                        last_update = now
                print()
                if total and downloaded != total:
                    raise OSError(f"Incomplete download: received {downloaded} of {total} bytes")
            if not tarfile.is_tarfile(partial):
                raise ValueError(f"Download is not a TAR archive: {url}")
            partial.replace(destination)
            return
        except (OSError, urllib.error.URLError, ValueError) as error:
            if attempt == 3:
                raise RuntimeError(f"Download failed after {attempt} attempts: {error}") from error
            print(f"\nDownload attempt {attempt} failed: {error}. Retrying...", flush=True)
            time.sleep(attempt * 2)


def extract_archive(archive, destination):
    with tempfile.TemporaryDirectory(prefix=".preparecoffee-", dir=destination.parent) as folder:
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
        complete, reason = dataset_status(extracted)
        if not complete:
            raise ValueError(f"Extracted dataset is incomplete: {reason}")
        if destination.exists():
            for source in extracted.rglob("*"):
                target = destination / source.relative_to(extracted)
                if source.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                elif not target.exists() or target.stat().st_size == 0:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
        else:
            extracted.rename(destination)
    complete, reason = dataset_status(destination)
    if not complete:
        raise ValueError(f"Dataset needs attention at {destination}: {reason}")
    return reason


def ensure_dataset(root, split, url, check_only=False):
    directory = root / f"PrepareCoffee_{split}"
    destination = directory / "lerobot"
    archive = root / f"PrepareCoffee_{split}.tar"
    complete, reason = dataset_status(destination)
    if complete:
        print(f"{split}: already available ({reason})\n  {destination}")
        return True
    if check_only:
        print(f"{split}: missing or incomplete\n  {destination}")
        return False
    directory.mkdir(parents=True, exist_ok=True)
    if archive.is_file() and tarfile.is_tarfile(archive):
        print(f"{split}: reusing {archive.name}", flush=True)
    else:
        print(f"{split}: downloading official archive", flush=True)
        download_archive(url, archive)
    print(f"{split}: extracting {archive.name}", flush=True)
    reason = extract_archive(archive, destination)
    print(f"{split}: ready ({reason})\n  {destination}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Download and extract both PrepareCoffee human datasets.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent,
                        help="Directory for datasets and archives (default: script directory).")
    parser.add_argument("--check-only", action="store_true", help="Report availability without downloading or extracting.")
    parser.add_argument("--splits", nargs="+", choices=DATASETS, default=list(DATASETS),
                        help="Collections to download/check (default: both). Use --splits target for target only.")
    args = parser.parse_args()
    root = args.data_dir.expanduser().resolve()
    if not args.check_only:
        root.mkdir(parents=True, exist_ok=True)
    available = [ensure_dataset(root, split, DATASETS[split], args.check_only)
                 for split in dict.fromkeys(args.splits)]
    return 0 if all(available) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, tarfile.TarError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nDownload interrupted. Run the script again to retry.", file=sys.stderr)
        sys.exit(130)
