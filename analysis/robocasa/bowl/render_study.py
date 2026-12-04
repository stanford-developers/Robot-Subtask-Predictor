"""Render the frozen episode cohort in parallel using the recorded simulator states."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context
import os

from .replay_pair import render_pair
from .settings import COHORT, ROOT


def dispatch(workers):
    roster = json.loads(COHORT.read_text())["selection"]
    jobs = []
    for collection, rows in roster.items():
        for row in rows:
            name = f"episode_{int(row['local_episode_id']):06d}"
            source = ROOT / "episodes" / collection / name
            output = ROOT / "videos" / collection / name
            if not (output / "complete.json").is_file():
                jobs.append((f"{collection}/{name}", source, output))

    ROOT.mkdir(parents=True, exist_ok=True)
    completed = ROOT / "rendering-done"
    completed.unlink(missing_ok=True)
    failed = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        pending = {pool.submit(render_pair, source, output): name for name, source, output in jobs}
        for future in as_completed(pending):
            name = pending[future]
            try:
                future.result()
            except Exception as error:
                failed[name] = str(error).split(". Valid names:")[0]
                print(f"{name}: {failed[name]}", flush=True)

    (ROOT / "render-failures.json").write_text(json.dumps(failed, indent=2) + "\n")
    completed.touch()
    if failed:
        raise SystemExit(f"Rendering finished with {len(failed)} failed pairs.")
    print(f"Rendered {len(jobs)} new pairs.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    dispatch(args.workers)
