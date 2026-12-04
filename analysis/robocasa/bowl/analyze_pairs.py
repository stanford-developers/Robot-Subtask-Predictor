"""Summarize paired bowl effects and bootstrap whole recorded episodes."""

import csv
import json

import numpy as np


from ..paths import OUTPUT
from .settings import CHECKPOINTS, COHORT, ROOT


TIMINGS = ((2, 2), (5, 5), (8, 8), (.5, 2), (.5, 5), (.5, 8), (.5, .5))
BOOTSTRAPS = 4000


def episode_counts(data, classes, pairs):
    truth = data["target"]
    predicted = data["predicted"]
    labels = truth[:, None] == classes
    guesses = predicted[:, :, :, None] == classes
    tp = (guesses & labels).sum(axis=2)
    fp = (guesses & ~labels).sum(axis=2)
    fn = (~guesses & labels).sum(axis=2)
    support = np.stack((tp, fp, fn), axis=-1)
    shared = []
    for a, b in pairs:
        both_right = (predicted[0, a] == truth) & (predicted[0, b] == truth)
        shared.append([both_right.sum(), ((predicted[1, a] != truth) & both_right).sum(),
                       ((predicted[1, b] != truth) & both_right).sum()])
    return support, np.asarray(shared)


def macro_f1(counts):
    tp, fp, fn = (counts[..., i] for i in range(3))
    denominator = 2 * tp + fp + fn
    return 100 * np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float),
                           where=denominator != 0).mean(axis=-1)


def resample(kitchens, cluster, seed=420):
    rng = np.random.default_rng(seed)
    membership = np.array(kitchens)
    groups = [np.flatnonzero(membership == key) for key in sorted(set(kitchens))]
    replicas = np.zeros((BOOTSTRAPS, len(kitchens)), dtype=np.int16)
    if cluster:
        draws = rng.multinomial(len(groups), np.ones(len(groups)) / len(groups), size=BOOTSTRAPS)
        for i, members in enumerate(groups):
            replicas[:, members] = draws[:, i, None]
    else:
        for members in groups:
            replicas[:, members] = rng.multinomial(len(members), np.ones(len(members)) / len(members), size=BOOTSTRAPS)
    return replicas


def group_summary(name, records, pairs, cluster=False):
    count = np.array([record["count"] for record in records], dtype=float)
    clean_and_bowl = macro_f1(count.sum(axis=0))
    drops = clean_and_bowl[0] - clean_and_bowl[1]
    boot_weights = resample([r["kitchen"] for r in records], cluster)
    bootstrap = macro_f1(np.tensordot(boot_weights, count, axes=(1, 0)))
    bootstrap_drops = bootstrap[:, 0] - bootstrap[:, 1]
    shared = np.array([r["shared"] for r in records]).sum(axis=0)
    n_endpoints = sum(r["endpoints"] for r in records)
    visible = sum(r["visible"] for r in records)
    for i, ((stride, window), (pretrain, target)) in enumerate(zip(TIMINGS, pairs, strict=True)):
        delta = drops[target] - drops[pretrain]
        interval = np.percentile(bootstrap_drops[:, target] - bootstrap_drops[:, pretrain], (2.5, 97.5))
        denominator, pretrain_errors, target_errors = shared[i]
        result = {
            "evaluation_collection": name, "stride_seconds": stride, "window_seconds": window,
            "episodes": len(records), "kitchens": len({r["kitchen"] for r in records}),
            "labeled_endpoints": n_endpoints, "bowl_visible_endpoints": visible,
            "pretrain_clean_f1": clean_and_bowl[0, pretrain], "pretrain_bowl_f1": clean_and_bowl[1, pretrain],
            "pretrain_drop_pp": drops[pretrain], "target_clean_f1": clean_and_bowl[0, target],
            "target_bowl_f1": clean_and_bowl[1, target], "target_drop_pp": drops[target],
            "target_minus_pretrain_drop_pp": delta,
            "extra_drop_ci_lower_pp": interval[0], "extra_drop_ci_upper_pp": interval[1],
            "shared_clean_correct": denominator,
            "pretrain_errors_on_shared_correct_pct": 100 * pretrain_errors / denominator if denominator else "",
            "target_errors_on_shared_correct_pct": 100 * target_errors / denominator if denominator else "",
        }
        yield result


def main():
    roster = json.loads(COHORT.read_text())["selection"]
    run_configs = json.loads(CHECKPOINTS.read_text())
    class_names = json.loads((ROOT / "class-names.json").read_text())
    classes = np.array([i for i, s in enumerate(class_names) if s.startswith("PrepareCoffee: ")])
    assert len(classes) == 3
    model_index = {(r["dataset"], r["stride"], r["window"]): i for i, r in enumerate(run_configs)}
    pairs = [(model_index["pretrain", *timing], model_index["target", *timing]) for timing in TIMINGS]
    rows, exclusions = [], []
    for collection, episodes in roster.items():
        records = []
        for episode in episodes:
            episode_name = f"episode_{int(episode['local_episode_id']):06d}"
            path = ROOT / "predictions" / collection / f"{episode_name}.npz"
            if not path.exists():
                exclusions.append(f"{collection}/{episode_name}")
                continue
            with np.load(path, allow_pickle=False) as data:
                counts, shared = episode_counts(data, classes, pairs)
                records.append(dict(count=counts, shared=shared, endpoints=len(data["frames"]),
                                    visible=int(np.count_nonzero(data["visibility"] >= 4)),
                                    kitchen=f"{episode['layout_id']}/{episode['style_id']}"))
        if records:
            rows.extend(group_summary(collection, records, pairs, cluster=collection == "pretrain"))
            if collection == "target":
                for kitchen in sorted({r["kitchen"] for r in records}):
                    rows.extend(group_summary(f"target kitchen {kitchen}", [r for r in records if r["kitchen"] == kitchen], pairs))
        print(f"{collection}: {len(records)} of {len(episodes)} selected episodes scored")
    if exclusions:
        raise ValueError(f"Missing {len(exclusions)} paired scores. First missing episode: {exclusions[0]}")
    if not rows:
        raise ValueError("No completed paired predictions")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    destination = OUTPUT / "preparecoffee-bowl-gru-robustness.csv"
    with destination.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, np.floating) else v for k, v in row.items()})
    for row in rows:
        if row["evaluation_collection"] not in ("pretrain", "target"):
            continue
        print(f"{row['evaluation_collection']:8} {row['stride_seconds']:3g}/{row['window_seconds']:3g} "
              f"{row['pretrain_drop_pp']:+6.2f} {row['target_drop_pp']:+6.2f} "
              f"extra target drop {row['target_minus_pretrain_drop_pp']:+6.2f} "
              f"[{row['extra_drop_ci_lower_pp']:+6.2f}, {row['extra_drop_ci_upper_pp']:+6.2f}]")


if __name__ == "__main__":
    main()
