"""CPU-only PrepareCoffee progression baselines. No encoder is instantiated."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from subtask_recognition.data import CLASS_NAMES, load_dataset, make_windows, split_episodes
from subtask_recognition.training import metrics_from_confusion


def _labels(values, n_classes):
    values = np.asarray(values)
    if (values.ndim != 1 or not np.isfinite(values).all()
            or np.any(values != np.floor(values)) or np.any(values < 0) or np.any(values >= n_classes)):
        raise ValueError('Labels must be a one-dimensional array of active class IDs')
    return values.astype(np.int64)


def _times(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Times must be finite, nonnegative and one-dimensional')
    return values


def fit_time_bins(times, labels, width, n_classes=3):
    """Unweighted training-endpoint frequencies; empty/unseen bins use global prior."""
    if width <= 0 or not np.isfinite(width):
        raise ValueError('Bin width must be finite and positive')
    times, labels = _times(times), _labels(labels, n_classes)
    if len(times) == 0 or len(times) != len(labels):
        raise ValueError('Need nonempty aligned nonnegative times')
    bins = np.floor(times / width).astype(int)
    counts = np.zeros((bins.max() + 1, n_classes), dtype=int)
    np.add.at(counts, (bins, labels), 1)
    prior = np.bincount(labels, minlength=n_classes) / len(labels)
    probabilities = np.tile(prior, (len(counts), 1))
    occupied = counts.sum(axis=1) > 0
    probabilities[occupied] = counts[occupied] / counts[occupied].sum(axis=1, keepdims=True)
    return dict(width=float(width), probabilities=probabilities, prior=prior, counts=counts)


def predict_time_bins(model, times):
    bins = np.floor(_times(times) / model['width']).astype(int)
    probabilities = np.tile(model['prior'], (len(bins), 1))
    valid = (bins >= 0) & (bins < len(model['probabilities']))
    probabilities[valid] = model['probabilities'][bins[valid]]
    return probabilities


def score(actual, predicted, n_classes=3):
    actual, predicted = _labels(actual, n_classes), _labels(predicted, n_classes)
    if len(actual) != len(predicted):
        raise ValueError('Actual and predicted labels must have equal length')
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(confusion, (actual, predicted), 1)
    metrics = metrics_from_confusion(confusion)
    return dict(support=int(confusion.sum()), confusion_matrix=confusion.tolist(),
                **{('class_support' if k == 'support' else k): v.tolist() if isinstance(v, np.ndarray) else v
                   for k, v in metrics.items()})


def episode_segments(episode_id, labels, fps):
    labels = np.asarray(labels)
    starts = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1]
    stops = np.r_[starts[1:], len(labels)]
    segments = [dict(episode_id=episode_id, label=int(labels[a]), start_frame=int(a),
                     stop_frame=int(b), start_seconds=float(a / fps), duration_seconds=float((b-a) / fps))
                for a, b in zip(starts, stops)]
    transitions = [dict(episode_id=episode_id, frame=int(b), timestamp=float(b / fps),
                        previous_label=int(labels[b-1]), next_label=int(labels[b]))
                   for b in starts[1:] if labels[b-1] >= 0 and labels[b] >= 0]
    return segments, transitions


def transition_distances(frames, transition_frames, fps):
    frames, transitions = np.asarray(frames), np.asarray(transition_frames)
    if not len(transitions):
        return np.full(len(frames), np.inf)
    return np.min(np.abs(frames[:, None] - transitions[None, :]), axis=1) / fps


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def run(root, output, widths):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(root, check_videos=False)
    episodes, split_ids = split_episodes(dataset.table, 6, 2, 42)
    expected_pairs = {'train': [1, 3, 4, 6, 7, 8], 'val': [5, 10], 'test': [2, 9]}
    for split, pairs in expected_pairs.items():
        actual = set(map(tuple, episodes.loc[episodes.split == split, ['layout_id', 'style_id']].to_numpy()))
        if actual != {(i, i) for i in pairs}:
            raise ValueError(f'Unexpected {split} kitchen assignment: {actual}')
    if dataset.fps != 20 or len(episodes) != 514 or episodes.n_frames.sum() != 279534:
        raise ValueError('Dataset does not match documented target collection')
    samples = make_windows(dataset, episodes, 10)
    segments, transitions = [], []
    for eid, episode in dataset.episodes.items():
        seg, trans = episode_segments(eid, episode.labels, dataset.fps)
        segments.extend(seg)
        transitions.extend(trans)
    segments, transitions = pd.DataFrame(segments), pd.DataFrame(transitions)
    identity = episodes[['episode_id', 'split', 'layout_id', 'style_id']]
    segments = segments.merge(identity, on='episode_id', validate='many_to_one')
    transitions = transitions.merge(identity, on='episode_id', validate='many_to_one')
    samples['transition_distance_seconds'] = np.inf
    for eid, group in samples.groupby('episode_id'):
        frames = transitions.loc[transitions.episode_id == eid, 'frame'].to_numpy()
        samples.loc[group.index, 'transition_distance_seconds'] = transition_distances(group.end_frame, frames, dataset.fps)
    samples['near_transition'] = samples.transition_distance_seconds <= 1.0
    parts = {s: samples.loc[samples.split == s].copy() for s in split_ids}
    train, val = parts['train'], parts['val']
    prior = np.bincount(train.label, minlength=3) / len(train)
    candidates = []
    for width in sorted(set(widths)):
        model = fit_time_bins(train.timestamp, train.label, width)
        metrics = score(val.label, predict_time_bins(model, val.timestamp).argmax(axis=1))
        candidates.append(dict(bin_width_seconds=width, **{k: metrics[k] for k in ['accuracy', 'macro_f1', 'support']}))
    selection = pd.DataFrame(candidates)
    best = selection.sort_values(['macro_f1', 'bin_width_seconds'], ascending=[False, True]).iloc[0]
    model = fit_time_bins(train.timestamp, train.label, best.bin_width_seconds)
    results, summaries, class_rows = {}, [], []
    for name in ['majority', 'elapsed_time']:
        results[name] = {}
        for split in ['val', 'test']:
            data = parts[split].copy()
            probabilities = (np.tile(prior, (len(data), 1)) if name == 'majority'
                             else predict_time_bins(model, data.timestamp))
            data['predicted'] = probabilities.argmax(axis=1)
            for c in range(3):
                data[f'probability_{c}'] = probabilities[:, c]
            results[name][split] = {}
            for region, subset in [('all', data), ('within_1s', data.loc[data.near_transition]),
                                   ('outside_1s', data.loc[~data.near_transition])]:
                metrics = score(subset.label, subset.predicted)
                results[name][split][region] = metrics
                summaries.append(dict(model=name, split=split, region=region,
                                      **{k: metrics[k] for k in ['support', 'accuracy', 'macro_f1']}))
                for c, label in enumerate(CLASS_NAMES):
                    class_rows.append(dict(model=name, split=split, region=region, label=c, subtask=label,
                        precision=metrics['precision'][c], recall=metrics['recall'][c],
                        f1=metrics['per_class_f1'][c], support=metrics['class_support'][c]))
                pd.DataFrame(metrics['confusion_matrix'], index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
                    output / f'{name}_{split}_{region}_confusion.csv')
            data.to_csv(output / f'{name}_{split}_predictions.csv', index=False)
    counts = {s: len(p) for s, p in parts.items()}
    metadata_bytes = b''.join((root / 'meta' / f).read_bytes() for f in ['info.json', 'tasks.jsonl', 'episodes.jsonl'])
    verification = dict(episodes=len(episodes), frames=int(episodes.n_frames.sum()), fps=dataset.fps,
        raw_to_class=dataset.raw_to_class,
        completion_frames=sum(int((e.labels < 0).sum()) for e in dataset.episodes.values()),
        endpoint_counts=counts, milestone_counts={'train':15372,'val':5447,'test':5302},
        milestone_counts_match=counts == {'train':15372,'val':5447,'test':5302},
        metadata_sha256=hashlib.sha256(metadata_bytes).hexdigest(),
        source='https://utexas.box.com/shared/static/6h5x8zxnzdd20h9kz7h85mz1bfo3u1lv.tar',
        python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
        selected_bin_width_seconds=model['width'], candidate_bin_widths_seconds=sorted(set(widths)),
        seed=42, stride_frames=10, transition_radius_seconds=1.0,
        tie_break='lowest class ID; smallest bin width on equal validation macro-F1',
        empty_bin_policy='training global class prior; no test fitting',
        dataset_root=str(root.resolve()))
    verification['packages'] = {p: importlib.metadata.version(p) for p in
        ['numpy','pandas','pyarrow','torch','torchvision','opencv-python','matplotlib','tqdm']}
    verification['device'] = 'cpu; no model or encoder instantiated'
    verification['annotation_parquet_schema'] = str(pq.read_schema(next((root/'data').rglob('*.parquet'))))
    verification['input_sha256'] = {str(path.relative_to(root)).replace('\\','/'): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob('*')) if path.is_file() and path.suffix in {'.parquet', '.json', '.jsonl'}}
    archive = root.parent.parent / 'PrepareCoffee_target.tar'
    if archive.is_file():
        digest = hashlib.sha256()
        with archive.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        verification['archive'] = dict(bytes=archive.stat().st_size, sha256=digest.hexdigest())
    verification['annotation_dictionary'] = [json.loads(line) for line in (root/'meta/tasks.jsonl').read_text().splitlines() if line.strip()]
    write_json(output / 'verification.json', verification)
    write_json(output / 'metrics.json', results)
    write_json(output / 'time_model.json', {k: v.tolist() if isinstance(v, np.ndarray) else v for k,v in model.items()})
    summary = pd.DataFrame(summaries)
    summary.to_csv(output/'summary.csv', index=False)
    pd.DataFrame(class_rows).to_csv(output/'per_class.csv', index=False)
    selection.to_csv(output/'validation_bin_selection.csv', index=False)
    episodes.to_csv(output/'episode_splits.csv', index=False)
    samples.to_csv(output/'window_manifest.csv', index=False)
    segments.to_csv(output/'subtask_segments.csv', index=False)
    transitions.to_csv(output/'active_transitions.csv', index=False)
    active = segments.loc[segments.label >= 0]
    active.groupby(['split','label']).duration_seconds.describe().to_csv(output/'duration_summary.csv')
    transitions.groupby(['split','previous_label','next_label']).timestamp.describe().to_csv(output/'transition_summary.csv')
    centers = (np.arange(len(model['probabilities'])) + 0.5) * model['width']
    curves = pd.DataFrame({'bin_center_seconds': centers, 'training_support': model['counts'].sum(axis=1)})
    fig, ax = plt.subplots(figsize=(9,4))
    occupied = model['counts'].sum(axis=1) > 0
    for c in range(3):
        curves[f'probability_{c}'] = model['probabilities'][:,c]
        ax.step(centers[occupied], model['probabilities'][occupied,c], where='mid', label=['Pick','Place','Press'][c])
    ax.set(xlabel='Elapsed time (seconds)', ylabel='Training subtask probability', ylim=(0,1))
    ax.set_title('Occupied training bins only; empty bins use global prior')
    ax.legend(); fig.tight_layout(); fig.savefig(output/'time_probabilities.png'); plt.close(fig)
    curves.to_csv(output/'time_probabilities.csv', index=False)
    fig, axes = plt.subplots(1,3, figsize=(12,4))
    for c, ax in enumerate(axes):
        for split in ['train','val','test']:
            ax.hist(active.loc[(active.label==c)&(active.split==split), 'duration_seconds'],
                    bins=np.linspace(0, active.loc[active.label==c, 'duration_seconds'].max()+.05, 31),
                    histtype='step', label=split)
        ax.set(title=['Pick','Place','Press'][c], xlabel='Segment duration (seconds)', ylabel='Segments')
        ax.legend()
    fig.tight_layout(); fig.savefig(output/'durations.png'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4))
    test = summary.loc[(summary.split=='test') & (summary.region!='all')]
    for i,name in enumerate(['majority','elapsed_time']):
        rows = test.loc[test.model==name]
        ax.bar(np.arange(2)+i*.35, rows.macro_f1, width=.35, label=name)
        for j,row in enumerate(rows.itertuples()):
            ax.text(j+i*.35,row.macro_f1+.01,f'n={row.support}', ha='center', fontsize=8)
    ax.set(xticks=[.175,1.175], xticklabels=['Within 1 second','Outside 1 second'], ylabel='Test macro-F1', ylim=(0,1))
    ax.legend(); fig.tight_layout(); fig.savefig(output/'transition_performance.png'); plt.close(fig)
    print(json.dumps({k:v for k,v in verification.items() if k != 'input_sha256'}, indent=2))
    print(summary.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('PrepareCoffee_target/lerobot'))
    parser.add_argument('--output', type=Path, default=Path('results/temporal_baselines'))
    parser.add_argument('--bin-widths', nargs='+', type=float, default=[0.25,0.5,1,2,3,5,10,20])
    args = parser.parse_args()
    run(args.data_root, args.output, args.bin_widths)
