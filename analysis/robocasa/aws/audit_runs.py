from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from pathlib import Path
import csv
import hashlib
import json

parser = ArgumentParser(description="Verify saved test predictions and align endpoints across timing runs.")
parser.add_argument("runs", type=Path, nargs="?", default=Path("runs"))
root = parser.parse_args().runs


def read_csv(p):
    with p.open(newline='') as source:
        return list(csv.DictReader(source))


def metrics(rows, labels):
    confusion = Counter(rows)
    actual = Counter()
    predicted = Counter()
    for (a, p), count in confusion.items():
        actual[a] += count
        predicted[p] += count
    n = sum(confusion.values())
    acc = sum(confusion[c, c] for c in labels) / n
    f1 = sum(2 * confusion[c, c] / max(1, actual[c] + predicted[c]) for c in labels) / len(labels)
    return dict(windows=n, accuracy=acc, macro_f1=f1, class_support=len(actual))


runs = {}
probs = {}
for cfg_path in sorted(root.glob('*/run_config.json')):
    folder = cfg_path.parent
    cfg = json.loads(cfg_path.read_text())
    experiment = cfg.get('experiment', cfg)
    dataset = experiment.get('dataset_split') or ('pretrain' if 'pretrain' in experiment.get('dataset_id', '') else 'target')
    arch = cfg.get('architecture', 'gru')
    classes = cfg.get('model', {}).get('num_classes') or len(experiment.get('class_names') or [])
    if classes != 30 or experiment.get('smoke_test'):
        continue
    test = folder / 'test_metrics.json'
    predictions = folder / 'test_predictions.csv'
    if not test.is_file() or not predictions.is_file():
        runs[folder.name] = dict(incomplete=True, arch=arch, dataset=dataset)
        continue
    class_names = experiment.get('class_names') or [r['class_name'] for r in read_csv(folder/'class_vocabulary.csv')]
    classes = len(class_names)
    rows = read_csv(predictions)
    output = {(int(r['episode_id']), int(r['end_frame'])):(int(r['actual']), int(r['predicted'])) for r in rows}
    if len(output)!=len(rows):
        raise ValueError(f'Duplicate endpoints in {folder.name}')
    assert all(0 <= c < classes for row in output.values() for c in row)
    scores = metrics(output.values(), range(classes))
    saved = json.loads(test.read_text())
    for key in ('windows','accuracy','macro_f1'):
        assert abs(scores[key]-saved[key]) < 1e-7, (folder.name, key, scores[key], saved[key])
    history = read_csv(folder/'history.csv')
    best = max(history, key=lambda r: float(r['val_macro_f1']))
    val_span = history[history.index(best):]
    history_summary = {key: {k: float(row[k]) for k in ('epoch','train_loss','val_loss','train_accuracy','val_accuracy','train_macro_f1','val_macro_f1')} for key,row in (
        ('first',history[0]), ('peaked_f1',best), ('final',history[-1]), ('lowest_val_loss',min(history,key=lambda r: float(r['val_loss'])))
    )}
    manifest = Counter(r['split'] for r in read_csv(folder/'window_manifest.csv'))
    assert manifest['test']==scores['windows']
    timing = {k: v for k,v in experiment.items() if ('stride' in k or 'window' in k or 'history' in k or k=='fps') and not isinstance(v,(list,dict))}
    window = experiment.get('effective_window_seconds', experiment.get('window_seconds'))
    if window is None and timing.get('history_mode')!='full':
        frame_count = experiment.get('history_frames',experiment.get('frames_per_window'))
        window = frame_count/experiment['fps'] if frame_count else None
    if timing.get('history_mode')=='full':
        window='full'
    stride = experiment.get('effective_stride_seconds', experiment.get('requested_stride_seconds'))
    if stride is None:
        stride = experiment.get('stride_seconds')
    if stride is None and experiment.get('stride_frames'):
        stride = experiment['stride_frames']/experiment['fps']
    runs[folder.name] = dict(
        arch=arch, dataset=dataset, timing=timing, window=window, stride=stride,
        metrics=scores, history=history_summary, manifest=dict(manifest), val_loss_peak_after_best=max(float(r['val_loss']) for r in val_span),
        training=cfg.get('training',{}), model=cfg.get('model',{}),
        class_names=class_names, checkpoint_modified_utc=(folder/'best_model.pt').stat().st_mtime,
        dataset_fingerprint=experiment.get('dataset_fingerprint'),
        split_sha=hashlib.sha256((folder/'episode_splits.csv').read_bytes()).hexdigest(),
    )
    probs[folder.name]=output

pairs = []
for a,b in combinations(probs,2):
    x,y = runs[a],runs[b]
    if x['dataset'] != y['dataset'] or x['split_sha'] != y['split_sha'] or x['class_names'] != y['class_names']:
        continue
    if x['arch'] != y['arch'] and (x['window']!=y['window'] or x['stride']!=y['stride']):
        continue
    if x['arch']==y['arch'] and x['window']!=y['window'] and x['stride']!=y['stride']:
        continue
    first, second = probs[a],probs[b]
    matched = first.keys() & second.keys()
    assert matched and all(first[k][0]==second[k][0] for k in matched)
    m1 = metrics((first[k] for k in matched), range(len(x['class_names'])))
    m2 = metrics((second[k] for k in matched), range(len(y['class_names'])))
    labels_for_episode = Counter(k[0] for k in matched)
    pairs.append(dict(a=a,b=b,matched_episodes=len(labels_for_episode),metrics_a=m1,metrics_b=m2,
                      diff_accuracy=m2['accuracy']-m1['accuracy'],diff_macro_f1=m2['macro_f1']-m1['macro_f1']))
print(json.dumps({'runs':runs,'pairs':pairs},indent=2))
