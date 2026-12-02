"""Resumable CPU execution of the preregistered T=1/10/100 comparison.

Uses the original encoder, cache, window dataset, GRU and fitting functions.
No fitting decision uses held-out test scores. See docs/visual_context_research.md.
"""
import argparse
import ctypes
from ctypes import wintypes
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

os.environ.setdefault('TQDM_DISABLE', '1')
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from subtask_recognition.data import (CLASS_NAMES, CachedSubtaskDataset, class_weights,
    load_dataset, make_windows, split_episodes)
from subtask_recognition.features import FeatureCache
from subtask_recognition.model import load_image_encoder
from subtask_recognition.training import (TrainingConfig, fit_temporal_model,
    load_matching_checkpoint, run_epoch)
from temporal_baselines import score

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'results/visual_context'
RUNS = ROOT / 'runs/visual_context'


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


class MemoryStatus(ctypes.Structure):
    _fields_ = [('length', wintypes.DWORD), ('load', wintypes.DWORD)] + [
        (name, ctypes.c_ulonglong) for name in ['total_phys','avail_phys','total_page','avail_page',
            'total_virtual','avail_virtual','avail_extended']]


def memory_status():
    if os.name != 'nt':
        return {}
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return dict(available_ram_bytes=status.avail_phys, memory_load_percent=status.load)


def log(event, **values):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    row = dict(utc=datetime.now(timezone.utc).isoformat(), event=event, **values)
    with (OUTPUT/'execution.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, allow_nan=False) + '\n')
    print(json.dumps(row), flush=True)


def baseline_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT/'results/temporal_baselines').iterdir()) if p.is_file()}


def signed_transition_frames(frames, boundaries):
    """Distance to nearest active boundary; ties go to the earlier boundary."""
    frames, boundaries = np.asarray(frames, dtype=np.int64), np.asarray(boundaries, dtype=np.int64)
    if len(boundaries) == 0:
        return np.full(len(frames), np.inf)
    differences = frames[:, None] - boundaries[None, :]
    return differences[np.arange(len(frames)), np.abs(differences).argmin(axis=1)].astype(float)


def region_masks(rows):
    distance = rows.signed_transition_seconds.to_numpy()
    return {'all': np.ones(len(rows), dtype=bool), 'within_1s': np.abs(distance)<=1,
            'outside_1s': np.abs(distance)>1, 'before_1s': (distance>=-1)&(distance<0),
            'after_1s': (distance>=0)&(distance<=1)}


def endpoint_protocol(dataset):
    episodes, ids = split_episodes(dataset.table, 6, 2, 42)  # Split seed NEVER follows training seed.
    samples = make_windows(dataset, episodes, 10)
    saved = pd.read_csv(ROOT/'results/temporal_baselines/window_manifest.csv')
    keys = ['split','episode_id','end_frame','timestamp','label']
    pd.testing.assert_frame_equal(samples[keys].reset_index(drop=True), saved[keys].reset_index(drop=True),
                                  check_dtype=False, atol=1e-10, rtol=0)
    assert samples.groupby('split').size().to_dict() == {'train':15372,'val':5447,'test':5302}
    pd.testing.assert_frame_equal(episodes, pd.read_csv(ROOT/'results/temporal_baselines/episode_splits.csv'),
                                  check_dtype=False, atol=1e-10, rtol=0)
    samples['signed_transition_seconds'] = np.inf
    for eid, group in samples.groupby('episode_id'):
        labels = dataset.episodes[int(eid)].labels
        changes = np.flatnonzero((labels[1:] != labels[:-1]) & (labels[1:]>=0) & (labels[:-1]>=0)) + 1
        samples.loc[group.index,'signed_transition_seconds'] = signed_transition_frames(group.end_frame,changes)/dataset.fps
    np.testing.assert_allclose(np.abs(samples.signed_transition_seconds), saved.transition_distance_seconds)
    return episodes, ids, samples


def extract_all(dataset, batch_size):
    encoder, transform, weights = load_image_encoder(torch.device('cpu'))
    cache = FeatureCache(dataset,'preparecoffee_target',ROOT/'feature_cache',encoder,transform,weights,
                         torch.device('cpu'),batch_size=batch_size)
    if cache.key != '0175499eb9c3c340':
        raise ValueError(f'Unexpected cache key {cache.key}; diagnose environment before extracting a second cache')
    cache.directory.mkdir(parents=True,exist_ok=True)
    paths, completed_frames, newly_encoded, reused = {}, 0, 0, 0
    started = time.perf_counter()
    total_frames = sum(len(e.labels) for e in dataset.episodes.values())
    all_ids = sorted(dataset.episodes)
    # Validate existing arrays fully before declaring them reusable.
    valid_ids = {eid for eid in all_ids if cache.is_valid(eid)}
    remaining_frames = sum(len(dataset.episodes[eid].labels) for eid in all_ids if eid not in valid_ids)
    log('extraction_start', cache=str(cache.directory), valid_existing=len(valid_ids),
        remaining_episodes=len(all_ids)-len(valid_ids),remaining_camera_images=remaining_frames*3,
        threads=torch.get_num_threads(),batch_size=cache.batch_size,**memory_status())
    for index,eid in enumerate(all_ids):
        n = len(dataset.episodes[eid].labels)
        if eid in valid_ids:
            reused += 1
            paths[eid] = cache.paths(eid)[0]
            completed_frames += n
            continue
        for attempt in range(1,4):
            episode_start = time.perf_counter()
            class Progress:
                count = 0
                last = time.perf_counter()
                def update(self,amount):
                    self.count += amount
                    if time.perf_counter()-self.last >= 30:
                        elapsed = time.perf_counter()-started
                        done = newly_encoded+self.count
                        log('extraction_progress',episode_id=eid,episode_images=self.count,
                            completed_episodes=len(paths),images_per_second=done/elapsed,
                            eta_seconds=max(0,(remaining_frames*3-done)/(done/elapsed)),**memory_status())
                        self.last = time.perf_counter()
            try:
                cache.extract(eid,Progress())  # .partial.npy + atomic rename; never overwrite a valid cache.
                if not cache.is_valid(eid):
                    raise RuntimeError('Completed cache failed validation')
                elapsed = time.perf_counter()-episode_start
                newly_encoded += n*3
                paths[eid] = cache.paths(eid)[0]
                completed_frames += n
                log('episode_complete',episode_id=eid,frames=n,seconds=elapsed,
                    images_per_second=n*3/elapsed,completed_episodes=len(paths),
                    total_episodes=len(all_ids),attempt=attempt,batch_size=cache.batch_size,**memory_status())
                break
            except Exception as error:
                log('extraction_failure',episode_id=eid,attempt=attempt,error=repr(error),traceback=traceback.format_exc())
                if attempt==3:
                    raise
                if isinstance(error,MemoryError) or 'memory' in str(error).lower():
                    cache.batch_size = max(1,cache.batch_size//2)
                gc.collect()
                time.sleep(2)
    manifest = []
    for eid,path in sorted(paths.items()):
        if not cache.is_valid(eid):
            raise RuntimeError(f'Final cache audit failed: {eid}')
        manifest.append(dict(episode_id=eid,frames=len(dataset.episodes[eid].labels),path=str(path.relative_to(ROOT)),
            bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    pd.DataFrame(manifest).to_csv(OUTPUT/'feature_manifest.csv',index=False)
    atomic_json(OUTPUT/'feature_extraction.json',dict(cache_key=cache.key,spec=cache.spec,episodes=len(paths),
        frames=completed_frames,new_images=newly_encoded,reused_episodes=reused,seconds=time.perf_counter()-started,
        final_batch_size=cache.batch_size))
    log('extraction_complete',episodes=len(paths),reused=reused,new_images=newly_encoded,seconds=time.perf_counter()-started)
    del encoder
    gc.collect()
    return paths, cache


def loaders(samples, paths, window, config):
    result = {}
    for split in ['train','val','test']:
        windows = CachedSubtaskDataset(samples.loc[samples.split==split], paths, window)
        result[split] = DataLoader(windows,batch_size=config.batch_size,shuffle=split=='train',num_workers=0,
            generator=torch.Generator().manual_seed(config.seed) if split=='train' else None)
    return result


def fit_one(dataset, ids, samples, paths, cache, window, seed):
    config = TrainingConfig(epochs=20,batch_size=64,learning_rate=.001,weight_decay=.001,hidden_size=32,
        gru_layers=1,dropout=.5,gradient_clip_norm=1.,patience=5,min_f1_improvement=1e-4,seed=seed)
    experiment = dict(dataset_id='preparecoffee_target',dataset_fingerprint=cache.spec['dataset_fingerprint'],
        class_names=list(CLASS_NAMES),raw_to_class=dataset.raw_to_class,smoke_test=False,
        fps=dataset.fps,camera_keys=cache.spec['camera_keys'],frames_per_window=window,
        effective_stride_seconds=.5,effective_window_seconds=window/dataset.fps,
        episode_ids=ids,feature_cache_keys={'PrepareCoffee':cache.key},split_seed=42,
        endpoint_manifest_sha256=hashlib.sha256((ROOT/'results/temporal_baselines/window_manifest.csv').read_bytes()).hexdigest())
    tag = f'seed{seed}_T{window}'
    marker = RUNS/tag/'completed.json'
    weights = class_weights(samples.loc[samples.split=='train'])
    loaded = loaders(samples,paths,window,config)
    start = time.perf_counter()
    if marker.exists():
        record = json.loads(marker.read_text())
        checkpoint = ROOT/record['checkpoint']
        model, selected = load_matching_checkpoint(checkpoint,experiment,'cpu',dict(input_size=1536,
            hidden_size=32,num_layers=1,num_classes=3,dropout=.5))
        if selected['run_config']['training'] != asdict(config):
            raise ValueError('Completed checkpoint has different training settings')
        history = pd.read_csv(checkpoint.parent/'history.csv')
        log('reuse_completed_experiment',tag=tag,checkpoint=str(checkpoint))
    else:
        log('training_start',tag=tag,config=asdict(config),experiment=experiment)
        model,history,checkpoint = fit_temporal_model(loaded['train'],loaded['val'],weights,config,
            experiment,RUNS/tag,torch.device('cpu'))
        record = dict(tag=tag,seed=seed,window_frames=window,checkpoint=str(checkpoint.relative_to(ROOT)),
                      training_seconds=time.perf_counter()-start)
        atomic_json(marker,record)
        model,selected = load_matching_checkpoint(checkpoint,experiment,'cpu')
    destination = OUTPUT/tag
    destination.mkdir(parents=True,exist_ok=True)
    history.to_csv(destination/'history.csv',index=False)
    atomic_json(destination/'configuration.json',dict(checkpoint=str(checkpoint.relative_to(ROOT)),
        selected_epoch=selected['epoch'],run_config=selected['run_config'],training_seconds=record['training_seconds'],
        parameters=sum(p.numel() for p in model.parameters())))
    for split in ['val','test']:
        metrics = run_epoch(model,loaded[split],weights,torch.device('cpu'),description=f'{tag} {split}')
        predictions = metrics['predictions']
        predictions.to_csv(destination/f'{split}_predictions.csv',index=False)
        atomic_json(destination/f'{split}_overall.json',{k:metrics[k] for k in ['loss','accuracy','macro_f1']})
    log('experiment_complete',tag=tag,selected_epoch=selected['epoch'],checkpoint=str(checkpoint),
        training_seconds=record['training_seconds'])
    del loaded,model
    gc.collect()
    return record


def consolidate(samples):
    """Recompute baseline and visual region metrics on exactly the same endpoints."""
    summary,classes,index = [],[],[]
    sources = [(name,None,ROOT/'results/temporal_baselines',f'{name}_{{split}}_predictions.csv')
        for name in ['majority','elapsed_time']]
    for directory in sorted(OUTPUT.glob('seed*_T*')):
        if (directory/'configuration.json').exists() and (directory/'test_predictions.csv').exists():
            cfg=json.loads((directory/'configuration.json').read_text())
            seed=int(directory.name.split('_')[0][4:]);window=cfg['run_config']['frames_per_window']
            sources.append((f'visual_T{window}',seed,directory,'{split}_predictions.csv'))
            index.append(dict(model=f'visual_T{window}',seed=seed,**cfg))
    for name,seed,directory,pattern in sources:
        output = directory if seed is not None else OUTPUT/name
        output.mkdir(parents=True,exist_ok=True)
        all_metrics = {}
        for split in ['val','test']:
            predictions = pd.read_csv(directory/pattern.format(split=split))
            if 'label' in predictions:
                predictions = predictions.rename(columns={'label':'actual'})
            columns=['episode_id','end_frame','actual','predicted','probability_0','probability_1','probability_2']
            predictions=predictions[columns]
            expected=samples.loc[samples.split==split,['episode_id','end_frame','label','timestamp','signed_transition_seconds']]
            joined=expected.merge(predictions,on=['episode_id','end_frame'],validate='one_to_one',how='outer',indicator=True)
            assert len(joined)==len(expected) and (joined._merge=='both').all()
            np.testing.assert_array_equal(joined.label,joined.actual)
            np.testing.assert_allclose(joined.filter(like='probability_').sum(axis=1),1,atol=1e-6)
            np.testing.assert_array_equal(joined.predicted,joined.filter(like='probability_').to_numpy().argmax(axis=1))
            joined.drop(columns='_merge').to_csv(output/f'{split}_predictions_with_regions.csv',index=False)
            all_metrics[split]={}
            for region,mask in region_masks(joined).items():
                subset=joined.loc[mask]
                scores=score(subset.actual,subset.predicted)
                all_metrics[split][region]=scores
                summary.append(dict(model=name,seed=seed,split=split,region=region,
                    **{k:scores[k] for k in ['support','accuracy','macro_f1']}))
                for c,label in enumerate(CLASS_NAMES):
                    classes.append(dict(model=name,seed=seed,split=split,region=region,class_id=c,subtask=label,
                        support=scores['class_support'][c],precision=scores['precision'][c],
                        recall=scores['recall'][c],f1=scores['per_class_f1'][c]))
                pd.DataFrame(scores['confusion_matrix'],index=CLASS_NAMES,columns=CLASS_NAMES).to_csv(
                    output/f'{split}_{region}_confusion.csv')
        atomic_json(output/'region_metrics.json',all_metrics)
    pd.DataFrame(summary).to_csv(OUTPUT/'comparison.csv',index=False)
    pd.DataFrame(classes).to_csv(OUTPUT/'per_class.csv',index=False)
    atomic_json(OUTPUT/'experiment_index.json',index)
    frame=pd.DataFrame(summary)
    aggregated=frame.loc[frame.seed.notna()].groupby(['model','split','region']).agg(
        seeds=('seed','nunique'),accuracy_mean=('accuracy','mean'),accuracy_std=('accuracy','std'),
        macro_f1_mean=('macro_f1','mean'),macro_f1_std=('macro_f1','std'),support=('support','first')).reset_index()
    aggregated.to_csv(OUTPUT/'seed_summary.csv',index=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['all','extract','train','summarize'],default='all')
    parser.add_argument('--threads',type=int,default=14)
    parser.add_argument('--image-batch-size',type=int,default=16)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    original=baseline_hashes()
    if os.name=='nt':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # Inhibit idle system sleep during authorized run.
    log('execution_start',arguments=vars(args),torch=str(torch.__version__),baseline_hashes=original)
    try:
        dataset=load_dataset(ROOT/'PrepareCoffee_target/lerobot',check_videos=False)
        episodes,ids,samples=endpoint_protocol(dataset)
        episodes.to_csv(OUTPUT/'episode_splits.csv',index=False)
        samples.to_csv(OUTPUT/'window_manifest.csv',index=False)
        atomic_json(OUTPUT/'protocol.json',dict(windows=[1,10,100],primary_seed=42,stretch_seeds=[43,44],
            split_seed=42,device='cpu',stride_frames=10,transition_radius_seconds=1,
            before='-1 <= signed distance < 0 seconds',after='0 <= signed distance <= 1 second',
            transition='nearest changed active label boundary; ties earlier; completion boundaries excluded',
            stretch_rule='After primary runs: training wall time < 2 hours and available physical RAM >= 512 MiB',
            baseline_hashes=original,threads=args.threads))
        log('endpoint_alignment_verified',counts=samples.groupby('split').size().to_dict())
        if args.stage=='summarize':
            consolidate(samples)
            return
        if args.stage in ['all','extract']:
            paths,cache=extract_all(dataset,args.image_batch_size)
        else:
            encoder,transform,weights=load_image_encoder(torch.device('cpu'))
            cache=FeatureCache(dataset,'preparecoffee_target',ROOT/'feature_cache',encoder,transform,weights,'cpu')
            paths={eid:cache.paths(eid)[0] for eid in dataset.episodes if cache.is_valid(eid)}
            assert len(paths)==len(dataset.episodes),'Extraction incomplete'
            del encoder
        if args.stage=='extract':
            return
        primary=[]
        for window in [1,10,100]:
            primary.append(fit_one(dataset,ids,samples,paths,cache,window,42))
            consolidate(samples)
        resource=memory_status()
        stretch=sum(r['training_seconds'] for r in primary)<7200 and resource.get('available_ram_bytes',2**30)>=512*2**20
        log('stretch_decision',execute=stretch,primary_training_seconds=sum(r['training_seconds'] for r in primary),**resource)
        if stretch:
            for seed in [43,44]:
                for window in [1,10,100]:
                    fit_one(dataset,ids,samples,paths,cache,window,seed)
                    consolidate(samples)
        if original!=baseline_hashes():
            raise RuntimeError('Original temporal baseline files changed')
        log('execution_complete',session_seconds=time.perf_counter()-started,baseline_files_unchanged=True)
        atomic_json(OUTPUT/'completion.json',dict(session_seconds=time.perf_counter()-started,
            stretch_executed=stretch,baseline_files_unchanged=True,finished_utc=datetime.now(timezone.utc).isoformat()))
    except BaseException as error:
        log('execution_failure',error=repr(error),traceback=traceback.format_exc(),session_seconds=time.perf_counter()-started)
        raise
    finally:
        if os.name=='nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=='__main__':
    main()
