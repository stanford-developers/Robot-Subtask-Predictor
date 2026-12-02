"""Bounded visual feasibility benchmark using unchanged project implementation."""
import ctypes
import argparse
from ctypes import wintypes
import gc
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'subtask_recognition').is_dir())
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from subtask_recognition.data import load_dataset, split_episodes, make_windows, CachedSubtaskDataset, class_weights
from subtask_recognition.features import FeatureCache
from subtask_recognition.model import load_image_encoder, TemporalSubtaskClassifier
from subtask_recognition.training import run_epoch


class Counters(ctypes.Structure):
    _fields_ = [('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)] + [(x,ctypes.c_size_t) for x in
        ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
         'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]


def memory():
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    handle = ctypes.windll.kernel32.GetCurrentProcess()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(handle,ctypes.byref(counters),counters.cb):
        raise ctypes.WinError()
    return dict(rss_bytes=counters.WorkingSetSize, lifetime_peak_rss_bytes=counters.PeakWorkingSetSize,
                private_commit_bytes=counters.PagefileUsage)


class Monitor:
    def __enter__(self):
        self.stop = threading.Event()
        self.initial = memory()
        self.peak_rss = self.initial['rss_bytes']
        self.peak_commit = self.initial['private_commit_bytes']
        def sample():
            while not self.stop.wait(.2):
                current = memory()
                self.peak_rss = max(self.peak_rss,current['rss_bytes'])
                self.peak_commit = max(self.peak_commit,current['private_commit_bytes'])
        self.thread = threading.Thread(target=sample,daemon=True)
        self.thread.start()
        self.start = time.perf_counter()
        self.cpu = time.process_time()
        return self

    def __exit__(self,*args):
        self.seconds = time.perf_counter()-self.start
        self.cpu_seconds = time.process_time()-self.cpu
        self.stop.set(); self.thread.join()
        self.final = memory()

    def result(self):
        return dict(wall_seconds=self.seconds,cpu_seconds=self.cpu_seconds,
                    average_busy_cpu_cores=self.cpu_seconds/self.seconds,
                    sampled_peak_rss_bytes=max(self.peak_rss,self.final['rss_bytes']),
                    sampled_peak_private_commit_bytes=max(self.peak_commit,self.final['private_commit_bytes']),
                    initial_memory=self.initial,final_memory=self.final)


class Progress:
    def __init__(self):
        self.images=0;self.last=time.perf_counter()
    def update(self,n):
        self.images+=n
        if time.perf_counter()-self.last>25:
            print('Extraction images completed in this episode:',self.images,flush=True)
            self.last=time.perf_counter()


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--cache-root',type=Path,default=ROOT/'feature_cache',help='Use a fresh directory for a new measured run; cache hits are refused')
parser.add_argument('--output',type=Path,default=ROOT/'results/visual_feasibility')
args = parser.parse_args()
out = args.output
out.mkdir(parents=True,exist_ok=True)
report = dict(torch=str(torch.__version__),device='cpu',threads=torch.get_num_threads(),
              interop_threads=torch.get_num_interop_threads(),mkldnn=torch.backends.mkldnn.is_available(),
              image_batch_size=16,selection='training-only length ranks at 10,30,50,70,90 percent',
              memory_measurement='Windows process working set and private commit sampled every 0.2s; peak working set also lifetime high-water mark',episodes=[],gru=[])
def save():
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')

dataset = load_dataset(ROOT/'PrepareCoffee_target/lerobot',check_videos=False)
table,ids = split_episodes(dataset.table,6,2,42)
train = table.loc[table.split=='train'].sort_values(['n_frames','episode_id']).reset_index(drop=True)
selected = [int(train.iloc[round(q*(len(train)-1))].episode_id) for q in [.1,.3,.5,.7,.9]]
report['selected_episode_ids'] = selected
print('Selected',train.loc[train.episode_id.isin(selected)].to_dict('records'),flush=True)
report['preexisting_feature_arrays'] = [str(p) for p in args.cache_root.rglob('*.npy')] if args.cache_root.exists() else []
with Monitor() as setup:
    encoder,transform,weights = load_image_encoder(torch.device('cpu'))
    with torch.inference_mode():
        encoder(torch.zeros(16,3,224,224))
report['encoder_setup_and_synthetic_warmup'] = setup.result()
cache = FeatureCache(dataset,'preparecoffee_target',args.cache_root,encoder,transform,weights,
                     torch.device('cpu'),batch_size=16)
cache.directory.mkdir(parents=True,exist_ok=True)
report['cache_directory'] = str(cache.directory); report['cache_spec'] = cache.spec
save()
for eid in selected:
    if cache.is_valid(eid):
        raise RuntimeError('Selected episode already cached; refusing to time a cache hit as extraction')
    print('Starting full three-camera episode',eid,flush=True)
    with Monitor() as measured:
        cache.extract(eid,Progress())
    valid = cache.is_valid(eid)
    n = len(dataset.episodes[eid].labels)
    row = dict(episode_id=eid,frames=n,camera_images=3*n,valid_cache=valid,
               feature_file_bytes=cache.paths(eid)[0].stat().st_size,**measured.result())
    row['images_per_second'] = 3*n/row['wall_seconds']
    row['timesteps_per_second'] = n/row['wall_seconds']
    report['episodes'].append(row);save();print(json.dumps(row),flush=True)
total_images = sum(r['camera_images'] for r in report['episodes'])
total_seconds = sum(r['wall_seconds'] for r in report['episodes'])
report['extraction_summary'] = dict(images=total_images,wall_seconds=total_seconds,
    images_per_second=total_images/total_seconds,total_collection_images=279534*3,
    full_collection_seconds=279534*3/(total_images/total_seconds),
    full_collection_seconds_at_fastest_episode=279534*3/max(r['images_per_second'] for r in report['episodes']),
    full_collection_seconds_at_slowest_episode=279534*3/min(r['images_per_second'] for r in report['episodes']),
    full_feature_array_bytes=279534*1536*2,
    sampled_peak_rss_bytes=max(r['sampled_peak_rss_bytes'] for r in report['episodes']))
save()
del encoder;gc.collect()
# Bounded throughput probes only: five optimizer batches and five evaluation batches per window.
# Uses actual cached windows and unchanged run_epoch; no fit loop/checkpoints/test evaluation.
samples = make_windows(dataset,table,10)
training_samples = samples.loc[(samples.split=='train') & samples.episode_id.isin(selected)]
weights_tensor = class_weights(samples.loc[samples.split=='train'])
paths = {eid:cache.paths(eid)[0] for eid in selected}
for length in [1,100]:
    windows = CachedSubtaskDataset(training_samples,paths,length)
    subset = Subset(windows,np.linspace(0,len(windows)-1,320,dtype=int).tolist())
    loader = DataLoader(subset,batch_size=64,num_workers=0,shuffle=False)
    model = TemporalSubtaskClassifier(hidden_size=32,num_layers=1,dropout=.5)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    with Monitor() as measured_train:
        run_epoch(model,loader,weights_tensor,torch.device('cpu'),optimizer,description=f'Bounded GRU T={length} training probe')
    with Monitor() as measured_eval:
        run_epoch(model,loader,weights_tensor,torch.device('cpu'),description=f'Bounded GRU T={length} inference probe')
    row = dict(window_frames=length,hidden_size=32,num_layers=1,dropout=.5,batch_size=64,
               probe_samples=320,optimizer_batches=5,eval_batches=5,
               parameters=sum(p.numel() for p in model.parameters()),
               training=measured_train.result(),evaluation=measured_eval.result(),
               input_batch_bytes=64*length*1536*4,
               estimated_train_plus_validation_seconds_per_epoch=measured_train.seconds/320*15372+measured_eval.seconds/320*5447)
    row['estimated_20_epoch_seconds'] = row['estimated_train_plus_validation_seconds_per_epoch']*20
    row['estimated_final_test_seconds'] = measured_eval.seconds/320*5302
    report['gru'].append(row); save(); print('GRU',json.dumps(row),flush=True)
    del model,optimizer,windows,loader,subset;gc.collect()
print('BENCHMARK COMPLETE',json.dumps(report['extraction_summary']),flush=True)
