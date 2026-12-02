"""Independent checkpoint inference rerun and cache/window checks (CPU only)."""
import hashlib
import json
from pathlib import Path
import os
os.environ.setdefault('TQDM_DISABLE','1')
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from subtask_recognition.data import CachedSubtaskDataset, class_weights, load_dataset
from subtask_recognition.training import load_temporal_checkpoint, run_epoch

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/visual_context'


def main():
    torch.set_num_threads(14)
    # Check every video header against annotations, not only the five benchmark videos.
    dataset=load_dataset(ROOT/'PrepareCoffee_target/lerobot',check_videos=True)
    assert len(dataset.episodes)==514 and dataset.table.n_frames.sum()==279534
    samples=pd.read_csv(OUT/'window_manifest.csv')
    features=pd.read_csv(OUT/'feature_manifest.csv')
    paths={int(row.episode_id):ROOT/row.path for row in features.itertuples()}
    weights=class_weights(samples.loc[samples.split=='train'])
    checks=[]
    for row in json.loads((OUT/'experiment_index.json').read_text()):
        window=int(row['model'].split('T')[1]);seed=row['seed'];tag=f'seed{seed}_T{window}'
        model,checkpoint=load_temporal_checkpoint(ROOT/row['checkpoint'],'cpu')
        assert not model.training and not model.gru.bidirectional
        for split in ['val','test']:
            selected=samples.loc[samples.split==split]
            windows=CachedSubtaskDataset(selected,paths,window)
            # Independently check exact source indices across early, middle and late endpoints.
            for i in sorted(set([0,1,len(windows)//2,len(windows)-1])):
                example=windows[i];source=selected.iloc[i]
                values=np.load(paths[int(source.episode_id)],mmap_mode='r')
                expected_indices=np.clip(np.arange(source.end_frame-window+1,source.end_frame+1),0,None).astype(int)
                np.testing.assert_array_equal(example['features'].numpy(),values[expected_indices].astype(np.float32))
            metrics=run_epoch(model,DataLoader(windows,batch_size=64,shuffle=False,num_workers=0),weights,'cpu')
            original=pd.read_csv(OUT/tag/f'{split}_predictions.csv')
            pd.testing.assert_frame_equal(metrics['predictions'],original,check_dtype=False,atol=1e-7,rtol=1e-7)
            original_metrics=json.loads((OUT/tag/f'{split}_overall.json').read_text())
            for key in ['accuracy','macro_f1','loss']:
                np.testing.assert_allclose(metrics[key],original_metrics[key],rtol=1e-7,atol=1e-7)
            if split=='val':
                np.testing.assert_allclose(metrics['macro_f1'],checkpoint['validation_metrics']['macro_f1'],atol=1e-14)
            checks.append(dict(tag=tag,split=split,rows=len(original),matched=True))
            print('Independently reproduced',tag,split,len(original),flush=True)
        del model
    report=dict(checkpoint_inference=checks,passed=True,video_headers_checked=1542,
        checkpoint_sha256={row['checkpoint']:hashlib.sha256((ROOT/row['checkpoint']).read_bytes()).hexdigest()
            for row in json.loads((OUT/'experiment_index.json').read_text())})
    (OUT/'inference_audit.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
