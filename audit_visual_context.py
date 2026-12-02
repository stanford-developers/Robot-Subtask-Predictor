"""Independent checkpoint inference rerun and cache/window checks (CPU only)."""
import hashlib
import json
from pathlib import Path
import os
os.environ.setdefault('TQDM_DISABLE','1')
import numpy as np
import pandas as pd
import torch
import cv2
from PIL import Image
from torch.utils.data import DataLoader
from subtask_recognition.data import CachedSubtaskDataset, class_weights, load_dataset
from subtask_recognition.training import load_temporal_checkpoint, run_epoch
from subtask_recognition.model import load_image_encoder

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/visual_context'


def main():
    torch.set_num_threads(14)
    # Check every video header against annotations, not only the five benchmark videos.
    dataset=load_dataset(ROOT/'PrepareCoffee_target/lerobot',check_videos=True)
    assert len(dataset.episodes)==514 and dataset.table.n_frames.sum()==279534
    # Batches can contain later frames during caching. Frozen eval-mode ResNet
    # must not let their content affect the current frame through batch statistics.
    encoder,transform,_=load_image_encoder(torch.device('cpu'))
    assert not any(p.requires_grad for p in encoder.parameters())
    assert not any(module.training for module in encoder.modules())
    capture=cv2.VideoCapture(str(dataset.episodes[0].video_paths[0]))
    images=[]
    try:
        for _ in range(16):
            ok,bgr=capture.read();assert ok
            images.append(transform(Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))))
    finally:
        capture.release()
    original=torch.stack(images);changed=original.clone();changed[1:]=0
    buffers={name:value.clone() for name,value in encoder.named_buffers()}
    with torch.inference_mode():
        first=encoder(original)[0];second=encoder(changed)[0]
    torch.testing.assert_close(first,second,rtol=0,atol=0)
    assert all(torch.equal(value,buffers[name]) for name,value in encoder.named_buffers())
    encoder_check=dict(passed=True,episode_id=0,camera='agentview_left',batch_size=16,
        altered_frames=list(range(1,16)),current_frame=0,max_abs_feature_difference=float((first-second).abs().max()),
        batch_normalization_buffers_unchanged=True,all_encoder_parameters_frozen=True)
    del encoder,images,original,changed,buffers,first,second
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
    report=dict(checkpoint_inference=checks,passed=True,video_headers_checked=1542,encoder_causality=encoder_check,
        checkpoint_sha256={row['checkpoint']:hashlib.sha256((ROOT/row['checkpoint']).read_bytes()).hexdigest()
            for row in json.loads((OUT/'experiment_index.json').read_text())})
    (OUT/'inference_audit.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
