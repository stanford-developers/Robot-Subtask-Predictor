"""Focused causal-window tests plus independent checks of completed research runs."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from subtask_recognition.data import CachedSubtaskDataset
from subtask_recognition.model import TemporalSubtaskClassifier
from visual_context_experiment import signed_transition_frames, region_masks
from test_baseline_audit import independent_scores

RESULTS=Path('results/visual_context')


class VisualProtocolTests(unittest.TestCase):
    def test_exact_window_indices_and_start_padding(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'features.npy'
            values=np.repeat(np.arange(120,dtype=np.float16)[:,None],1536,axis=1)
            np.save(path,values)
            samples=pd.DataFrame([dict(episode_id=0,end_frame=f,label=1) for f in [0,10,110]])
            for length in [1,10,100]:
                data=CachedSubtaskDataset(samples,{0:path},length)
                for i,end in enumerate(samples.end_frame):
                    batch=data[i]
                    expected=np.maximum(np.arange(end-length+1,end+1),0)
                    np.testing.assert_array_equal(batch['features'][:,0],expected)
                    self.assertEqual(batch['features'].dtype,torch.float32)
                    self.assertEqual(batch['features'].shape,(length,1536))
                    self.assertEqual(int(batch['label']),1)
                del data  # Close Windows memory maps before temporary-directory cleanup.

    def test_future_cached_rows_cannot_influence_prediction(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'features.npy'
            samples=pd.DataFrame([dict(episode_id=0,end_frame=10,label=0)])
            values=np.random.default_rng(10).normal(size=(30,1536)).astype(np.float16)
            model=TemporalSubtaskClassifier(hidden_size=32,dropout=.5).eval()
            self.assertFalse(model.gru.bidirectional)
            for length in [1,10,100]:
                np.save(path,values)
                data=CachedSubtaskDataset(samples,{0:path},length)
                with torch.inference_mode():
                    original=model(data[0]['features'][None])
                del data
                changed=values.copy();changed[11:]=999
                np.save(path,changed)
                data=CachedSubtaskDataset(samples,{0:path},length)
                with torch.inference_mode():
                    np.testing.assert_array_equal(original,model(data[0]['features'][None]))
                del data

    def test_signed_regions_boundary_and_tie_convention(self):
        distance=signed_transition_frames([29,30,49,50,70,71],[50])/20
        np.testing.assert_array_equal(distance,[-1.05,-1,-.05,0,1,1.05])
        masks=region_masks(pd.DataFrame({'signed_transition_seconds':distance}))
        self.assertEqual(np.flatnonzero(masks['before_1s']).tolist(),[1,2])
        self.assertEqual(np.flatnonzero(masks['after_1s']).tolist(),[3,4])
        np.testing.assert_array_equal(masks['within_1s'],masks['before_1s']|masks['after_1s'])
        self.assertEqual(signed_transition_frames([20],[10,30]).tolist(),[10])
        self.assertTrue(np.isinf(signed_transition_frames([0],[])[0]))


@unittest.skipUnless((RESULTS/'completion.json').exists(),'Full visual experiment not yet complete')
class CompletedVisualAudit(unittest.TestCase):
    def test_baseline_preservation_and_cache_integrity(self):
        protocol=json.loads((RESULTS/'protocol.json').read_text())
        for name,digest in protocol['baseline_hashes'].items():
            self.assertEqual(hashlib.sha256((Path('results/temporal_baselines')/name).read_bytes()).hexdigest(),digest)
        manifest=pd.read_csv(RESULTS/'feature_manifest.csv')
        self.assertEqual(len(manifest),514)
        self.assertEqual(manifest.frames.sum(),279534)
        for row in manifest.itertuples():
            path=Path(row.path)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),row.sha256)
            values=np.load(path,mmap_mode='r',allow_pickle=False)
            self.assertEqual(values.shape,(row.frames,1536))
            self.assertEqual(values.dtype,np.float16)
            self.assertTrue(np.isfinite(values).all())

    def test_checkpoint_selection_and_fixed_splits(self):
        episodes=pd.read_csv('results/temporal_baselines/episode_splits.csv')
        expected_ids={s:episodes.loc[episodes.split==s,'episode_id'].tolist() for s in ['train','val','test']}
        index=json.loads((RESULTS/'experiment_index.json').read_text())
        completion=json.loads((RESULTS/'completion.json').read_text())
        expected_seeds=[42,43,44] if completion['stretch_executed'] else [42]
        self.assertEqual({(row['seed'],row['model']) for row in index},
            {(seed,f'visual_T{window}') for seed in expected_seeds for window in [1,10,100]})
        for row in index:
            checkpoint=torch.load(row['checkpoint'],map_location='cpu',weights_only=True)
            config=checkpoint['run_config']
            self.assertEqual(config['episode_ids'],expected_ids)
            self.assertEqual(config['split_seed'],42)
            self.assertEqual(config['frames_per_window'],int(row['model'].split('T')[1]))
            self.assertEqual(config['training'],dict(epochs=20,batch_size=64,learning_rate=.001,
                weight_decay=.001,hidden_size=32,gru_layers=1,dropout=.5,gradient_clip_norm=1.,
                patience=5,min_f1_improvement=1e-4,seed=row['seed']))
            history=pd.read_csv(RESULTS/f"seed{row['seed']}_T{config['frames_per_window']}"/'history.csv')
            best=-1.;epoch=None;stale=0
            for record in history.itertuples():
                if record.val_macro_f1>best+1e-4:
                    best=record.val_macro_f1;epoch=record.epoch;stale=0
                else:
                    stale+=1
                self.assertLessEqual(stale,5)
            self.assertTrue(len(history)==20 or stale==5)
            self.assertEqual(epoch,checkpoint['epoch'])
            self.assertAlmostEqual(best,checkpoint['validation_metrics']['macro_f1'])

    def test_independent_prediction_metrics_every_region(self):
        summary=pd.read_csv(RESULTS/'comparison.csv')
        for directory in list(RESULTS.glob('seed*_T*'))+[RESULTS/'majority',RESULTS/'elapsed_time']:
            if not (directory/'region_metrics.json').exists():
                continue
            metrics=json.loads((directory/'region_metrics.json').read_text())
            for split in ['val','test']:
                rows=pd.read_csv(directory/f'{split}_predictions_with_regions.csv')
                self.assertEqual(len(rows),5447 if split=='val' else 5302)
                self.assertFalse(rows.duplicated(['episode_id','end_frame']).any())
                distances=rows.signed_transition_seconds.to_numpy()
                independent_masks={'all':np.ones(len(rows),dtype=bool),'within_1s':np.abs(distances)<=1,
                    'outside_1s':np.abs(distances)>1,'before_1s':(distances>=-1)&(distances<0),
                    'after_1s':(distances>=0)&(distances<=1)}
                for region,mask in independent_masks.items():
                    independent=independent_scores(rows.actual[mask],rows.predicted[mask])
                    for key,value in independent.items():
                        np.testing.assert_allclose(value,metrics[split][region][key],atol=1e-14)
                    if directory.name.startswith('seed'):
                        seed=int(directory.name.split('_')[0][4:]);name='visual_'+directory.name.split('_')[1]
                        selected=summary.loc[(summary.model==name)&(summary.seed==seed)&(summary.split==split)&(summary.region==region)]
                        self.assertEqual(len(selected),1)
                        self.assertAlmostEqual(selected.iloc[0].accuracy,independent['accuracy'])
                        self.assertAlmostEqual(selected.iloc[0].macro_f1,independent['macro_f1'])


if __name__=='__main__':
    unittest.main()
