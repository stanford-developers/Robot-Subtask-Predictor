"""Focused causal-window tests plus independent checks of completed research runs."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import statistics
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from subtask_recognition.data import CachedSubtaskDataset
from subtask_recognition.data import class_weights
from subtask_recognition.features import FeatureCache
from subtask_recognition.model import TemporalSubtaskClassifier
from visual_context_experiment import signed_transition_frames, region_masks
from test_baseline_audit import independent_scores

RESULTS=Path('results/visual_context')


class VisualProtocolTests(unittest.TestCase):
    def test_partial_caches_are_rejected_and_valid_files_are_reused(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'meta').mkdir()
            for name in ['info.json','tasks.jsonl','episodes.jsonl']:
                (root/'meta'/name).write_text('{}\n')
            videos=[]
            for i in range(3):
                path=root/f'camera{i}.mp4';path.write_bytes(b'placeholder');videos.append(path)
            episode=SimpleNamespace(labels=np.array([0,1]),video_paths=tuple(videos))
            dataset=SimpleNamespace(root=root,episodes={0:episode})
            cache=FeatureCache(dataset,'unit_test',root/'cache',torch.nn.Identity(),
                               'test transform','test weights','cpu')
            cache.directory.mkdir(parents=True)
            data,metadata=cache.paths(0)
            np.save(data.with_suffix('.partial.npy'),np.zeros((2,1536),dtype=np.float16))
            metadata.write_text(json.dumps(cache.metadata(0)))
            self.assertFalse(cache.is_valid(0))
            np.save(data,np.zeros((2,1536),dtype=np.float32))
            self.assertFalse(cache.is_valid(0))
            np.save(data,np.zeros((2,1536),dtype=np.float16))
            self.assertTrue(cache.is_valid(0))
            before=data.read_bytes()
            with patch.object(cache,'extract',side_effect=AssertionError('valid cache must not be overwritten')):
                reused=cache.prepare([0])
            self.assertEqual(reused[0],data)
            self.assertEqual(data.read_bytes(),before)
            values=np.zeros((2,1536),dtype=np.float16);values[0,0]=np.nan
            np.save(data,values)
            self.assertFalse(cache.is_valid(0))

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

    def test_window_length_does_not_change_training_sample_order(self):
        from torch.utils.data import DataLoader
        orders=[]
        # Only endpoint identities are needed: do not load or perturb real features.
        for length in [1,10,100]:
            samples=[dict(end_frame=i,window=length) for i in range(127)]
            loader=DataLoader(samples,batch_size=64,shuffle=True,num_workers=0,
                              generator=torch.Generator().manual_seed(42))
            orders.append([int(i) for batch in loader for i in batch['end_frame']])
        self.assertEqual(orders[0],orders[1])
        self.assertEqual(orders[0],orders[2])


@unittest.skipUnless((RESULTS/'completion.json').exists(),'Full visual experiment not yet complete')
class CompletedVisualAudit(unittest.TestCase):
    def test_seed_statistics_and_aggregate_exports(self):
        comparisons=pd.read_csv(RESULTS/'comparison.csv')
        aggregate=pd.read_csv(RESULTS/'seed_summary.csv')
        for row in aggregate.itertuples():
            selected=comparisons.loc[(comparisons.model==row.model)&(comparisons.split==row.split)&
                (comparisons.region==row.region)&comparisons.seed.notna()]
            self.assertEqual(selected.seed.nunique(),row.seeds)
            self.assertEqual(selected.support.unique().tolist(),[row.support])
            for metric in ['accuracy','macro_f1']:
                self.assertAlmostEqual(statistics.mean(selected[metric]),getattr(row,f'{metric}_mean'),places=14)
                if len(selected)>1:
                    self.assertAlmostEqual(statistics.stdev(selected[metric]),getattr(row,f'{metric}_std'),places=14)
        payload=json.loads((RESULTS/'aggregate_results.json').read_text())
        self.assertEqual(len(payload['seed_results']),len(aggregate))
        primary=comparisons.loc[(comparisons.seed==42)|comparisons.seed.isna()]
        self.assertEqual(len(payload['primary_results']),len(primary))
        for record in payload['primary_results']:
            seed_mask=primary.seed.isna() if record['seed'] is None else primary.seed==record['seed']
            selected=primary.loc[(primary.model==record['model'])&(primary.split==record['split'])&
                (primary.region==record['region'])&seed_mask]
            self.assertEqual(len(selected),1)
            self.assertAlmostEqual(selected.iloc[0].accuracy,record['accuracy'],places=14)
            self.assertAlmostEqual(selected.iloc[0].macro_f1,record['macro_f1'],places=14)
        for record in payload['seed_results']:
            selected=aggregate.loc[(aggregate.model==record['model'])&(aggregate.split==record['split'])&
                (aggregate.region==record['region'])]
            self.assertEqual(len(selected),1)
            for metric in ['accuracy_mean','accuracy_std','macro_f1_mean','macro_f1_std']:
                self.assertAlmostEqual(selected.iloc[0][metric],record[metric],places=14)

    @unittest.skipUnless(Path('feature_cache/preparecoffee_target/0175499eb9c3c340').exists(),
                         'Local Git-ignored feature caches required')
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

    @unittest.skipUnless(Path('runs/visual_context').exists(),'Local Git-ignored model checkpoints required')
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
            self.assertEqual(checkpoint['model_config'],dict(input_size=1536,hidden_size=32,
                num_layers=1,num_classes=3,dropout=.5))
            self.assertEqual(config['class_names'],[
                'pick up the mug from the cabinet','place the mug under the coffee machine dispenser',
                'press the start button on the coffee machine'])
            self.assertEqual(config['feature_cache_keys'],{'PrepareCoffee':'0175499eb9c3c340'})
            baseline=pd.read_csv('results/temporal_baselines/window_manifest.csv')
            np.testing.assert_allclose(config['class_weights'],class_weights(baseline.loc[baseline.split=='train']).numpy())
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
                    if region=='before_1s':
                        self.assertEqual(independent['class_support'][2],0)
                        self.assertLessEqual(independent['macro_f1'],2/3)
                    if region=='after_1s':
                        self.assertEqual(independent['class_support'][0],0)
                        self.assertLessEqual(independent['macro_f1'],2/3)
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
