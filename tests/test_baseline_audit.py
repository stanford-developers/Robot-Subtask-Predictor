"""Independent audit: rebuild from raw Parquet, without evaluation helpers."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DATA = Path('PrepareCoffee_target/lerobot')
RESULTS = Path('results/temporal_baselines')


def independent_scores(actual, predicted):
    cm = [[0]*3 for _ in range(3)]
    for a, p in zip(actual, predicted):
        cm[int(a)][int(p)] += 1
    precision, recall, f1, support = [], [], [], []
    for c in range(3):
        row, col, tp = sum(cm[c]), sum(r[c] for r in cm), cm[c][c]
        support.append(row)
        precision.append(tp/col if col else 0)
        recall.append(tp/row if row else 0)
        f1.append(2*tp/(row+col) if row+col else 0)
    n = sum(support)
    return dict(confusion_matrix=cm, support=n, class_support=support,
                accuracy=sum(cm[c][c] for c in range(3))/n if n else 0,
                macro_f1=sum(f1)/3, precision=precision, recall=recall, per_class_f1=f1)


@unittest.skipUnless(DATA.exists() and RESULTS.exists(), 'Needs downloaded target data and results')
class IndependentAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.verification = json.loads((RESULTS/'verification.json').read_text())
        cls.manifest = pd.read_csv(RESULTS/'window_manifest.csv')
        cls.splits = pd.read_csv(RESULTS/'episode_splits.csv')
        cls.raw, cls.kitchens, cls.trajectory_hashes = {}, {}, {}
        for path in sorted((DATA/'data').rglob('*.parquet')):
            table = pq.read_table(path)
            eid = int(table['episode_index'][0].as_py())
            cls.raw[eid] = table.select(['frame_index','timestamp','annotation.human.subtask']).to_pandas()
            cls.kitchens[eid] = json.loads((DATA/'extras'/f'episode_{eid:06d}'/'ep_meta.json').read_text())
            digest = hashlib.sha256()
            for column in ['observation.state','action']:
                digest.update(np.asarray(table[column].to_pylist(), dtype='<f8').tobytes())
            cls.trajectory_hashes[eid] = digest.hexdigest()

    def test_raw_labels_splits_endpoints_and_distances(self):
        dictionary = {r['task_index']:r['task'] for r in
                      map(json.loads,(DATA/'meta/tasks.jsonl').read_text().splitlines())}
        self.assertEqual([dictionary[i] for i in [4,3,5,2]], [
            'pick up the mug from the cabinet', 'place the mug under the coffee machine dispenser',
            'press the start button on the coffee machine', 'task complete'])
        expected = {'train':{1,3,4,6,7,8}, 'val':{5,10}, 'test':{2,9}}
        self.assertEqual(len(self.raw),514)
        self.assertEqual(sum(map(len,self.raw.values())),279534)
        all_segments = pd.read_csv(RESULTS/'subtask_segments.csv')
        all_transitions = pd.read_csv(RESULTS/'active_transitions.csv')
        for eid, raw in self.raw.items():
            split = self.splits.loc[self.splits.episode_id==eid].iloc[0]
            meta = self.kitchens[eid]
            self.assertEqual(meta['layout_id'],meta['style_id'])
            self.assertIn(meta['layout_id'],expected[split.split])
            self.assertEqual((split.layout_id,split.style_id),(meta['layout_id'],meta['style_id']))
            np.testing.assert_array_equal(raw.frame_index,np.arange(len(raw)))
            np.testing.assert_allclose(raw.timestamp,np.arange(len(raw))/20,atol=1e-5)
            labels = raw['annotation.human.subtask'].map({4:0,3:1,5:2,2:-1}).to_numpy()
            self.assertFalse(pd.isna(labels).any())
            self.assertEqual(labels[-1],-1)  # Final-frame exception cannot introduce off-grid endpoints here.
            frames = [i for i in range(len(raw)) if (i%10==0 or i==len(raw)-1) and labels[i]>=0]
            saved = self.manifest.loc[self.manifest.episode_id==eid]
            self.assertEqual(saved.end_frame.tolist(),frames)
            self.assertTrue((saved.end_frame%10==0).all())
            self.assertEqual(saved.split.unique().tolist(),[split.split])
            np.testing.assert_array_equal(saved.label,labels[frames])
            np.testing.assert_allclose(saved.timestamp,raw.timestamp.iloc[frames],atol=1e-12)
            boundaries = [i for i in range(1,len(labels)) if labels[i]!=labels[i-1]]
            transitions = [i for i in boundaries if labels[i]>=0 and labels[i-1]>=0]
            self.assertEqual(all_transitions.loc[all_transitions.episode_id==eid,'frame'].tolist(),transitions)
            distances = [min(abs(f-b) for b in transitions)/20 if transitions else np.inf for f in frames]
            np.testing.assert_allclose(saved.transition_distance_seconds,distances)
            np.testing.assert_array_equal(saved.near_transition,np.array(distances)<=1)
            segments = all_segments.loc[all_segments.episode_id==eid]
            self.assertEqual(segments.start_frame.tolist(),[0]+boundaries)
            self.assertEqual(segments.stop_frame.tolist(),boundaries+[len(raw)])
            np.testing.assert_allclose(segments.duration_seconds,(segments.stop_frame-segments.start_frame)/20)
            np.testing.assert_array_equal(segments.label,labels[segments.start_frame])

    def test_no_duplicate_trajectories_across_splits(self):
        seen = {}
        for row in self.splits.itertuples():
            digest = self.trajectory_hashes[row.episode_id]
            if digest in seen:
                self.assertEqual(seen[digest],row.split,'Identical state/action sequence crosses splits')
            seen[digest] = row.split

    def test_independent_fitting_selection_predictions_and_metrics(self):
        train = self.manifest.loc[self.manifest.split=='train']
        prior = np.array([(train.label==c).mean() for c in range(3)])
        selection = pd.read_csv(RESULTS/'validation_bin_selection.csv')
        metrics = json.loads((RESULTS/'metrics.json').read_text())
        model = json.loads((RESULTS/'time_model.json').read_text())
        for width in selection.bin_width_seconds:
            counts = {}
            for t,label in zip(train.timestamp,train.label):
                key = int(t//width)
                counts.setdefault(key,np.zeros(3))[label] += 1
            for split in ['val','test']:
                rows = self.manifest.loc[self.manifest.split==split]
                probabilities = np.array([counts[int(t//width)]/sum(counts[int(t//width)])
                    if int(t//width) in counts else prior for t in rows.timestamp])
                if split=='val':
                    scores = independent_scores(rows.label,probabilities.argmax(axis=1))
                    candidate = selection.loc[selection.bin_width_seconds==width].iloc[0]
                    self.assertAlmostEqual(scores['macro_f1'],candidate.macro_f1)
                    self.assertAlmostEqual(scores['accuracy'],candidate.accuracy)
                if width != model['width']:
                    continue
                for name,probs in [('elapsed_time',probabilities),('majority',np.tile(prior,(len(rows),1)))]:
                    saved = pd.read_csv(RESULTS/f'{name}_{split}_predictions.csv')
                    np.testing.assert_array_equal(saved[['episode_id','end_frame','label']],rows[['episode_id','end_frame','label']])
                    np.testing.assert_allclose(saved.filter(like='probability_'),probs,atol=1e-15)
                    np.testing.assert_array_equal(saved.predicted,probs.argmax(axis=1))
                    for region,mask in [('all',np.ones(len(saved),dtype=bool)),('within_1s',rows.near_transition.to_numpy()),
                                        ('outside_1s',~rows.near_transition.to_numpy())]:
                        independent = independent_scores(saved.label[mask],saved.predicted[mask])
                        for key,value in independent.items():
                            np.testing.assert_allclose(value,metrics[name][split][region][key],atol=1e-15)
                        cm = pd.read_csv(RESULTS/f'{name}_{split}_{region}_confusion.csv',index_col=0)
                        np.testing.assert_array_equal(cm,independent['confusion_matrix'])
        selected = selection.sort_values(['macro_f1','bin_width_seconds'],ascending=[False,True]).iloc[0]
        self.assertEqual(selected.bin_width_seconds,model['width'])

    def test_summary_and_per_class_exports(self):
        metrics = json.loads((RESULTS/'metrics.json').read_text())
        for row in pd.read_csv(RESULTS/'summary.csv').itertuples():
            expected = metrics[row.model][row.split][row.region]
            for key in ['support','accuracy','macro_f1']:
                self.assertAlmostEqual(getattr(row,key),expected[key])
        for row in pd.read_csv(RESULTS/'per_class.csv').itertuples():
            expected = metrics[row.model][row.split][row.region]
            for column,key in [('support','class_support'),('precision','precision'),('recall','recall'),('f1','per_class_f1')]:
                self.assertAlmostEqual(getattr(row,column),expected[key][row.label])
        segments = pd.read_csv(RESULTS/'subtask_segments.csv')
        expected = segments.loc[segments.label>=0].groupby(['split','label']).duration_seconds.describe()
        pd.testing.assert_frame_equal(pd.read_csv(RESULTS/'duration_summary.csv',index_col=[0,1]),expected)
        transitions = pd.read_csv(RESULTS/'active_transitions.csv')
        expected = transitions.groupby(['split','previous_label','next_label']).timestamp.describe()
        pd.testing.assert_frame_equal(pd.read_csv(RESULTS/'transition_summary.csv',index_col=[0,1,2]),expected)

    def test_all_nonvideo_input_hashes(self):
        for name,digest in self.verification['input_sha256'].items():
            self.assertEqual(hashlib.sha256((DATA/name).read_bytes()).hexdigest(),digest,name)


if __name__ == '__main__':
    unittest.main()
