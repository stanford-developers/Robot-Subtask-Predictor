import unittest

import numpy as np

from temporal_baselines import episode_segments, fit_time_bins, predict_time_bins, score, transition_distances
from subtask_recognition.data import make_windows, split_episodes
from types import SimpleNamespace
import pandas as pd
from pathlib import Path
import json


class TemporalBaselineTests(unittest.TestCase):
    def test_endpoint_grid_excludes_completion_and_keeps_early_frames(self):
        labels = np.array([0]*11+[1]*10+[-1]*2)
        dataset = SimpleNamespace(episodes={0: SimpleNamespace(labels=labels, timestamps=np.arange(23)/20)})
        table = pd.DataFrame([dict(episode_id=0,n_frames=23,split='train')])
        self.assertEqual(make_windows(dataset,table,10).end_frame.tolist(), [0,10,20])
        dataset.episodes[0].labels[-1] = 2
        self.assertEqual(make_windows(dataset,table,10).end_frame.tolist(), [0,10,20,22])

    def test_documented_kitchens_do_not_leak(self):
        table = pd.DataFrame([dict(episode_id=i,layout_id=i+1,style_id=i+1) for i in range(10)])
        split, _ = split_episodes(table,6,2,42)
        self.assertEqual(set(split.loc[split.split=='test','layout_id']), {2,9})
        self.assertEqual(set(split.loc[split.split=='val','layout_id']), {5,10})

    def test_training_bins_and_unseen_fallback(self):
        model = fit_time_bins([0, .2, 2], [0, 1, 1], 1)
        probabilities = predict_time_bins(model, [0, 1, 2, 100])
        np.testing.assert_allclose(probabilities, [[.5,.5,0], [1/3,2/3,0], [0,1,0], [1/3,2/3,0]])
        self.assertEqual(probabilities[0].argmax(), 0)

    def test_bin_boundary(self):
        model = fit_time_bins([0, 1], [0, 2], 1)
        self.assertEqual(predict_time_bins(model, [.999, 1]).argmax(axis=1).tolist(), [0,2])

    def test_invalid_width(self):
        for width in [0, -1, float('nan')]:
            with self.assertRaises(ValueError):
                fit_time_bins([0], [0], width)

    def test_reject_invalid_labels_and_broadcasting(self):
        for labels in [[-1],[3],[.5],[float('nan')]]:
            with self.assertRaises(ValueError):
                score(labels,[0])
            with self.assertRaises(ValueError):
                fit_time_bins([0],labels,1)
        with self.assertRaises(ValueError):
            score([0],[0,1])

    def test_reject_invalid_prediction_times(self):
        model = fit_time_bins([0],[0],1)
        for times in [[-1],[float('nan')],[float('inf')]]:
            with self.assertRaises(ValueError):
                predict_time_bins(model,times)
            with self.assertRaises(ValueError):
                fit_time_bins(times,[0],1)

    def test_segments_and_only_active_transitions(self):
        segments, transitions = episode_segments(7, [0,0,1,1,2,-1], 2)
        self.assertEqual([s['duration_seconds'] for s in segments], [1,1,.5,.5])
        self.assertEqual([t['frame'] for t in transitions], [2,4])
        np.testing.assert_allclose(transition_distances([0,2,5], [2,4], 2), [1,0,.5])
        self.assertTrue(np.isinf(transition_distances([0], [], 20)[0]))

    def test_known_confusion_and_zero_support(self):
        result = score([0,0,1,2], [0,1,1,1])
        self.assertEqual(result['support'], 4)
        self.assertEqual(result['class_support'], [2,1,1])
        self.assertEqual(result['accuracy'], .5)
        self.assertAlmostEqual(result['macro_f1'], (2/3+.5)/3)
        self.assertEqual(score([], [])['support'], 0)


@unittest.skipUnless(Path('results/temporal_baselines/verification.json').exists(), 'Run experiment first')
class SavedExperimentTests(unittest.TestCase):
    root = Path('results/temporal_baselines')

    def test_dataset_and_endpoint_reconstruction(self):
        verification = json.loads((self.root/'verification.json').read_text())
        self.assertTrue(verification['milestone_counts_match'])
        self.assertEqual(verification['archive']['bytes'], 943380480)
        splits = pd.read_csv(self.root/'episode_splits.csv')
        self.assertEqual(splits.groupby(['layout_id','style_id']).split.nunique().max(), 1)
        manifest = pd.read_csv(self.root/'window_manifest.csv')
        self.assertFalse(manifest.duplicated(['episode_id','end_frame']).any())

    def test_saved_predictions_reproduce_metrics(self):
        metrics = json.loads((self.root/'metrics.json').read_text())
        for model in ['majority','elapsed_time']:
            for split in ['val','test']:
                rows = pd.read_csv(self.root/f'{model}_{split}_predictions.csv')
                np.testing.assert_allclose(rows.filter(like='probability_').sum(axis=1), 1)
                actual = score(rows.label, rows.predicted)
                self.assertEqual(actual['confusion_matrix'], metrics[model][split]['all']['confusion_matrix'])
                self.assertAlmostEqual(actual['macro_f1'], metrics[model][split]['all']['macro_f1'])
                self.assertEqual(int(rows.near_transition.sum()), metrics[model][split]['within_1s']['support'])

    def test_model_fits_training_only(self):
        samples = pd.read_csv(self.root/'window_manifest.csv')
        model = json.loads((self.root/'time_model.json').read_text())
        train = samples.loc[samples.split=='train']
        rebuilt = fit_time_bins(train.timestamp, train.label, model['width'])
        np.testing.assert_allclose(rebuilt['probabilities'], model['probabilities'])
        candidates = pd.read_csv(self.root/'validation_bin_selection.csv')
        winner = candidates.sort_values(['macro_f1','bin_width_seconds'], ascending=[False,True]).iloc[0]
        self.assertEqual(winner.bin_width_seconds, model['width'])


if __name__ == '__main__':
    unittest.main()
