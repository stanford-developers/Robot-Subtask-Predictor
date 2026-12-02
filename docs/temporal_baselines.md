# PrepareCoffee temporal baselines

This experiment asks how well task progression alone predicts the active subtask.
It uses no images, robot state, task duration, visual features, or neural network.
The complete target archive was downloaded and safely extracted; pretraining data
was not downloaded. Dataset and archive paths are already Git-ignored.

## Reproduce on Windows

Run from the repository root. Python 3.11.9 was used. The executed environment is
`.venv`, created with `--system-site-packages` to reuse installed NumPy, pandas,
PyArrow, PyTorch, torchvision and OpenCV. Only matplotlib, tqdm and their required
dependencies were installed into this environment; global packages were unchanged.
For a clean environment use the separate requirements file below. The existing
visual-training requirements and pipelines were not changed.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-baselines.txt
.\.venv\Scripts\python.exe -B download_preparecoffee.py --splits target
$env:MPLCONFIGDIR = Join-Path $env:TEMP 'cs230-matplotlib'
$env:TQDM_DISABLE = '1'
.\.venv\Scripts\python.exe -B temporal_baselines.py
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

The downloader defaults remain unchanged (both collections); **include `--splits
target`** to download only target. It reuses complete datasets/archives. The
evaluator never downloads data. `--data-root`, `--output`, and `--bin-widths` are
available. Repeated execution overwrites the selected output directory's named
artifacts. To preserve another experiment, select a new output directory.

## Verified data and sampling

Official source:
https://utexas.box.com/shared/static/6h5x8zxnzdd20h9kz7h85mz1bfo3u1lv.tar

Archive: 943,380,480 bytes; SHA-256:
`9f20689281eb1737f12c086d08d751a23098b57043b60fcd6d7e367f3d574680`.

The shared `load_dataset(check_videos=False)` validates the annotation sequence,
timestamps, episode lengths, label vocabulary, metadata totals, and existence of
all required files. Video decoding/FPS validation is skipped. No camera features
are extracted. Verified: 514 episodes, 279,534 frames at 20 FPS, 1,542 video files.
Raw annotation IDs 4, 3, 5 map to pick=0, place=1, press=2; raw ID 2 is completion
and maps to -1. There are 20,634 completion frames.

`split_episodes(..., train_kitchens=6, val_kitchens=2, seed=42)` gives:

| Split | Layout/style pairs | Episodes | Active endpoints |
|---|---|---:|---:|
| Train | (1,1), (3,3), (4,4), (6,6), (7,7), (8,8) | 295 | 15,372 |
| Validation | (5,5), (10,10) | 107 | 5,447 |
| Test | (2,2), (9,9) | 112 | 5,302 |

`make_windows(..., stride_frames=10)` samples 0,10,20,... and the final episode
frame, retaining only active labels. These counts exactly match the supplied
milestone counts. Full frame-resolution labels are retained for segment analysis.

## Baselines and selection

The majority baseline always predicts the most frequent **training endpoint**
class: place. Its exported probability vector is the global training class prior.

The time baseline divides elapsed seconds since demonstration start into bins
`[k*w,(k+1)*w)`. Each bin's probabilities are unweighted class counts divided by
the number of training endpoints in that bin. Prediction is the largest
probability, with lowest class ID breaking ties. Empty bins and times beyond the
training range use the global training prior. No smoothing, duration normalization,
or test refitting is performed.

Candidate widths were fixed before the first run: 0.25, 0.5, 1, 2, 3, 5, 10, 20
seconds. Validation macro-F1 selects the width, with the smaller width breaking
ties. **0.25 seconds won, tied with 0.5 seconds**, at validation macro-F1 0.832551.
The half-second endpoint grid leaves many quarter-second bins empty; the
probability figure displays occupied bins only, while CSV/JSON retain all bins
and their support/fallback probabilities. Line connections do not establish
performance at unobserved times.

Accuracy and class macro-F1 reuse `training.metrics_from_confusion`. Macro-F1 is
the unweighted mean of the three class F1 values, including zero-support classes
as zero. Metrics are endpoint-weighted across demonstrations, not averages of
episode scores. Zero-denominator precision/recall/F1 is zero.

An active transition is the first frame of a changed label when both adjacent
labels are active. Completion boundaries are excluded. An endpoint is near a
transition when its absolute distance to any such boundary is **<=1 second**,
including before and after it. Ground-truth boundaries are used only for analysis,
never as classifier inputs. Endpoints with no active transitions are outside.

## Actual results

| Baseline | Validation accuracy | Validation macro-F1 | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|
| Majority (place) | 0.386451 | 0.185823 | 0.377028 | 0.182532 |
| Elapsed time | 0.832201 | 0.832551 | 0.812712 | 0.807691 |

| Test region | Endpoints | Majority accuracy / macro-F1 | Time accuracy / macro-F1 |
|---|---:|---|---|
| Within 1 second | 924 | 0.496753 / 0.221258 | 0.581169 / 0.574774 |
| Outside 1 second | 4,378 | 0.351759 / 0.173482 | 0.861581 / 0.853367 |

| Time baseline test class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Pick | 0.917542 | 0.929750 | 0.923606 | 1,879 |
| Place | 0.740670 | 0.774387 | 0.757153 | 1,999 |
| Press | 0.775229 | 0.712079 | 0.742313 | 1,424 |

Majority test precision/recall/F1 is 0/0/0 for pick and press, and
0.377028/1/0.547596 for place. Confusions below have actual rows and predicted
columns, ordered pick, place, press.

```text
Majority               Elapsed time
   0 1879    0         1747  132    0
   0 1999    0          157 1548  294
   0 1424    0            0  410 1014
```

Contiguous active segment durations (mean +/- sample SD seconds) are:

| Split | Pick | Place | Press |
|---|---|---|---|
| Train (295 per class) | 8.60 +/- 2.03 | 9.14 +/- 2.49 | 8.09 +/- 3.06 |
| Validation (107 per class) | 8.49 +/- 1.83 | 9.86 +/- 2.46 | 6.89 +/- 2.27 |
| Test (112 per class) | 8.15 +/- 1.65 | 8.97 +/- 2.78 | 6.33 +/- 1.96 |

Mean pick->place and place->press transition times are respectively 8.60/17.74
seconds in train, 8.49/18.35 in validation, and 8.15/17.12 in test. Every episode
has one segment per active class and two active transitions. Durations use frame
counts divided by FPS, including the final frame period, rather than subtracting
first/last timestamps. Completion segments remain in the raw segment export.

## Interpretation and comparability

Elapsed time alone recognizes about 81% of held-out endpoints. Thus predictable
progression explains substantial recognition performance in this collection.
This is evidence of temporal predictability, not an estimate of the fraction of a
visual model's accuracy or explained variance attributable to time.
Its lower accuracy near changes suggests visual evidence may be especially useful
for identifying the actual transition, but this experiment does not test that
hypothesis or measure a visual model's incremental benefit.

The dataset, split, stride, active-class policy and supplied milestone endpoint
counts match. Original milestone predictions/configuration and numerical scores
are absent locally, so no numerical milestone performance comparison is made.
The currently saved target notebook uses a 2-second stride and is not directly
comparable. Exact endpoint equality with the milestone cannot be proved from
counts alone. Re-evaluate visual predictions on this exported manifest for a
paired comparison.

Limitations: only one split with two test kitchens; correlated endpoints; no
confidence intervals or multiple-split study; known demonstration start time;
three active classes conditioned on completion exclusion. Results do not establish
generalization to interrupted/reordered tasks, other tasks, completion recognition,
or real robots. Duration statistics for held-out data are descriptive, not inputs
to selection. A statistical comparison should resample demonstrations or kitchens,
not individual endpoints.

## Artifacts and tests

All actual outputs are in `results/temporal_baselines/`:

- `verification.json`: counts, schema, dictionary, package versions, archive and
  nonvideo input SHA-256 hashes; `episode_splits.csv`, `window_manifest.csv`.
- `validation_bin_selection.csv`, `time_model.json`, `time_probabilities.csv`.
- `summary.csv`, `metrics.json`, `per_class.csv`, per-model/split predictions,
  and confusion CSVs for all/near/outside endpoints.
- `subtask_segments.csv`, `active_transitions.csv`, descriptive summary CSVs.
- `time_probabilities.png`, `durations.png`, `transition_performance.png`.

Tests cover bin edges/fallback/ties, invalid widths, metrics, segment boundaries,
completion exclusion, endpoint construction, kitchen separation, and reconciliation
of actual saved predictions/model fitting with exported metrics. Artifact tests
skip until the default experiment output exists. Existing models and fitting code
are unchanged. There is no stochastic fitting in either baseline.

Executed validation: **10 tests passed**, including all three saved-experiment
checks (none skipped). Repeated full executions produced the same metrics.
`download_preparecoffee.py --splits target --check-only` passed, `git diff
--check` passed, and all three figures were visually inspected. Git ignore checks
confirmed the dataset, archive and virtual environment are excluded. No commits,
pushes or merges were performed.

## Adversarial audit

An independent audit in `tests/test_baseline_audit.py` reads the original Parquet
and kitchen JSON files without the evaluation's loading, sampling, fitting,
transition, or scoring helpers. It reconstructs raw class decoding, every endpoint,
all segment boundaries/durations, transition distances, validation candidate
scores, both models' predictions, confusion matrices, per-class metrics and summary
exports. Nonvideo input hashes match. No identical complete state/action trajectory
was found crossing splits; this does not rule out near-duplicate demonstrations.

There is no validation/test fitting or final-duration input. Kitchen assignment
uses metadata and is fixed independently of scores. Although full labels and
episode lengths are read, they only define the evaluation population and
retrospective analysis. Every final frame is completion, so the final-frame
exception actually contributes no extra endpoints: all scored frames are on the
fixed half-second grid. Completion exclusion is ground-truth-conditioned evaluation,
not a deployed solution to detecting whether a task is complete. Transition regions
likewise use retrospective ground truth and cannot be interpreted as online
transition detection. Plot limits use held-out durations descriptively, never for
classifier fitting.

The original scoring helper accepted negative IDs through NumPy negative indexing
and could silently broadcast unequal-length arrays; fractional IDs were truncated.
These are genuine input-validation bugs, although none occurred in this dataset.
The fitter/scorer now reject invalid class IDs and mismatched arrays, and the time
functions reject nonfinite or negative times. Regression tests cover these cases.

After these fixes a fresh CPU run into the ignored `.venv/baseline_audit_rerun/`
directory reproduced **all 32 published artifact files byte-for-byte**, including
figures. **17 tests passed, none skipped**, superseding the earlier 10-test check.
No original result values changed.

Of 203 fitted quarter-second bins, 101 are empty because endpoints lie on the
half-second grid. Both held-out splits have zero endpoints requiring fallback.
The fallback is nevertheless tested. Occupied tail bins can have support as low as
one: probabilities there should not be treated as well-calibrated estimates.
The 0.25/0.5-second validation tie is not evidence for quarter-second resolution.

The 32 result files total 2,893,426 bytes (about 2.76 MiB); the largest is the
807,314-byte endpoint manifest. Prediction exports repeat manifest columns and
majority probabilities, but remain small and useful for inspection. No proposed
result file is unnecessarily large for Git. The 943 MB archive, extracted videos,
virtual environment and audit rerun are ignored. A fresh installation from the
requirements file was not independently tested; reproduction was verified in the
recorded project environment, with package versions saved in `verification.json`.

Assessment: suitable as a reproducible **single-task, single-split progression
baseline**, with the stated conditional evaluation and generalization limitations.
It cannot support causal claims about visual temporal context or a matched
milestone comparison without the original visual endpoint predictions.
