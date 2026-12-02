# Controlled visual-context study: methodology and research evidence

This document records an AI-assisted research execution, not the team's final
five-page report. Quantitative findings must be read from completed artifacts in
`results/visual_context/`; incomplete extraction/training is not a result.

## Completed experiments and measured findings

All nine authorized runs completed: T=1/10/100 for training seeds 42, 43 and 44.
All 514 caches passed validation; five were reused and 830,286 camera images were
newly encoded. Encoding plus final cache validation/hashing took 20,797.67 seconds
(5 h 46 min 38 s). No extraction failures, retries or batch-size changes occurred.
The nine fits took 3,858.87 seconds combined (1 h 4 min 19 s). The measured runner,
including loading, evaluation and exports, took 24,729.99 seconds (6 h 52 min 10 s),
from 01:15:32 to 08:07:42 Pacific time on December 2, 2026. Auditing, plotting and
documentation followed; their finish time is recorded in `execution_summary.json`.

Primary seed-42 test results are below. Full baseline-inclusive tables are in
[`primary_test_table.md`](../results/visual_context/primary_test_table.md).

| Visual history | Overall accuracy | Overall macro-F1 | Near accuracy | Near macro-F1 |
|---|---:|---:|---:|---:|
| T=1 | 88.61% | 0.8823 | 81.71% | 0.8115 |
| T=10 | 88.21% | 0.8805 | 78.90% | 0.7898 |
| T=100 | 91.29% | 0.9110 | 81.49% | 0.8193 |

The robustness summary reports mean +/- **sample SD across three training seeds**.
SD of an accuracy is in percentage points. Baselines are deterministic single
results, not artificial seed replicates. These are not confidence intervals.

| Model | Overall accuracy (%) | Overall macro-F1 | Near accuracy (%) | Near macro-F1 | Away accuracy (%) |
|---|---:|---:|---:|---:|---:|
| Majority | 37.70 | 0.1825 | 49.68 | 0.2213 | 35.18 |
| Elapsed time | 81.27 | 0.8077 | 58.12 | 0.5748 | 86.16 |
| GRU T=1 | 90.82 +/- 2.12 | 0.9047 +/- 0.0212 | 81.93 +/- 0.37 | 0.8124 +/- 0.0033 | 92.70 +/- 2.50 |
| GRU T=10 | 90.29 +/- 1.99 | 0.9003 +/- 0.0190 | 81.20 +/- 2.22 | 0.8105 +/- 0.0198 | 92.20 +/- 1.94 |
| GRU T=100 | 92.82 +/- 1.45 | 0.9260 +/- 0.0141 | 82.32 +/- 1.08 | 0.8223 +/- 0.0138 | 95.04 +/- 1.70 |

Test support is identical across all conditions: 5,302 overall, 924 near and
4,378 away. Accuracy differences below compare matching training seeds:

- T=10 minus T=1 near accuracy: -2.81, +0.97, -0.32 percentage points for seeds
  42/43/44 (mean -0.72). Near macro-F1 difference averages -0.0019.
- T=100 minus T=1 near accuracy: -0.22, -0.43, +1.84 points (mean +0.40).
  Near macro-F1 differences are +0.0078, -0.0057, +0.0278 (mean +0.0099).
- T=100 improves overall accuracy in all three runs: +2.68, +1.34, +1.98 points
  (mean +2.00). Away accuracy improves by +2.34 points on average.

Before/after test accuracy, using the same mean/SD convention, is:

| Model | Before (%) — 448 endpoints | After (%) — 476 endpoints |
|---|---:|---:|
| Majority | 50.00 | 49.37 |
| Elapsed time | 67.41 | 49.37 |
| GRU T=1 | 84.45 +/- 3.93 | 79.55 +/- 3.00 |
| GRU T=10 | 79.76 +/- 8.56 | 82.56 +/- 4.01 |
| GRU T=100 | 81.55 +/- 4.95 | 83.05 +/- 5.21 |

T=100 lowers before-boundary accuracy and raises after-boundary accuracy relative
to T=1 in each seed. This is a measured pattern, not proof of a response-lag or
motion-understanding mechanism. Class composition differs across the two regions.
Fixed-three-class before/after F1 has the special ceiling explained below.

**Possible interpretation for team review:** visual observations give much better
near-boundary recognition than elapsed time alone (T=1 averages +23.81 points),
but extra history does not show a consistent near-accuracy advantage across these
seeds. The exploratory five-second condition's larger overall gain is concentrated
away from boundaries. This evidence does not establish statistical significance,
prove that temporal context never helps, or isolate motion from static scene and
task-progression cues. There were no temporal-order or repeated-frame controls.

Selected epochs were 9/7/10 for seed 42, 10/10/9 for seed 43 and 13/4/18 for seed
44, ordered T=1/10/100. Training stopped at 14/12/15, 15/15/14 and 18/9/20 epochs
respectively. The best checkpoint, not the last epoch, generated every reported
visual prediction. No settings changed in response to these test scores.

## Research question and hypothesis

Does recent visual history improve recognition of PrepareCoffee's active subtask,
especially around annotated changes, beyond a single current observation and
predictable elapsed task progression? The hypothesis is that temporal visual
history helps resolve ambiguous transition frames. This is tested descriptively;
no statistical significance claim is prespecified.

## Locked design

The three primary conditions are T=1, T=10 and T=100 at 20 FPS, corresponding to
0.05, 0.5 and 5 seconds of frame periods. They use the same frozen ImageNet
ResNet-18, three views, feature arrays, output vocabulary, endpoints and held-out
kitchens. All labels and endpoint identities are checked against the original
temporal-baseline files before training. Those files are protected by SHA-256
hash checks and remain unchanged.

The six train kitchens, two validation kitchens and two test kitchens are the
existing seed-42 assignment, held fixed for every training seed. Counts are
15,372/5,447/5,302 active endpoints. Completion frames remain in caches but are
excluded as classification endpoints. The grid includes frame zero and every
tenth frame, with the existing final-frame exception (all final frames are
completion here). Absolute elapsed time, label histories, kitchen IDs, total
episode duration and task metadata are never GRU inputs.

The existing architecture is LayerNorm -> unidirectional GRU -> dropout -> linear
three-class head, applied to `[batch,time,1536]` cached features. Each window is
independent, uses only frames <= its endpoint and repeats frame zero for missing
initial context. There is no carried hidden state between windows.

Configuration: hidden size 32, one layer, dropout .5, AdamW learning rate .001,
weight decay .001, batch size 64, at most 20 epochs, norm-1 gradient clipping,
training-derived weighted cross-entropy, patience five, seed 42. The repository's
existing `min_f1_improvement=1e-4` rule is retained: an increase no larger than
that threshold does not replace the checkpoint or reset patience. This is a
small qualification to literal selection of the mathematical maximum F1.

These settings follow the README milestone description. The current target
notebook has different defaults (128 hidden units, lower regularization and a
2-second stride). This runner explicitly supplies the authorized milestone
settings. The README describes T=1 versus T=10; T=100 is an exploratory follow-up.
The original milestone's full run configuration and predictions are unavailable,
so this is a controlled reconstruction, not verified exact historical reproduction.

The executed environment is the existing baseline/benchmark environment: PyTorch
2.14.1+cpu and torchvision distribution 0.29.1, rather than `requirements.txt`'s
2.8.0/0.23.0. It also uses pandas 3.0.6 rather than that file's <3 constraint.
Recorded versions are in baseline/feasibility provenance and
`requirements-baselines.txt`. No downgrade or new dependency installation was
performed: changing those versions would invalidate the specifically authorized
existing feature-cache namespace. This software difference is disclosed rather
than treated as evidence of exact historical numerical equivalence.

## Execution and recovery

`visual_context_experiment.py` reuses `load_image_encoder`, `FeatureCache.extract`,
`CachedSubtaskDataset`, `fit_temporal_model`, `run_epoch` and the baseline scoring
helper. It uses CPU and the existing 14-thread setting. A short thread-count
profile found no speed advantage from 4 or 1 thread; sampled outputs were
bit-identical to the existing cache. Image batch size starts at 16 and may halve
after a memory failure without changing the feature definition.

Extraction validates existing caches before reuse and completed caches after each
episode and again at the end. Arrays use the existing `.partial.npy`/atomic rename
and JSON-sidecar protocol. Failures are logged, diagnosed by exception type and
retried up to three times per episode. A restart reuses valid completed episodes;
partial files are never treated as valid caches. A final feature manifest records
all paths, shapes/frame counts, sizes and hashes. Data, features, weights,
checkpoints and virtual environments are Git-ignored.

As explicitly authorized, all target images (including test) are encoded before
training. This is fixed, per-frame preprocessing with an externally pretrained,
frozen evaluation-mode encoder; no fitted transform or batch-normalization update
uses test observations. Class weights and GRU fitting use training endpoints only.

Best checkpoints are saved during fitting. A completion marker is written after
each successfully fitted experiment. Completed experiments can be reloaded with
configuration checks; interruption within an unfinished training experiment
requires restarting that experiment, preserving its older checkpoints. The
existing trainer does not save optimizer/RNG state for exact mid-epoch recovery.
Progress, failures, throughput and system memory availability are logged in
`results/visual_context/execution.jsonl`; full terminal output is retained locally
in `.venv/visual_execution.log`. Idle system sleep inhibition is requested for
the active process and released when it exits; no display or permanent power
setting is changed.

After completing the three seed-42 experiments, the runner repeats seeds 43/44
only if primary training wall time is under two hours and available RAM is at
least 512 MiB. This decision uses resource measurements, never test performance.
All runs keep the split seed at 42. Seeds change initialization, dropout and
training sample order, not kitchens. No settings are tuned after test inspection.

## Transition-region evaluation

Active boundaries are the first frames of changed labels with active labels on
both sides; completion boundaries are excluded. Each endpoint is assigned its
signed distance to the nearest boundary, with ties assigned to the earlier one.
Near means absolute distance <=1 second. Before means [-1,0) seconds; after means
[0,1] seconds, including the boundary itself. This convention can give different
support counts before and after. The analysis is retrospective ground-truth
stratification, not online transition detection or a forecast of future changes.

Overall/near/away/before/after accuracy, three-class macro-F1, per-class precision,
recall/F1/support and confusion matrices use the same endpoints for all models.
Counts are pooled over endpoints; longer episodes contribute more endpoints.
Confusion rows are actual labels and columns predictions. Per-class zero
denominators contribute zero. **Before regions contain pick/place but no press;
after regions contain place/press but no pick in this collection.** Keeping the
fixed three-class vocabulary therefore gives before/after macro-F1 a ceiling of
2/3, even for perfect recognition. These F1 scores should not be compared directly
with overall/near/away scores whose ceiling is one. Before/after accuracy also
reflects different class mixtures, so a difference alone does not establish
transition response lag. Read the per-class scores and support alongside it.
Mean and sample SD across training seeds are
descriptive variability under one fixed split, not confidence intervals over
new kitchens. Paired seed differences are also descriptive, without p-values.

## Reproduction

Use the recorded project `.venv` and installed versions in the prior baseline and
feasibility provenance. No new packages are required.

```powershell
$env:TQDM_DISABLE = '1'
$env:MPLCONFIGDIR = Join-Path $env:TEMP 'cs230-matplotlib'
.\.venv\Scripts\python.exe -u -B visual_context_experiment.py --stage all
.\.venv\Scripts\python.exe -B visual_context_report.py
.\.venv\Scripts\python.exe -B audit_visual_context.py
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

`--stage extract` stops after validated full extraction; `--stage train` requires
complete compatible caches and resumes completed runs; `--stage summarize`
rebuilds tables without fitting. The default full command skips valid caches and
completed training. To deliberately fit fresh replicas, archive the existing
ignored run completion markers/checkpoints under a separate local directory first;
do not overwrite original evidence. This has not been necessary for execution.

## Limitations and team review questions

Only one successful composite task and two test kitchens are studied. Endpoint
correlation, known demonstration start time, completion exclusion, annotation
uncertainty and stereotyped successful progression limit generalization. Previously
reported milestone/test results motivated this follow-up, so the test collection
is not a pristine new research holdout. The current configuration schedule is
fixed, but exploratory T=100 results should be labeled accordingly. More seeds
do not replace additional tasks or independent kitchen splits.

The team should examine whether gains are consistent across seeds/classes and
before versus after boundaries, whether absolute gains justify longer history,
and whether annotation timing or task progression offers competing explanations.
Do not describe time-baseline accuracy as a fraction of visual performance
explained by time, or infer a causal mechanism or statistical significance from
descriptive differences alone.

## AI assistance disclosure

An OpenAI coding assistant inspected the repository, implemented and executed the
baseline and controlled visual runners, wrote tests and independent checks,
generated tables/figures and drafted this methodology/evidence note under the
team's instructions. Existing repository model implementations were reused. The
team must review the actual artifacts, decide its scientific interpretation,
write its own final report and check the course's disclosure requirements. This
document is a record of assistance, not a certification of course-policy compliance.
The audit is independent in the computational sense (separate reconstruction and
inference checks), not an external human or blinded scientific review; the same
assistant authored those checks.

## Audit and deliverable locations

All 26 automated tests passed, with no skips. Separate implementations reconstructed
raw annotation mappings, kitchen assignments, endpoints and transition distances;
recomputed metrics and sample SD; checked partial-cache rejection and valid-cache
reuse; and verified every selected checkpoint against its validation history.
All 514 feature files matched their recorded hashes and finite float16 shapes.
No identical state/action trajectory crossed splits. All 1,542 video headers
matched annotation frame counts and FPS. Representative raw camera views showed
rendered scenes with no visible label overlays in the inspected frames (a spot
check, not an exhaustive pixel audit).

The inference audit reloaded all nine selected checkpoints and reproduced all
96,741 validation/test endpoint predictions, including saved probabilities and
overall scores within floating-point tolerance. Cache-window checks and future-row
perturbation tests verified causal indexing. A separate encoder check replaced
the later 15 images in a 16-image batch: the current frame's embedding changed
by exactly zero, with batch-normalization buffers unchanged and all parameters
frozen. Core `data.py`, `features.py`,
`model.py` and `training.py` are unchanged from the pre-study repository state.
There was no experiment failure requiring retraining. An initial Windows test
cleanup failure was fixed by closing temporary memory maps; a plot label-overlap
issue was corrected and figures regenerated without changing metrics.

Files under `results/visual_context/` include:

- `comparison.csv`, `per_class.csv`, `aggregate_results.json`, `seed_summary.csv`
  and `paired_seed_differences.csv`: actual scores, full precision and variability.
- `primary_test_table.md`/`.csv`, `training_summary.csv`: primary comparison and
  every run's selected epoch, completed epochs, timing and checkpoint path.
- `seed<seed>_T<frames>/`: exact configuration, epoch history, validation/test
  predictions, regional metrics and confusion matrices. Baseline regional exports
  are in `majority/` and `elapsed_time/`; original baseline files are unchanged.
- `feature_manifest.csv`, `episode_splits.csv`, `window_manifest.csv`,
  `protocol.json`, `encoder_weights.json`, `feature_extraction.json` and
  `execution.jsonl`: data/cache identity, fixed design and persistent execution log.
- `inference_audit.json`, `scientific_audit.json`, `test_results.txt`, `execution_summary.json`: verification
  outcomes, checkpoint hashes and execution accounting.
- `figures/`: 300-DPI PNG and editable SVG comparisons, before/after analysis,
  seed-variation plots, all nine learning curves and primary confusion figures.
  Plot labels and representative curves/confusions were visually inspected.

Checkpoints are local under `runs/visual_context/seed<seed>_T<frames>/.../best_model.pt`;
`experiment_index.json` lists their exact locations. They and the 0.80-GiB shared
feature arrays are deliberately Git-ignored. A clone contains the derived results
but requires recovering local checkpoints/caches or rerunning the commands for
inference reproduction. Input-dependent tests explicitly skip when those ignored
inputs are absent; no tests were skipped on this execution machine.
