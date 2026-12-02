# Laptop visual GRU feasibility benchmark

Measured on the local Windows laptop using the existing project environment.
No full-dataset extraction, full model training, visual test-set evaluation,
architecture change, dependency installation, or weight download was performed.
Five small training probes per window were run solely to measure throughput;
their models were discarded, with no checkpoints or performance scores saved.

## Hardware and environment

- Intel Core Ultra 5 125H: 14 physical cores, 18 logical processors.
- Physical RAM: 16,506,171,392 bytes (15.37 GiB); free RAM at initial inspection:
  1,706,596 KiB (1.63 GiB). Other applications were using most RAM.
- Intel Arc integrated graphics. Windows reports approximately 2 GiB AdapterRAM;
  this is not a measurement of the total available shared GPU memory.
- PyTorch 2.14.1+cpu; CUDA build absent; CUDA, MPS and Intel XPU unavailable.
  The existing automatic device selector therefore chooses CPU. CPU MKLDNN is
  available. Default intra-op/inter-op thread counts were both 14; no tuning.
- Existing ImageNet ResNet-18 weights were reused from the Torch hub cache:
  `C:/Users/Shantanu/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth` (46.8 MB).

## What was measured

The unchanged `load_image_encoder` and `FeatureCache.extract` implementations were
used: frozen ImageNet ResNet-18, evaluation/inference mode, resize 256 and center
crop 224, standard normalization, three sequential cameras, image batches of 16,
512 features per camera and float16 `[frames,1536]` arrays. Every frame, including
completion, was encoded. Timings include video decoding, transformations, model
inference, feature copying, flushing and writing cache metadata. They exclude
dataset loading, encoder setup/synthetic warm-up (3.76 seconds), and subsequent
cache validation. Each completed cache was validated using the existing checker.

Five training demonstrations were selected deterministically at the 10th, 30th,
50th, 70th and 90th length ranks. This avoids test image extraction before model
selection. It covers three training kitchens, not all kitchens or extreme lengths.

| Episode | Frames | Camera images | Wall seconds | Camera images/second |
|---|---:|---:|---:|---:|
| 365 | 411 | 1,233 | 59.05 | 20.88 |
| 396 | 480 | 1,440 | 36.04 | 39.96 |
| 191 | 526 | 1,578 | 53.76 | 29.35 |
| 71 | 606 | 1,818 | 51.71 | 35.16 |
| 14 | 749 | 2,247 | 101.87 | 22.06 |
| Total | 2,772 | 8,316 | 302.43 | 27.50 |

Windows working-set/private-commit counters were sampled every 0.2 seconds.
Extraction peak sampled resident memory: **569.8 MiB**; OS lifetime peak working
set: **572.3 MiB**. Peak sampled private commit: **1.15 GiB**. These are whole-process
values, including Python/PyTorch and annotations, not encoder-only incremental
allocations. Windows substantially trimmed the resident working set during the
run; low resident memory is not proof that paging or other memory pressure is absent.
Sampling can miss short peaks; lifetime working-set counters supplement it.

## Full extraction estimate

The target collection contains 279,534 frames across 514 episodes, requiring
838,602 camera images. At the measured pooled throughput:

`838602 / (8316 / 302.4335898) = 30,498 seconds = 8.47 hours`.

Using the fastest and slowest individual rates gives **5.83–11.16 hours**. This
is a sensitivity range, not a confidence interval or guaranteed runtime bound.
Background load, memory pressure, thermal throttling, power settings and decoding
variation may move a sustained run outside it. Train+validation extraction alone
projects to 6.75 hours, with test deferred for another 1.72 hours. These are
from-scratch estimates; reusing the benchmark caches saves the already completed
8,316 image encodings (about five measured minutes).

One full shared cache needs **858,728,448 array-data bytes (0.80 GiB)** plus small
headers/metadata. Both window lengths reuse it; there is no second ResNet pass.
The downloaded archive is 943,380,480 bytes, extracted dataset 940,301,968 bytes,
including 610,560,246 video bytes. Existing available disk space is ample; RAM and
runtime are the practical constraints.

## GRU microbenchmark and estimates

The existing `TemporalSubtaskClassifier`, `CachedSubtaskDataset` and `run_epoch`
were used on actual cached training features. Configuration follows the README
milestone: hidden size 32, one unidirectional layer, dropout 0.5, batch size 64,
AdamW learning rate/weight decay 0.001, training-derived class weights and norm-1
clipping. Each probe used 320 evenly spaced selected-training windows: five
optimizer batches and five evaluation batches. Evaluation timing uses those same
training windows for throughput only; it is not validation performance.

| Quantity | Single frame T=1 | Five seconds T=100 |
|---|---:|---:|
| Trainable parameters | 153,891 | 153,891 |
| Float32 feature input per batch | 0.375 MiB | 37.5 MiB |
| Five training batches | 0.451 s | 1.073 s |
| Five evaluation batches | 0.074 s | 0.460 s |
| Estimated train+validation per epoch | 22.9 s | 59.4 s |
| Estimated 20 epochs | 7.6 min | 19.8 min |
| Estimated final test pass | 1.2 s | 7.6 s |
| Peak sampled process resident memory | 271.1 MiB | 426.6 MiB |
| Peak sampled process private commit | 1.04 GiB | 1.35 GiB |

Epoch estimates scale training throughput to 15,372 endpoints and evaluation
throughput to 5,447 endpoints, both with a 0.5-second stride. A full epoch has
241 training and 86 validation batches; the final test has 83 batches. Five-second
windows contain all 100 successive frames, not temporally subsampled images.

These are rough microbenchmark extrapolations, not measured complete epochs.
They include initial optimizer allocation, and use a tiny, warm subset of the
cache. Full shuffling, wider cache access, CSV/checkpoint writing, background load
and early stopping will change actual times. Memory figures follow encoder
deletion in the same process and can include retained allocator/library memory;
they are not isolated GRU-only requirements. The cached dataset uses memory maps
and a 16-episode LRU, so full features need not be copied into RAM at once.

The current target notebook's **128-hidden-unit default is different**. Its
643,203-parameter configuration was not timed; do not apply these training
estimates to it. No claim about visual-model accuracy follows from these probes.

## Cache reuse and reproduction

No visual arrays existed before this benchmark. The five valid new caches are at:

`feature_cache/preparecoffee_target/0175499eb9c3c340/episode_<ID>.npy`

with matching JSON sidecars. They total 8,516,224 bytes of arrays and can be reused
by both experiments in this environment. Torch/torchvision, preprocessing,
dataset fingerprint and per-video file metadata must remain compatible. The
historical Mac cache path is not available locally and has a different key.

Raw measurements: `benchmark.json`, `extraction_benchmark.csv`,
`gru_microbenchmark.csv`; read-only hardware observations: `hardware.json`.
The benchmark implementation is the root `benchmark_visual.py` script. Its
original executed location was `.venv/benchmark_visual.py`; it was then preserved
at the repository root with configurable output/cache paths. To repeat without
overwriting or mistaking existing caches for fresh encoding:

```powershell
$env:TQDM_DISABLE = '1'
.\.venv\Scripts\python.exe -B benchmark_visual.py `
  --cache-root .venv/rebenchmark_features --output .venv/rebenchmark_results
```

The script always selects only five training episodes and refuses selected cache
hits. The command above is documentation only and has not been executed. The
original benchmark caches are Git-ignored. Model/data/training implementations
were unchanged. CPU reproduction is feasible; extraction dominates the budget.
Allow an overnight extraction window and keep substantial free RAM and stable
power/cooling. Full extraction and model training still await authorization.
