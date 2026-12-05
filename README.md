# Robot-Subtask-Predictor
Training and Testing to see if a NN can predict robot subtasks when fed video input with specific temporal windows. RoboCasa365 Dataset

## Temporal progression baselines

CPU-only majority-class and elapsed-time baselines, executed target-data results,
transition analysis, and reproduction commands are documented in
[the temporal baseline report](docs/temporal_baselines.md).
Actual CSV/JSON results and figures are in `results/temporal_baselines/`.

## Controlled visual-context study

Nine CPU experiments compare T=1, T=10 and T=100 using seeds 42, 43 and 44,
with fixed kitchens and the same endpoints as the timing baselines.
[Research evidence, limitations and reproduction commands](docs/visual_context_research.md)
include the measured primary results and variation across seeds.
[Mean/SD results](results/visual_context/seed_summary.csv),
[primary comparison](results/visual_context/primary_test_table.md), and
[figures](results/visual_context/figures/) are saved alongside all predictions.
Checkpoints and shared feature arrays remain local and Git-ignored.

## PrepareCoffee GRU milestone

![Robot subtask recognition architecture](docs/figures/robot-subtask-architecture.png)

A shared, frozen ImageNet-pretrained ResNet-18 encodes the three camera views.
Their features are concatenated at each timestep and passed through LayerNorm,
a GRU, dropout, and a linear classifier to predict the current subtask.
The three predicted actions are pick up mug, place mug, and press start.
Windows whose final frame is labeled task complete are excluded from training,
validation, and testing.

The diagram shows the milestone configuration with one unidirectional GRU layer,
32 hidden units, and head dropout of 0.50. The experiment compares a single
timestep (0.05 s, T=1) with 0.5 s of history (T=10) on the PrepareCoffee target
dataset at 20 FPS with a fixed 0.5 s prediction stride.
[Project Milestone document, Updated tab](https://docs.google.com/document/d/1WmVNMvsshwS5cvJXXnLt_MtPUyQ1WRqU1HJoLXudb_Y/edit?tab=t.ukwo2crnkzlp)

Training uses AdamW, learning rate and weight decay 1e-3, batch size 64, weighted
cross-entropy, gradient clipping at norm 1, at most 20 epochs, and early stopping
after five epochs without sufficient validation improvement. Notebook defaults
are configured separately from these milestone figures.

[Download PDF](docs/figures/robot-subtask-architecture.pdf) ·
[Editable SVG](docs/figures/robot-subtask-architecture.svg)

## Causal MS-TCN++

![Causal MS-TCN++ architecture](docs/figures/robot-subtask-mstcnpp-architecture.png)

Causal MS-TCN++ reuses the frozen three-camera encoder. The multi-task experiment
runs on the RoboCasa365 target or pretrain collection. Its output vocabulary
comes from the selected tasks and their active subtask annotations. The five
default target tasks have 19 task-qualified classes.
[Implementation](subtask_recognition/mstcn.py) ·
[Experiment notebook](train_mstcnpp_multicomposite.ipynb)

The notebook configures 11 dual-dilation layers for prediction generation and
three refinement stages with 10 residual layers each. Every temporal convolution
uses left-only padding. Each refinement receives the previous stage's softmax
probabilities.

The notebook scores active endpoints on the same prediction grid in both
fixed-window and full-history modes. It defaults to a 2-second window and a
0.5-second prediction stride. By default, class-weighted cross-entropy supervises
all stages and temporal smoothing is off. Metrics use only the final stage.

[Download PDF](docs/figures/robot-subtask-mstcnpp-architecture.pdf) ·
[Editable SVG](docs/figures/robot-subtask-mstcnpp-architecture.svg)

Experimental Results:
https://drive.google.com/drive/folders/1ZeQx1xezkzsTjQUEJYqDh5N740wSfiyE?usp=sharing

