# Robot-Subtask-Predictor
Training and Testing to see if a NN can predict robot subtasks when fed video input with specific temporal windows. RoboCasa365 Dataset

## Model architecture

![Robot subtask recognition architecture](docs/figures/robot-subtask-architecture.png)

A shared, frozen ImageNet-pretrained ResNet-18 encodes the three camera views.
Their features are concatenated at each timestep and passed through LayerNorm,
a GRU, dropout, and a four-class linear classifier to predict the current subtask.

[Download PDF](docs/figures/robot-subtask-architecture.pdf) ·
[Editable SVG](docs/figures/robot-subtask-architecture.svg)
