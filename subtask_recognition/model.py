import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def choose_device():
    return torch.device("mps" if torch.backends.mps.is_available()
                        else "cuda" if torch.cuda.is_available() else "cpu")


def load_image_encoder(device):
    weights = ResNet18_Weights.IMAGENET1K_V1
    resnet = resnet18(weights=weights)
    encoder = nn.Sequential(*list(resnet.children())[:-1], nn.Flatten(start_dim=1))
    encoder.requires_grad_(False)
    return encoder.to(device).eval(), weights.transforms(), str(weights)


class TemporalSubtaskClassifier(nn.Module):
    def __init__(self, input_size=1536, hidden_size=128, num_layers=1, num_classes=3, dropout=0.2):
        super().__init__()
        self.normalization = nn.LayerNorm(input_size)
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
                          batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
                          bidirectional=False)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, num_classes))

    def forward(self, features):
        _, hidden = self.gru(self.normalization(features))
        return self.classifier(hidden[-1])
