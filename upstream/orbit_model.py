"""Shared classifier, calibration, and abstention functions."""

import numpy as np
import torch
from scipy.special import softmax
from torch import nn

LABELS = ("low_inclination", "high_inclination", "eccentric")
RAW_WIDTH = 9


def representation(windows, physics):
    return windows if physics else windows[:, :, :RAW_WIDTH]


def summary(windows):
    return np.concatenate((windows.mean(axis=1), windows.std(axis=1),
                           windows.min(axis=1), windows.max(axis=1)), axis=1)


class Temporal(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(width, 24, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(24, 24, 5, padding=2),
            nn.GELU(),
        )
        self.head = nn.Linear(48, len(LABELS))

    def forward(self, windows):
        features = self.encoder(windows.transpose(1, 2))
        return self.head(torch.cat((features.mean(dim=-1), features.amax(dim=-1)), dim=1))


def logits(windows, artifact):
    normalized = (representation(windows, bool(artifact["physics"])) - artifact["mean"]) / artifact["scale"]
    if str(artifact["kind"]) == "summary":
        return summary(normalized) @ artifact["weight"].T + artifact["bias"]
    network = Temporal(normalized.shape[-1]).eval()
    network.load_state_dict({
        name: torch.from_numpy(artifact[f"weight__{name}"]) for name in network.state_dict()
    })
    with torch.inference_mode():
        return network(torch.as_tensor(normalized, dtype=torch.float32)).numpy()


def orbital_support(windows, label, center, scale):
    # Train-estimated class support in median eccentricity and inclination.
    points = np.median(windows[:, :, RAW_WIDTH:RAW_WIDTH + 2], axis=1)
    return np.abs((points - center[label]) / scale[label]).max(axis=1)


def classify(windows, artifact):
    prob = softmax(logits(windows, artifact).astype(np.float64) / float(artifact["temperature"]), axis=1)
    label = prob.argmax(axis=1)
    confidence = prob.max(axis=1)
    supported = orbital_support(windows, label, artifact["support_center"], artifact["support_scale"])
    return prob, label, confidence, supported
