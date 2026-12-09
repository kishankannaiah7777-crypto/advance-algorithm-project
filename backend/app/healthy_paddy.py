"""Optional Healthy Rice leaf classifier paired with a specific general crop export."""
import hashlib
from pathlib import Path

import torch
from torchvision.models import efficientnet_b3


class HealthyPaddy:
    def __init__(self, path: Path, base_path: Path, device):
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["version"] != 1 or hashlib.sha256(base_path.read_bytes()).hexdigest() != state["base_sha256"]:
            raise ValueError("Healthy Rice branch and base model do not match.")
        self.net = efficientnet_b3(weights=None)
        self.net.features.load_state_dict(state["features"])
        self.net.classifier = torch.nn.Identity()
        self.net = self.net.eval().to(device)
        self.weight = state["weight"].to(device)
        self.bias = state["bias"]
        self.means = state["means"].to(device)
        self.precision = state["precision"].to(device)
        self.max_distance = state["max_distance"]
        self.threshold = state["threshold"]

    @torch.inference_mode()
    def check(self, tensor):
        return self.check_feature(self.net(tensor)[0])

    @torch.inference_mode()
    def check_feature(self, feature):
        logit = feature @ self.weight + self.bias
        score = logit.item()
        distance = ((self.means-feature).square()*self.precision).sum(dim=1).min().item()
        if score >= 0 and distance <= self.max_distance:
            return score >= self.threshold, torch.sigmoid(logit).item(), distance
        return None
