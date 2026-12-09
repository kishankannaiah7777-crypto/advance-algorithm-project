"""Condition refinement for photos already accepted by the calibrated crop service."""
import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F


class ConditionHead:
    def __init__(self, directory: Path, labels: list[str], device):
        path = directory / "condition_head.pt"
        self.artifact_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["version"] != 1 or state["labels"] != labels:
            raise ValueError("Condition head class order does not match the live export.")
        for name, key in [("model.pt", "base_sha256"), ("healthy_paddy.pt", "rice_sha256")]:
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != state[key]:
                raise ValueError(f"Condition head does not match {name}.")
        self.weight = state["weights"].to(device)
        self.bias = state["bias"].to(device)
        self.threshold = float(state["threshold"])
        if (self.weight.shape != (len(labels), 3072) or self.bias.shape != (len(labels),)
                or not torch.isfinite(self.weight).all() or not torch.isfinite(self.bias).all()
                or not 0 <= self.threshold <= 1):
            raise ValueError("Invalid condition head parameters.")

    @torch.inference_mode()
    def choose(self, general, rice, index, confidence):
        inputs = torch.cat([F.normalize(v.reshape(1, -1)) for v in (general, rice)], dim=1)
        scores = F.linear(inputs, self.weight, self.bias).softmax(dim=1)[0]
        score, selected = scores.max(dim=0)
        if score.item() >= self.threshold and selected.item() != index:
            return selected.item(), score.item()
        return index, confidence
