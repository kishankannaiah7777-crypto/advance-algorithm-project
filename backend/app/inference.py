from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Protocol

from .schemas import Prediction


class InferenceUnavailable(Exception):
    pass


class DemoError(Exception):
    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        self.message = message


class InferenceService(Protocol):
    def predict(self, image: bytes, scenario: str | None = None) -> Prediction: ...


SCENARIOS = {
    "healthy": (True, "Wheat", "Healthy", .94, -8.4, 4.1, None),
    "diseased": (True, "Corn", "Blight", .87, -7.8, 5.0, None),
    "unfamiliar_crop": (False, None, None, None, -2.1, 17.8, "Unfamiliar crop appearance; prediction withheld."),
    "unfamiliar_disease": (False, None, None, None, -3.2, 14.2, "Unfamiliar crop condition; prediction withheld."),
    "non_agricultural": (False, None, None, None, -1.3, 23.6, "The image shows a non-crop subject. Upload a crop leaf to analyze its condition."),
    "low_confidence": (False, None, None, None, -5.0, 9.4, "Evidence is unreliable; prediction withheld."),
}


class MockInferenceService:
    def predict(self, image: bytes, scenario: str | None = None) -> Prediction:
        started = time.perf_counter()
        scenario = scenario or "healthy"
        if scenario == "invalid_upload":
            raise DemoError(422, "Demo: invalid upload was simulated.")
        if scenario == "backend_failure":
            raise DemoError(503, "Demo: backend failure was simulated.")
        if scenario not in SCENARIOS:
            raise DemoError(422, "Unknown mock scenario.")
        accepted, crop, condition, confidence, energy, distance, reason = SCENARIOS[scenario]
        return Prediction(accepted=accepted, crop=crop, condition=condition,
                          rejection_kind="irrelevant" if scenario == "non_agricultural" else None,
                          confidence=confidence, energy_score=energy,
                          mahalanobis_distance=distance, rejection_reason=reason,
                          inference_time_ms=round((time.perf_counter() - started) * 1000, 2),
                          is_mock=True)


class ModelInferenceService:
    def __init__(self, artifact_dir: Path):
        required = ["model.pt", "class_map.json", "preprocess.json", "ood_calibration.json", "ood_stats.npz", "evaluation.json"]
        missing = [name for name in required if not (artifact_dir / name).is_file()]
        if missing:
            raise InferenceUnavailable("Missing model artifacts: " + ", ".join(missing))
        self.artifact_dir = artifact_dir
        self.class_map = json.loads((artifact_dir / "class_map.json").read_text(encoding="utf-8"))
        self.preprocess = json.loads((artifact_dir / "preprocess.json").read_text(encoding="utf-8"))
        self.calibration = json.loads((artifact_dir / "ood_calibration.json").read_text(encoding="utf-8"))
        evaluation = json.loads((artifact_dir / "evaluation.json").read_text(encoding="utf-8"))
        if evaluation.get("experimental"):
            raise InferenceUnavailable("This export is experimental and cannot serve the general prediction API.")
        if evaluation.get("smoke_test") or not self.calibration.get("calibrated") or self.calibration.get("version") != 2:
            raise InferenceUnavailable("A full export with version 2 OOD calibration is required. Run python train.py --resume.")
        try:
            import numpy as np
            import torch
            from torchvision.models import efficientnet_b3
            from torchvision import transforms
            from PIL import Image, ImageOps
        except ImportError as exc:
            raise InferenceUnavailable("Install backend/requirements-model.txt for model mode.") from exc
        self.np, self.torch, self.Image, self.ImageOps = np, torch, Image, ImageOps
        self.device = torch.device("cuda" if os.getenv("MODEL_DEVICE") == "cuda" and torch.cuda.is_available() else "cpu")
        model = efficientnet_b3(weights=None)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, len(self.class_map))
        model.load_state_dict(torch.load(artifact_dir / "model.pt", map_location="cpu", weights_only=True))
        self.model = model.to(self.device).eval()
        self.healthy_paddy = None
        branch = artifact_dir / "healthy_paddy.pt"
        if branch.is_file():
            from .healthy_paddy import HealthyPaddy
            self.healthy_paddy = HealthyPaddy(branch, artifact_dir / "model.pt", self.device)
            self.class_map.append({"label": "Rice_Healthy", "crop": "Rice", "condition": "Healthy"})
        self.condition_head = None
        if (artifact_dir / "condition_head.pt").is_file():
            from .condition_head import ConditionHead
            self.condition_head = ConditionHead(artifact_dir, [r["label"] for r in self.class_map], self.device)
        from .relevance import SubjectDetector, REVISION
        self.subject_detector = SubjectDetector()
        self.panicle_weights = None
        panicle_path = artifact_dir / "panicle.json"
        if panicle_path.is_file():
            panicle = json.loads(panicle_path.read_text(encoding="utf-8"))
            weights = np.asarray(panicle["grain_weights"], dtype=np.float32)
            if panicle["revision"] != REVISION or weights.shape != (512,) or not np.isfinite(weights).all():
                raise InferenceUnavailable("Incompatible grain-head recognition export.")
            self.panicle_weights = weights
            self.panicle_cutoff = float(panicle["grain_min"]) - float(panicle["grain_bias"])
            if not np.isfinite(self.panicle_cutoff):
                raise InferenceUnavailable("Invalid grain-head recognition cutoff.")
        self.transform = transforms.Compose([
            transforms.Resize((self.preprocess["size"], self.preprocess["size"])),
            transforms.ToTensor(), transforms.Normalize(self.preprocess["mean"], self.preprocess["std"]),
        ])
        stats = np.load(artifact_dir / "ood_stats.npz")
        self.means = stats["means"]
        self.precision = stats["precision"]

    def predict(self, image: bytes, scenario: str | None = None) -> Prediction:
        if scenario:
            raise DemoError(422, "Mock scenarios are unavailable in model mode.")
        from io import BytesIO
        started = time.perf_counter()
        with self.Image.open(BytesIO(image)) as raw:
            rgb = self.ImageOps.exif_transpose(raw).convert("RGB")
            embedding = self.subject_detector.encode(rgb)
            subject = self.subject_detector.classify_embedding(embedding)
            if subject == "irrelevant":
                return Prediction(accepted=False, rejection_kind="irrelevant",
                                  rejection_reason="This photo appears to show a non-crop subject. Upload a photo of a crop leaf.",
                                  inference_time_ms=round((time.perf_counter() - started) * 1000, 2), is_mock=False)
            if subject == "withheld":
                return Prediction(accepted=False, rejection_reason="Unable to identify a crop leaf reliably. Try a clearer leaf close-up.",
                                  inference_time_ms=round((time.perf_counter() - started) * 1000, 2), is_mock=False)
            if self.panicle_weights is not None and float(self.panicle_weights @ embedding) >= self.panicle_cutoff:
                return Prediction(accepted=False, photo_subject="grain_head", is_mock=False,
                                  rejection_reason="Grain heads are visible. The model cannot reliably distinguish healthy grain heads from diseased ones in field photos.",
                                  inference_time_ms=round((time.perf_counter() - started) * 1000, 2))
            tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        if self.healthy_paddy is not None:
            with self.torch.inference_mode():
                rice_feature = self.healthy_paddy.net(tensor)[0]
            healthy = self.healthy_paddy.check_feature(rice_feature)
            if healthy is not None:
                confirmed, confidence, distance = healthy
                if not confirmed:
                    return Prediction(accepted=False, mahalanobis_distance=distance, is_mock=False,
                                      rejection_reason="The healthy and diseased leaf appearances overlap. Prediction withheld.",
                                      inference_time_ms=round((time.perf_counter() - started) * 1000, 2))
                index = len(self.class_map) - 1
                if self.condition_head is not None:
                    with self.torch.inference_mode():
                        general = self.model.avgpool(self.model.features(tensor)).flatten(1)
                    index, confidence = self.condition_head.choose(general, rice_feature, index, confidence)
                label = self.class_map[index]
                return Prediction(accepted=True, crop=label["crop"], condition=label["condition"], confidence=confidence,
                                  mahalanobis_distance=distance, is_mock=False,
                                  inference_time_ms=round((time.perf_counter() - started) * 1000, 2))
        with self.torch.inference_mode():
            features = self.model.avgpool(self.model.features(tensor)).flatten(1)
            logits = self.model.classifier(features)
            probs = self.torch.softmax(logits, dim=1)[0]
            confidence, index = probs.max(dim=0)
            energy = -self.torch.logsumexp(logits, dim=1).item()
            vector = features[0].cpu().numpy()
        delta = self.means - vector
        distance = float(self.np.min(self.np.einsum("ki,i,ki->k", delta, self.precision, delta)))
        cal = self.calibration
        z_energy = float(self.np.clip((energy - cal["energy_center"]) / cal["energy_scale"], -cal["score_clip"], cal["score_clip"]))
        z_distance = float(self.np.clip((distance - cal["distance_center"]) / cal["distance_scale"], -cal["score_clip"], cal["score_clip"]))
        risk = cal["intercept"] + cal["energy_weight"] * z_energy + cal["distance_weight"] * z_distance
        accepted = bool(risk <= cal["threshold"])
        if accepted and self.condition_head is not None:
            index, confidence = self.condition_head.choose(features, rice_feature, int(index), float(confidence))
        label = self.class_map[int(index)] if accepted else None
        return Prediction(accepted=accepted, crop=label["crop"] if label else None,
                          condition=label["condition"] if label else None,
                          confidence=float(confidence) if accepted else None,
                          energy_score=float(energy), mahalanobis_distance=distance,
                          rejection_reason=None if accepted else "This image did not match supported crop conditions closely enough; prediction withheld. Check supported classes or try a clear leaf close-up.",
                          inference_time_ms=round((time.perf_counter() - started) * 1000, 2), is_mock=False)


def resolve_mode() -> str:
    mode = os.getenv("INFERENCE_MODE", "auto").lower()
    if mode == "auto":
        artifact_dir = Path(os.getenv("MODEL_DIR", "artifacts/full"))
        return "model" if (artifact_dir / "model.pt").is_file() else "mock"
    return mode


def load_service() -> tuple[InferenceService | None, str | None]:
    if resolve_mode() == "mock":
        return MockInferenceService(), None
    try:
        return ModelInferenceService(Path(os.getenv("MODEL_DIR", "artifacts/full"))), None
    except (ImportError, InferenceUnavailable, OSError, ValueError, RuntimeError) as exc:
        return None, str(exc)
