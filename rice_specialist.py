"""Calibrate a crop-confirmed Rice path from the field-adapted model.

The original general model remains the default. This service is used only when
the user explicitly identifies the crop as rice/paddy.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve

import field_adapt
import train as base

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts/field_candidate"


def samples_from_manifest(path: Path, source: str):
    manifest = json.loads(path.read_text())
    return {name: [base.Sample(ROOT / relative,
                   field_adapt.FIELD_LABELS[(ROOT / relative).parent.name] if source == "paddy_doctor" else (ROOT / relative).parent.name,
                   source)
                   for relative in paths] for name, paths in manifest.items()}


def raw_ood(label: str):
    return [base.Sample(path, label, "paddy_doctor")
            for path in sorted((base.DATA / "paddy_doctor/images" / label).glob("*"))
            if path.suffix.lower() in base.IMAGE_SUFFIXES]


def main():
    base.setup_logging(OUT)
    primary = samples_from_manifest(ROOT / "artifacts/full/split_manifest.json", "primary")
    field = samples_from_manifest(OUT / "field_split_manifest.json", "paddy_doctor")
    class_map = json.loads((OUT / "class_map.json").read_text())
    labels = [r["label"] for r in class_map]
    label_to_index = {name: i for i, name in enumerate(labels)}
    rice_indices = [i for i, r in enumerate(class_map) if r["crop"] == "Rice"]
    rice_labels = [labels[i] for i in rice_indices]
    reference = [base.Sample(s.path, s.label, "reference") for group in [*primary.values(), *field.values()] for s in group]
    field_ood_cal, _ = base.deduplicate(raw_ood(field_adapt.OOD_CAL_LABEL), reference)
    field_ood_test, _ = base.deduplicate(raw_ood(field_adapt.OOD_TEST_LABEL),
        [*reference, *[base.Sample(s.path, s.label, "reference") for s in field_ood_cal]])
    cifar_revision = json.loads((ROOT / "artifacts/full/source_manifest.json").read_text())["cifar10"]["revision"]
    cifar_cal, cifar_test = base.cifar_sets(cifar_revision, False)
    model = field_adapt.candidate_model(labels)
    model.load_state_dict(torch.load(OUT / "model.pt", map_location="cpu", weights_only=True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    stats = np.load(OUT / "ood_stats.npz")
    means, precision = stats["means"][rice_indices], stats["precision"]

    def extract(samples):
        return base.extract_features(model, samples, label_to_index, device, 8)

    known_cal = [s for s in [*primary["validation"], *field["validation"]] if s.label in rice_labels]
    known_test = [s for s in [*primary["test"], *field["test"]] if s.label in rice_labels]
    other_cal = [s for s in primary["validation"] if s.label not in rice_labels]
    other_test = [s for s in primary["test"] if s.label not in rice_labels]
    ood_cal = [*other_cal, *field_ood_cal, *cifar_cal]
    ood_test = [*other_test, *field_ood_test, *cifar_test]
    base.LOGGER.info("Rice calibration known %d, OOD %d; test known %d, OOD %d",
                     len(known_cal), len(ood_cal), len(known_test), len(ood_test))
    kf, kl, _ = extract(known_cal)
    of, ol, _ = extract(ood_cal)
    def confidence(logits):
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return (exp / exp.sum(axis=1, keepdims=True)).max(axis=1)
    known_cal_confidence = confidence(kl[:, rice_indices])
    ke, kd = base.score_components(kf, kl[:, rice_indices], means, precision)
    oe, od = base.score_components(of, ol[:, rice_indices], means, precision)
    calibration = base.calibrate_scores(ke, kd, oe, od, False)
    calibration.update({"crop": "Rice", "class_indices": rice_indices,
                        "known_labels": rice_labels, "ood_calibration_classes": [field_adapt.OOD_CAL_LABEL],
                        "ood_test_classes": [field_adapt.OOD_TEST_LABEL]})
    base.write_json(OUT / "rice_calibration.json", calibration)
    tf, tl, truth = extract(known_test)
    xf, xl, _ = extract(ood_test)
    rice_logits = tl[:, rice_indices]
    known_confidence = confidence(rice_logits)
    ood_confidence = confidence(xl[:, rice_indices])
    predicted = np.array(rice_indices)[rice_logits.argmax(axis=1)]
    known_risk = base.risk_scores(tf, rice_logits, means, precision, calibration)
    ood_risk = base.risk_scores(xf, xl[:, rice_indices], means, precision, calibration)
    confidence_threshold = float(np.quantile(known_cal_confidence, .05))
    base.write_json(OUT / "rice_confidence_audit.json", {
        "validation_confidence_threshold_at_95pct_known_coverage": confidence_threshold,
        "test_known_coverage_with_confidence_and_ood_gate": float(np.mean(
            (known_confidence >= confidence_threshold) & (known_risk <= calibration["threshold"]))),
        "test_ood_rejection_with_confidence_and_ood_gate": float(np.mean(
            (ood_confidence < confidence_threshold) | (ood_risk > calibration["threshold"]))),
        "test_unseen_rice_disease_rejection_with_both": float(np.mean(
            (ood_confidence[len(other_test):len(other_test)+len(field_ood_test)] < confidence_threshold) |
            (ood_risk[len(other_test):len(other_test)+len(field_ood_test)] > calibration["threshold"]))),
    })
    fpr, tpr, _ = roc_curve(np.r_[np.ones(len(known_risk)), np.zeros(len(ood_risk))],
                            np.r_[-known_risk, -ood_risk])
    fpr95 = float(fpr[np.flatnonzero(tpr >= .95)[0]])
    test_result = {"known_test_count": len(known_test), "ood_test_count": len(ood_test),
                   "accuracy": float(accuracy_score(truth, predicted)),
                   "macro_f1": float(f1_score(truth, predicted, labels=rice_indices, average="macro", zero_division=0)),
                   "auroc": float(roc_auc_score(np.r_[np.zeros(len(known_risk)), np.ones(len(ood_risk))],
                                            np.r_[known_risk, ood_risk])),
                   "fpr95": fpr95,
                   "known_coverage": float(np.mean(known_risk <= calibration["threshold"])),
                   "ood_rejection": float(np.mean(ood_risk > calibration["threshold"])),
                   "confusion_matrix": {"labels": rice_labels,
                       "values": confusion_matrix(truth, predicted, labels=rice_indices).tolist()},
                   "subgroups": {}}
    offsets = [("other_crops", 0, len(other_test)),
               ("unseen_rice_disease", len(other_test), len(other_test) + len(field_ood_test)),
               ("cifar10", len(other_test) + len(field_ood_test), len(ood_test))]
    for name, start, stop in offsets:
        test_result["subgroups"][name] = {"count": stop - start,
            "rejection": float(np.mean(ood_risk[start:stop] > calibration["threshold"]))}
    field_start = len([s for s in primary["test"] if s.label in rice_labels])
    for name, start, stop in (("primary_rice", 0, field_start), ("field_rice", field_start, len(known_test))):
        test_result["subgroups"][name] = {"count": stop - start,
            "accuracy": float(accuracy_score(truth[start:stop], predicted[start:stop])),
            "coverage": float(np.mean(known_risk[start:stop] <= calibration["threshold"]))}
    base.write_json(OUT / "rice_evaluation.json", test_result)
    base.LOGGER.info("Rice specialist test: %s", test_result)


if __name__ == "__main__":
    main()
