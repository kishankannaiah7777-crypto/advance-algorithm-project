"""Train and evaluate an experimental crop-confirmed rice classifier.

Five supported conditions can produce a result. Four additional rice conditions
are learned solely as explicit rejection examples. Downy mildew remains unseen
through training and calibration for a final agricultural OOD test.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve

import field_adapt
import train as base

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts/rice_specialist"
UNSUPPORTED = {"bacterial_leaf_streak", "bacterial_panicle_blight", "dead_heart", "hispa"}
HOLDOUT = "downy_mildew"
RAW_LABELS = set(field_adapt.FIELD_LABELS) | UNSUPPORTED | {HOLDOUT}


def extract_missing():
    import hashlib
    import pyarrow.parquet as pq
    target = base.DATA / "paddy_doctor/images"
    missing = {label for label in RAW_LABELS if not (target / label).is_dir()}
    if not missing:
        return
    for shard in sorted((base.DATA / "paddy_doctor/data").glob("*.parquet")):
        reader = pq.ParquetFile(shard)
        names = json.loads(reader.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
        for batch in reader.iter_batches(batch_size=64):
            for row in batch.to_pylist():
                raw = names[row["label"]]
                if raw not in missing or not row["image"].get("bytes"):
                    continue
                content = row["image"]["bytes"]
                digest = hashlib.sha256(content).hexdigest()
                suffix = Path(row["image"].get("path") or "image.jpg").suffix.lower()
                if suffix not in base.IMAGE_SUFFIXES:
                    suffix = ".jpg"
                path = target / raw / (digest + suffix)
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    path.write_bytes(content)


def label_for(raw):
    return field_adapt.FIELD_LABELS.get(raw, "Unsupported_" + raw)


def samples():
    extract_missing()
    target = base.DATA / "paddy_doctor/images"
    return [base.Sample(path, label_for(raw), "paddy_doctor") for raw in sorted(RAW_LABELS)
            for path in sorted((target / raw).glob("*")) if path.suffix.lower() in base.IMAGE_SUFFIXES]


def split_field(original):
    reference = [base.Sample(s.path, s.label, "reference") for group in original.values() for s in group]
    reference += [base.Sample(p, "Rice_Blast", "reference") for p in field_adapt.CHALLENGE_FILES if p.is_file()]
    clean, report = base.deduplicate(samples(), reference)
    grouped = defaultdict(list)
    for s in clean:
        grouped[s.path.parent.name].append(s)
    if set(grouped) != RAW_LABELS:
        raise RuntimeError(f"Rice source missing classes after deduplication: {RAW_LABELS-set(grouped)}")
    rng = random.Random(base.SEED)
    split = {key: [] for key in ("train", "validation", "test")}
    for raw in sorted(RAW_LABELS - {HOLDOUT}):
        group = sorted(grouped[raw], key=lambda s: str(s.path))
        rng.shuffle(group)
        n = len(group)
        test_n, val_n = max(1, round(.15*n)), max(1, round(.15*n))
        split["test"] += group[:test_n]
        split["validation"] += group[test_n:test_n+val_n]
        split["train"] += group[test_n+val_n:]
    base.LOGGER.info("Rice field split: %s; unseen %d; removed %d near duplicates",
                     {k: len(v) for k,v in split.items()}, len(grouped[HOLDOUT]),
                     report["duplicate_or_unreadable"])
    base.write_json(OUT / "preflight.json", {"source": field_adapt.SOURCE_ID,
        "revision": field_adapt.SOURCE_REVISION,
        "split_counts": {k: dict(Counter(s.label for s in v)) for k,v in split.items()},
        "unseen_class": HOLDOUT, "unseen_count": len(grouped[HOLDOUT]),
        "deduplication": {"removed": report["duplicate_or_unreadable"], "conflicts": report["conflicts"]},
        "challenge_excluded": [str(p) for p in field_adapt.CHALLENGE_FILES if p.is_file()]})
    base.write_json(OUT / "split_manifest.json", {k: [str(s.path.relative_to(ROOT)) for s in v] for k,v in split.items()})
    return split, grouped[HOLDOUT]


def initialize(labels):
    old_map = json.loads((ROOT / "artifacts/field_candidate/class_map.json").read_text())
    old_index = {r["label"]: i for i,r in enumerate(old_map)}
    prior = torch.load(ROOT / "artifacts/field_candidate/model.pt", map_location="cpu", weights_only=True)
    model = base.build_model(len(labels), pretrained=False)
    state = model.state_dict()
    for key, value in prior.items():
        if not key.startswith("classifier.1."):
            state[key] = value
    for i, label in enumerate(labels):
        if label in old_index:
            state["classifier.1.weight"][i] = prior["classifier.1.weight"][old_index[label]]
            state["classifier.1.bias"][i] = prior["classifier.1.bias"][old_index[label]]
    model.load_state_dict(state)
    return model


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate crop-confirmed rice classifier")
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    base.setup_logging(OUT)
    random.seed(base.SEED)
    np.random.seed(base.SEED)
    torch.manual_seed(base.SEED)
    original, _ = field_adapt.original_splits()
    field, unseen = split_field(original)
    supported = sorted(set(field_adapt.FIELD_LABELS.values()))
    labels = sorted({s.label for s in field["train"]})
    known_primary = {k: [s for s in v if s.label in supported] for k,v in original.items()}
    rng = random.Random(base.SEED)
    train_samples = []
    for label in labels:
        group = [s for s in field["train"] if s.label == label]
        train_samples += rng.sample(group, min(len(group), 650 if label in {"Rice_Blast", "Rice_Healthy"} else 400))
    for label in supported:
        group = [s for s in known_primary["train"] if s.label == label]
        train_samples += rng.sample(group, min(len(group), 120))
    rng.shuffle(train_samples)
    base.LOGGER.info("Rice specialist train %d: %s", len(train_samples), dict(Counter(s.label for s in train_samples)))
    model = initialize(labels)
    model, device, batch, to_index = field_adapt.train_candidate(model, labels, train_samples,
        known_primary["validation"], field["validation"], OUT, args.epochs)
    supported_indices = [to_index[label] for label in supported]
    train_known = [s for s in [*known_primary["train"], *field["train"]] if s.label in supported]
    train_features, _, train_targets = base.extract_features(model, train_known, to_index, device, batch)
    means = np.stack([train_features[train_targets == i].mean(axis=0) for i in supported_indices])
    centered = train_features - np.stack([means[supported_indices.index(i)] for i in train_targets])
    precision = 1 / (centered.var(axis=0) + .1 * train_features.var(axis=0) + 1e-4)
    np.savez_compressed(OUT / "ood_stats.npz", means=means, precision=precision)
    cifar_rev = json.loads((ROOT / "artifacts/full/source_manifest.json").read_text())["cifar10"]["revision"]
    cifar_cal, cifar_test = base.cifar_sets(cifar_rev, False)
    known_cal = [*known_primary["validation"], *[s for s in field["validation"] if s.label in supported]]
    known_test = [*known_primary["test"], *[s for s in field["test"] if s.label in supported]]
    unsupported_cal = [s for s in field["validation"] if s.label not in supported]
    unsupported_test = [s for s in field["test"] if s.label not in supported]
    other_cal = [s for s in original["validation"] if s.label not in supported]
    other_test = [s for s in original["test"] if s.label not in supported]
    ood_cal = [*unsupported_cal, *other_cal, *cifar_cal]
    ood_test = [*unsupported_test, *unseen, *other_test, *cifar_test]
    def extract(group):
        return base.extract_features(model, group, to_index, device, batch)
    kf, kl, _ = extract(known_cal)
    of, ol, _ = extract(ood_cal)
    ke, kd = base.score_components(kf, kl[:, supported_indices], means, precision)
    oe, od = base.score_components(of, ol[:, supported_indices], means, precision)
    calibration = base.calibrate_scores(ke, kd, oe, od, False)
    calibration.update({"supported_labels": supported, "supported_indices": supported_indices,
        "explicit_unsupported_labels": sorted(UNSUPPORTED), "unseen_test_label": HOLDOUT})
    base.write_json(OUT / "ood_calibration.json", calibration)
    tf, tl, truth = extract(known_test)
    xf, xl, _ = extract(ood_test)
    predicted = tl.argmax(axis=1)
    k_risk = base.risk_scores(tf, tl[:, supported_indices], means, precision, calibration)
    o_risk = base.risk_scores(xf, xl[:, supported_indices], means, precision, calibration)
    o_pred = xl.argmax(axis=1)
    accepted_known = np.isin(predicted, supported_indices) & (k_risk <= calibration["threshold"])
    accepted_ood = np.isin(o_pred, supported_indices) & (o_risk <= calibration["threshold"])
    fpr, tpr, _ = roc_curve(np.r_[np.ones(len(k_risk)),np.zeros(len(o_risk))], np.r_[-k_risk,-o_risk])
    group_sizes = [len(unsupported_test), len(unseen), len(other_test), len(cifar_test)]
    offsets = np.cumsum([0,*group_sizes])
    result = {"known_test_count": len(known_test), "ood_test_count": len(ood_test),
        "experimental": True,
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=supported_indices, average="macro", zero_division=0)),
        "known_coverage": float(accepted_known.mean()),
        "ood_rejection": float((~accepted_ood).mean()),
        "auroc_energy_mahalanobis": float(roc_auc_score(np.r_[np.zeros(len(k_risk)),np.ones(len(o_risk))], np.r_[k_risk,o_risk])),
        "fpr95_energy_mahalanobis": float(fpr[np.flatnonzero(tpr>=.95)[0]]),
        "confusion_matrix": {"labels": supported,
            "values": confusion_matrix(truth, predicted, labels=supported_indices).tolist()},
        "groups": {}}
    for name, start, stop in zip(("explicit_unsupported", "unseen_rice_disease", "other_crops", "cifar10"), offsets[:-1], offsets[1:]):
        result["groups"][name] = {"count": int(stop-start), "rejection": float((~accepted_ood[start:stop]).mean())}
    boundary = len(known_primary["test"])
    for name,start,stop in (("primary_rice",0,boundary),("field_rice",boundary,len(known_test))):
        result["groups"][name] = {"count":stop-start,
            "accuracy":float(accuracy_score(truth[start:stop],predicted[start:stop])),
            "coverage":float(accepted_known[start:stop].mean())}
    base.write_json(OUT / "evaluation.json", result)
    torch.save(model.cpu().state_dict(), OUT / "model.pt")
    base.write_json(OUT / "class_map.json", [{"label": label, "supported": label in supported,
        "crop": "Rice" if label in supported else None,
        "condition": base.canonical_pair(label)[1].title() if label in supported else None} for label in labels])
    base.write_json(OUT / "preprocess.json", json.loads((ROOT / "artifacts/full/preprocess.json").read_text()))
    base.LOGGER.info("Rice specialist evaluation: %s", result)
    from PIL import Image
    from io import BytesIO
    challenge=[]
    model=model.eval()
    from torchvision import transforms
    pre=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize(base.MEAN,base.STD)])
    for path in field_adapt.CHALLENGE_FILES:
        if not path.is_file():
            continue
        with Image.open(BytesIO(path.read_bytes())) as im:
            tensor=pre(im.convert("RGB")).unsqueeze(0)
        with torch.inference_mode():
            hidden=model.avgpool(model.features(tensor)).flatten(1).numpy()
            logits=model.classifier(torch.from_numpy(hidden)).numpy()
        index=int(logits.argmax())
        risk=float(base.risk_scores(hidden,logits[:,supported_indices],means,precision,calibration)[0])
        challenge.append({"file":path.name,"predicted":labels[index],
            "accepted":bool(index in supported_indices and risk<=calibration["threshold"]),
            "risk":risk,"threshold":calibration["threshold"]})
    base.write_json(OUT / "challenge_results.json",challenge)


if __name__ == "__main__":
    main()
