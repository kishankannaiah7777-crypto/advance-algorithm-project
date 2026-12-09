"""Field-image adaptation of the completed EfficientNet-B3 export.

Keeps the original export intact. The three user-provided challenge photos are
excluded from training and used only for a final qualitative check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import train as base

ROOT = Path(__file__).resolve().parent
SOURCE_REVISION = "e7cd4e729b637a24d3b66fbf3cf2ead4761d5c33"
SOURCE_ID = "Project-AgML/paddy_disease_classification"
FIELD_LABELS = {
    "bacterial_leaf_blight": "Rice_Bacterialblight",
    "blast": "Rice_Blast",
    "brown_spot": "Rice_Brownspot",
    "normal": "Rice_Healthy",
    "tungro": "Rice_Tungro",
}
OOD_CAL_LABEL = "bacterial_leaf_streak"
OOD_TEST_LABEL = "downy_mildew"
CHALLENGE_FILES = (
    Path(r"C:\Users\LENOVO\Downloads\Rice-Blast-Disease-Symptoms-Signs-Disease-Cycle-and-Management.webp"),
    Path(r"C:\Users\LENOVO\Downloads\rice blast.jpg"),
    Path(r"C:\Users\LENOVO\Downloads\images (1).jpg"),
)
LOGGER = logging.getLogger("agricultural_vision")


def prepare_source() -> dict[str, list[base.Sample]]:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    source = base.DATA / "paddy_doctor"
    parquet_paths = sorted((source / "data").glob("*.parquet"))
    if len(parquet_paths) != 2:
        LOGGER.info("Downloading %s at pinned revision %s", SOURCE_ID, SOURCE_REVISION)
        snapshot_download(SOURCE_ID, repo_type="dataset", revision=SOURCE_REVISION,
                          local_dir=source, max_workers=2)
        parquet_paths = sorted((source / "data").glob("*.parquet"))
    if len(parquet_paths) != 2:
        raise RuntimeError("Paddy Doctor source is incomplete: expected two Parquet shards.")
    names = None
    expected = set(FIELD_LABELS) | {OOD_CAL_LABEL, OOD_TEST_LABEL}
    target = source / "images"
    result: dict[str, list[base.Sample]] = defaultdict(list)
    for parquet_path in parquet_paths:
        reader = pq.ParquetFile(parquet_path)
        metadata = json.loads(reader.schema_arrow.metadata[b"huggingface"])
        shard_names = metadata["info"]["features"]["label"]["names"]
        if names is not None and names != shard_names:
            raise RuntimeError("Paddy Doctor shard label mappings disagree.")
        names = shard_names
        for batch in reader.iter_batches(batch_size=64):
            for row in batch.to_pylist():
                raw_label = names[row["label"]]
                if raw_label not in expected:
                    continue
                image = row["image"]
                content = image.get("bytes")
                if not content:
                    continue
                digest = hashlib.sha256(content).hexdigest()
                suffix = Path(image.get("path") or "image.jpg").suffix.lower()
                if suffix not in base.IMAGE_SUFFIXES:
                    suffix = ".jpg"
                path = target / raw_label / (digest + suffix)
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(content)
                label = FIELD_LABELS.get(raw_label, raw_label)
                result[raw_label].append(base.Sample(path, label, "paddy_doctor"))
    if set(result) != expected:
        raise RuntimeError(f"Missing field labels: {sorted(expected - set(result))}")
    LOGGER.info("Paddy Doctor source counts: %s", {k: len(v) for k, v in result.items()})
    return result


def original_splits() -> tuple[dict[str, list[base.Sample]], list[str]]:
    manifest = json.loads((ROOT / "artifacts/full/split_manifest.json").read_text())
    labels = [row["label"] for row in json.loads((ROOT / "artifacts/full/class_map.json").read_text())]
    splits = {}
    for name, paths in manifest.items():
        splits[name] = []
        for relative in paths:
            path = ROOT / relative
            if not path.is_file():
                raise RuntimeError(f"Original split image is missing: {path}")
            splits[name].append(base.Sample(path, path.parent.name, "primary"))
    return splits, labels


def prepare_splits(field: dict[str, list[base.Sample]], original: dict[str, list[base.Sample]]):
    reference = [base.Sample(s.path, s.label, "reference") for group in original.values() for s in group]
    reference += [base.Sample(path, "Rice_Blast", "reference") for path in CHALLENGE_FILES if path.is_file()]
    # De-duplicate across the source and against every original split and challenge photo.
    ordered = [s for key in sorted(field) for s in field[key]]
    clean, report = base.deduplicate(ordered, reference)
    by_raw = defaultdict(list)
    for sample in clean:
        by_raw[sample.path.parent.name].append(sample)
    if any(len(by_raw[key]) < 30 for key in (*FIELD_LABELS, OOD_CAL_LABEL, OOD_TEST_LABEL)):
        raise RuntimeError("Too few independent field images after duplicate filtering.")
    rng = random.Random(base.SEED)
    known = {part: [] for part in ("train", "validation", "test")}
    for raw, mapped in FIELD_LABELS.items():
        group = sorted(by_raw[raw], key=lambda s: str(s.path))
        rng.shuffle(group)
        n = len(group)
        test_n = max(1, round(.15 * n))
        val_n = max(1, round(.15 * n))
        known["test"] += group[:test_n]
        known["validation"] += group[test_n:test_n + val_n]
        known["train"] += group[test_n + val_n:]
    cal_ood = by_raw[OOD_CAL_LABEL]
    test_ood = by_raw[OOD_TEST_LABEL]
    LOGGER.info("Field split sizes: %s; OOD calibration %d; OOD test %d; removed %d including %d conflicting labels",
                {k: len(v) for k, v in known.items()}, len(cal_ood), len(test_ood),
                report["duplicate_or_unreadable"], len(report["conflicts"]))
    return known, cal_ood, test_ood, report


def balanced_train(original, field):
    rng = random.Random(base.SEED)
    by_label = defaultdict(list)
    for sample in original:
        by_label[sample.label].append(sample)
    selected = []
    for label, group in sorted(by_label.items()):
        selected += rng.sample(group, min(120, len(group)))
    by_label.clear()
    for sample in field:
        by_label[sample.label].append(sample)
    for label, group in sorted(by_label.items()):
        cap = 650 if label in {"Rice_Blast", "Rice_Healthy"} else 300
        selected += rng.sample(group, min(cap, len(group)))
    rng.shuffle(selected)
    LOGGER.info("Adaptation train subset %d: %s", len(selected), dict(Counter(s.label for s in selected)))
    return selected


def candidate_model(labels):
    import torch
    old_labels = [row["label"] for row in json.loads((ROOT / "artifacts/full/class_map.json").read_text())]
    model = base.build_model(len(labels), pretrained=False)
    previous = torch.load(ROOT / "artifacts/full/model.pt", map_location="cpu", weights_only=True)
    new_state = model.state_dict()
    for key, value in previous.items():
        if key.startswith("classifier.1."):
            continue
        new_state[key] = value
    old_index = {name: i for i, name in enumerate(old_labels)}
    for new_i, label in enumerate(labels):
        if label in old_index:
            new_state["classifier.1.weight"][new_i] = previous["classifier.1.weight"][old_index[label]]
            new_state["classifier.1.bias"][new_i] = previous["classifier.1.bias"][old_index[label]]
    model.load_state_dict(new_state)
    return model


def train_candidate(model, labels, train_samples, primary_val, field_val, run_dir, epochs):
    import copy
    import torch
    from torch.amp import GradScaler, autocast
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info("Adaptation device: %s", device)
    model = model.to(device)
    label_to_index = {label: i for i, label in enumerate(labels)}
    checkpoint_path = run_dir / "latest_checkpoint.pt"
    signature = hashlib.sha256(json.dumps({"labels": labels, "train": sorted(str(s.path) for s in train_samples),
        "field_validation": sorted(str(s.path) for s in field_val), "source": SOURCE_REVISION}, sort_keys=True).encode()).hexdigest()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False) if checkpoint_path.exists() else None
    if checkpoint and checkpoint["signature"] != signature:
        raise RuntimeError("Candidate checkpoint does not match field split and class mapping.")
    start = checkpoint["epoch"] + 1 if checkpoint else 0
    best = checkpoint["best"] if checkpoint else -1.0
    micro = checkpoint["micro"] if checkpoint else 8
    scaler = GradScaler("cuda", enabled=device.type == "cuda")
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        scaler.load_state_dict(checkpoint["scaler"])
    for epoch in range(start, epochs):
        for parameter in model.features.parameters():
            parameter.requires_grad = epoch > 0
        optimizer = torch.optim.AdamW([
            {"params": model.features.parameters(), "lr": 1e-5 if epoch > 0 else 0.0},
            {"params": model.classifier.parameters(), "lr": 2e-4 if epoch == 0 else 5e-5},
        ], weight_decay=1e-4)
        if checkpoint and epoch == start and checkpoint["epoch"] == epoch - 1 and checkpoint.get("next_optimizer"):
            # Optimizer is intentionally reset at every epoch as learning rates change.
            pass
        while True:
            epoch_state = copy.deepcopy(model.state_dict())
            try:
                model.train()
                loader = base.make_loader(train_samples, label_to_index, micro, train=True)
                accumulation = max(1, (8 + micro - 1) // micro)
                optimizer.zero_grad(set_to_none=True)
                started = time.perf_counter()
                for step, (images, targets) in enumerate(loader):
                    with autocast("cuda", enabled=device.type == "cuda"):
                        logits = model(images.to(device))
                        loss = torch.nn.functional.cross_entropy(logits, targets.to(device)) / accumulation
                    scaler.scale(loss).backward()
                    if (step + 1) % accumulation == 0 or step + 1 == len(loader):
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                    if (step + 1) % 100 == 0:
                        LOGGER.info("Epoch %d: %d/%d batches", epoch + 1, step + 1, len(loader))
                break
            except torch.cuda.OutOfMemoryError:
                if micro <= 1:
                    raise
                model.load_state_dict(epoch_state)
                torch.cuda.empty_cache()
                micro //= 2
                LOGGER.warning("CUDA OOM; restarting epoch at micro-batch %d", micro)
                optimizer = torch.optim.AdamW([
                    {"params": model.features.parameters(), "lr": 1e-5 if epoch > 0 else 0.0},
                    {"params": model.classifier.parameters(), "lr": 2e-4 if epoch == 0 else 5e-5},
                ], weight_decay=1e-4)
        field_accuracy, field_f1, _, _ = base.evaluate_classifier(model, field_val, label_to_index, device, micro)
        primary_accuracy, primary_f1, _, _ = base.evaluate_classifier(model, primary_val, label_to_index, device, micro)
        elapsed = time.perf_counter() - started
        score = (field_f1 + primary_f1) / 2
        LOGGER.info("Epoch %d/%d: %.1f min; field val accuracy %.4f macro F1 %.4f; primary val accuracy %.4f macro F1 %.4f",
                    epoch + 1, epochs, elapsed / 60, field_accuracy, field_f1, primary_accuracy, primary_f1)
        if epoch == 0:
            LOGGER.info("First epoch %.1f min; estimated remaining %.1f min", elapsed / 60, elapsed * (epochs - 1) / 60)
        if score > best:
            best = score
            base.save_checkpoint(run_dir / "best_model.pt", model.cpu().state_dict())
            model.to(device)
        base.save_checkpoint(checkpoint_path, {"epoch": epoch, "model": model.cpu().state_dict(),
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "best": best,
            "micro": micro, "signature": signature})
        model.to(device)
    model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True))
    return model.eval(), device, micro, label_to_index


def main():
    parser = argparse.ArgumentParser(description="Adapt the exported model to field rice photos")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    run_dir = ROOT / "artifacts/field_candidate"
    base.setup_logging(run_dir)
    try:
        import numpy as np
        import torch
        random.seed(base.SEED)
        np.random.seed(base.SEED)
        torch.manual_seed(base.SEED)
        field = prepare_source()
        original, old_labels = original_splits()
        field_split, field_ood_cal, field_ood_test, filter_report = prepare_splits(field, original)
        labels = sorted([*old_labels, "Rice_Healthy"])
        train_samples = balanced_train(original["train"], field_split["train"])
        report = {"source": {"repo": SOURCE_ID, "revision": SOURCE_REVISION},
            "raw": {k: len(v) for k, v in field.items()},
            "field_splits": {k: len(v) for k, v in field_split.items()},
            "field_ood_calibration_class": OOD_CAL_LABEL, "field_ood_test_class": OOD_TEST_LABEL,
            "field_ood_calibration_count": len(field_ood_cal), "field_ood_test_count": len(field_ood_test),
            "deduplication": filter_report, "challenge_excluded": [str(p) for p in CHALLENGE_FILES if p.is_file()],
            "adaptation_train_count": len(train_samples)}
        base.write_json(run_dir / "field_preflight.json", report)
        base.write_json(run_dir / "field_split_manifest.json", {
            k: [str(s.path.relative_to(ROOT)) for s in group] for k, group in field_split.items()})
        if args.prepare_only:
            return
        model = candidate_model(labels)
        model, device, batch, label_to_index = train_candidate(model, labels, train_samples,
            original["validation"], field_split["validation"], run_dir, args.epochs)
        # Preserve the original known splits and add the new field splits only after deduplication.
        combined = {name: [*original[name], *field_split[name]] for name in original}
        plant_val, plant_test, external_plant, _ = base.plantdoc_sets(labels,
            [s for group in original.values() for s in group], False)
        reference = [base.Sample(s.path, s.label, "reference") for group in combined.values() for s in group]
        plant_val, _ = base.deduplicate(plant_val, reference)
        plant_test, _ = base.deduplicate(plant_test, [*reference, *[base.Sample(s.path, s.label, "reference") for s in plant_val]])
        external_plant, _ = base.deduplicate(external_plant, reference)
        revisions = json.loads((ROOT / "artifacts/full/source_manifest.json").read_text())
        cifar_val, cifar_test = base.cifar_sets(revisions["cifar10"]["revision"], False)
        means, precision, calibration = base.fit_ood(model, combined, labels,
            [*plant_val, *field_ood_cal], cifar_val, device, batch, run_dir, False)
        evaluation = base.evaluate_export(model, combined, labels,
            [*plant_test, *field_ood_test], cifar_test, external_plant, [],
            means, precision, calibration, device, batch, run_dir, False)
        field_acc, field_f1, _, _ = base.evaluate_classifier(model, field_split["test"], label_to_index, device, batch)
        original_acc, original_f1, _, _ = base.evaluate_classifier(model, original["test"], label_to_index, device, batch)
        evaluation["field_rice_test"] = {"count": len(field_split["test"]), "accuracy": field_acc, "macro_f1": field_f1}
        evaluation["original_primary_test"] = {"count": len(original["test"]), "accuracy": original_acc, "macro_f1": original_f1}
        evaluation["adaptation_source"] = report["source"]
        evaluation["experimental"] = True
        base.write_json(run_dir / "evaluation.json", evaluation)
        torch.save(model.cpu().state_dict(), run_dir / "model.pt")
        class_map = []
        for label in labels:
            crop, condition = base.canonical_pair(label)
            class_map.append({"label": label, "crop": crop.replace("_", " ").title(), "condition": condition.title()})
        base.write_json(run_dir / "class_map.json", class_map)
        base.write_json(run_dir / "preprocess.json", json.loads((ROOT / "artifacts/full/preprocess.json").read_text()))
        revisions["paddy_doctor"] = report["source"]
        base.write_json(run_dir / "source_manifest.json", revisions)
        from backend.app.inference import ModelInferenceService
        service = ModelInferenceService(run_dir)
        challenge = []
        for path in CHALLENGE_FILES:
            if path.is_file():
                prediction = service.predict(path.read_bytes())
                challenge.append({"file": path.name, **prediction.model_dump()})
        base.write_json(run_dir / "challenge_results.json", challenge)
        LOGGER.info("Field candidate export complete: %s", run_dir)
    except Exception:
        LOGGER.exception("Field adaptation failed")
        raise


if __name__ == "__main__":
    main()
