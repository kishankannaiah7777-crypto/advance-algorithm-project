"""One-command local training and export. Downloads happen only when this file is run."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
LOGGER = logging.getLogger("agricultural_vision")
SEED = 42
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


@dataclass(frozen=True)
class Sample:
    path: Path
    label: str
    source: str


def setup_logging(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "training.log", encoding="utf-8")):
        handler.setFormatter(fmt)
        LOGGER.addHandler(handler)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    temp.replace(path)


def fetch_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "AgriculturalVision/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def unzip_safe(archive: Path, target: Path) -> None:
    marker = target / ".complete"
    if marker.is_file():
        return
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            if "__MACOSX" in Path(member.filename).parts or Path(member.filename).name.startswith("._"):
                continue
            destination = (target / member.filename).resolve()
            if not destination.is_relative_to(target.resolve()):
                raise RuntimeError(f"Unsafe archive entry: {member.filename}")
            zf.extract(member, target)
    marker.write_text(archive.name, encoding="utf-8")


def materialize_plantdoc_git() -> None:
    """GitHub has a filename with '?' that Windows cannot check out normally."""
    repository = DATA / "plantdoc_repo"
    target = DATA / "plantdoc_safe"
    if (target / ".complete").is_file():
        return
    listing = subprocess.check_output(["git", "-C", str(repository), "ls-tree", "-r", "-z", "HEAD"])
    entries = []
    for entry in listing.split(b"\0"):
        if not entry:
            continue
        metadata, path = entry.split(b"\t", 1)
        sha = metadata.split()[2].decode("ascii")
        name = path.decode("utf-8", errors="replace")
        if name.startswith(("train/", "test/")) and Path(name).suffix.lower() in IMAGE_SUFFIXES:
            entries.append((sha, name))
    if not entries:
        raise RuntimeError("PlantDoc Git object tree has no images.")
    target.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(["git", "-C", str(repository), "cat-file", "--batch"],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin and process.stdout
    for sha, name in entries:
        process.stdin.write((sha + "\n").encode())
        process.stdin.flush()
        header = process.stdout.readline().decode("ascii").strip().split()
        if len(header) != 3 or header[0] != sha or header[1] != "blob":
            raise RuntimeError("Could not read PlantDoc Git blob " + sha)
        content = process.stdout.read(int(header[2]))
        process.stdout.read(1)
        safe_name = name.replace("?", "_").replace(":", "_")
        destination = target / safe_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    process.stdin.close()
    process.wait(timeout=60)
    if process.returncode:
        raise RuntimeError("PlantDoc Git extraction failed.")
    (target / ".complete").write_text(str(len(entries)), encoding="utf-8")
    LOGGER.info("Materialized %d PlantDoc images with Windows-safe filenames", len(entries))


def download_sources(run_dir: Path) -> dict:
    from huggingface_hub import HfApi, snapshot_download
    from datasets import load_dataset
    DATA.mkdir(exist_ok=True)
    previous = run_dir / "source_manifest.json"
    pinned = json.loads(previous.read_text(encoding="utf-8")) if previous.exists() else {}
    api = HfApi()
    primary_id = "rohitashva/indian_crop_diseases"
    digital_id = "DigiGreen/Crop_Disease_Images"
    revisions = {}
    for name, repo_id in (("primary", primary_id), ("digital_green", digital_id)):
        sha = pinned.get(name, {}).get("revision") or api.dataset_info(repo_id).sha
        revisions[name] = {"repo": repo_id, "revision": sha}
        destination = DATA / name
        LOGGER.info("Downloading %s at %s", repo_id, sha[:12])
        snapshot_download(repo_id, repo_type="dataset", revision=sha, local_dir=destination)
    plant_zip = DATA / "plantdoc.zip"
    plant_dir = DATA / "plantdoc"
    plant_clone = DATA / "plantdoc_repo"
    if not (plant_clone / ".git").is_dir() and not (DATA / "plantdoc_safe" / "train").is_dir():
        LOGGER.info("Cloning PlantDoc source (Windows may reject one source filename; raw Git objects will still be used)")
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/pratikkayal/PlantDoc-Dataset.git", str(plant_clone)], check=False)
    if (plant_clone / ".git").is_dir():
        local_sha = subprocess.check_output(["git", "-C", str(plant_clone), "rev-parse", "HEAD"], text=True).strip()
    else:
        local_sha = None
    plant_sha = pinned.get("plantdoc", {}).get("revision") or local_sha or fetch_json(
        "https://api.github.com/repos/pratikkayal/PlantDoc-Dataset/commits/master")["sha"]
    if (plant_clone / ".git").is_dir():
        materialize_plantdoc_git()
    elif not (plant_clone / "train").is_dir():
        if not plant_zip.exists() or not zipfile.is_zipfile(plant_zip):
            LOGGER.info("Downloading PlantDoc at %s", plant_sha[:12])
            urllib.request.urlretrieve(
                f"https://codeload.github.com/pratikkayal/PlantDoc-Dataset/zip/{plant_sha}", plant_zip)
        unzip_safe(plant_zip, plant_dir)
    revisions["plantdoc"] = {"repo": "pratikkayal/PlantDoc-Dataset", "revision": plant_sha}
    LOGGER.info("Loading CIFAR-10 source")
    cifar_revision = pinned.get("cifar10", {}).get("revision") or api.dataset_info("uoft-cs/cifar10").sha
    revisions["cifar10"] = {"repo": "uoft-cs/cifar10", "revision": cifar_revision}
    write_json(run_dir / "source_manifest.json", revisions)
    return revisions


def primary_samples() -> list[Sample]:
    source = DATA / "primary"
    for archive in source.glob("*.zip"):
        unzip_safe(archive, source / "unpacked")
    image_files = [p for p in (source / "unpacked").rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES
                   and "__MACOSX" not in p.parts and not p.name.startswith("._")]
    if not image_files:
        image_files = [p for p in source.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES
                       and "__MACOSX" not in p.parts and not p.name.startswith("._")]
    metadata = {}
    for csv_path in source.rglob("*.csv"):
        with csv_path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                continue
            file_key = next((k for k in reader.fieldnames if k.lower() in {"file_name", "filename", "image", "image_file", "path"}), None)
            label_key = next((k for k in reader.fieldnames if k.lower() in {"label", "class", "class_name", "label_name"}), None)
            if file_key and label_key:
                for row in reader:
                    metadata[Path(row[file_key]).name] = row[label_key].strip()
    samples = []
    for path in image_files:
        label = metadata.get(path.name) or path.parent.name
        if label.lower() in {"images", "image", "train", "test", "valid", "validation", "unpacked"}:
            raise RuntimeError(f"Cannot recover class label for {path}; inspect primary archive metadata.")
        samples.append(Sample(path, label, "primary"))
    if not samples:
        raise RuntimeError("Primary archive has no supported images.")
    labels = Counter(s.label for s in samples)
    LOGGER.info("Primary raw inventory: %s images, %s labels", len(samples), len(labels))
    for label, count in sorted(labels.items()):
        LOGGER.info("  %-38s %d", label, count)
    LOGGER.info("Wheat_Healthy raw label: %s", "present" if labels["Wheat_Healthy"] else "absent")
    return samples


def hash_image(path: Path) -> tuple[str, int]:
    import imagehash
    from PIL import Image, ImageOps
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.load()
        perceptual = int(str(imagehash.phash(image)), 16)
    return digest, perceptual


class BKTree:
    def __init__(self):
        self.root = None

    def find(self, value: int, radius: int = 4):
        if self.root is None:
            return None
        stack = [self.root]
        while stack:
            node = stack.pop()
            distance = (value ^ node[0]).bit_count()
            if distance <= radius:
                return node[1]
            stack.extend(child for edge, child in node[2].items() if distance - radius <= edge <= distance + radius)
        return None

    def add(self, value: int, item: int):
        if self.root is None:
            self.root = [value, item, {}]
            return
        node = self.root
        while True:
            distance = (value ^ node[0]).bit_count()
            if distance in node[2]:
                node = node[2][distance]
            else:
                node[2][distance] = [value, item, {}]
                return


def deduplicate(samples: list[Sample], reference: list[Sample] = ()) -> tuple[list[Sample], dict]:
    tree, exact = BKTree(), {}
    clean, conflicts, quarantine = [], [], set()
    for sample in [*reference, *samples]:
        try:
            digest, perceptual = hash_image(sample.path)
        except Exception as exc:
            conflicts.append({"path": str(sample.path), "reason": f"unreadable: {exc}"})
            continue
        prior = exact.get(digest) or tree.find(perceptual)
        if prior:
            if prior.label != sample.label and prior.source == sample.source:
                conflicts.append({"path": str(sample.path), "reason": f"conflicts with {prior.path}"})
                quarantine.add(prior.path)
                quarantine.add(sample.path)
            continue
        exact[digest] = sample
        tree.add(perceptual, sample)
        if sample.source != "reference":
            clean.append(sample)
    clean = [sample for sample in clean if sample.path not in quarantine]
    report = {"input": len(samples), "retained": len(clean), "duplicate_or_unreadable": len(samples)-len(clean), "conflicts": conflicts}
    return clean, report


def split_known(samples: list[Sample], smoke: bool) -> tuple[dict[str, list[Sample]], list[str], dict]:
    by_label = defaultdict(list)
    for sample in samples:
        by_label[sample.label].append(sample)
    rng = random.Random(SEED)
    result = {"train": [], "validation": [], "test": []}
    excluded = {}
    for label, group in sorted(by_label.items()):
        rng.shuffle(group)
        if len(group) < 3:
            excluded[label] = len(group)
            continue
        test_count = max(1, round(len(group) * .15))
        val_count = max(1, round(len(group) * .15))
        test, val, train = group[:test_count], group[test_count:test_count+val_count], group[test_count+val_count:]
        if not train:
            excluded[label] = len(group)
            continue
        if smoke:
            train, val, test = train[:8], val[:2], test[:2]
        result["train"].extend(train)
        result["validation"].extend(val)
        result["test"].extend(test)
    labels = sorted({s.label for s in result["train"]})
    if len(labels) < 2:
        raise RuntimeError("At least two known classes with train/validation/test images are required.")
    report = {"known_classes": labels, "split_counts": {k: len(v) for k,v in result.items()}, "excluded_small_classes": excluded}
    LOGGER.info("Split report: %s", report)
    return result, labels, report


CROP_ALIASES = {"maize": "corn", "paddy": "rice", "soybean": "soyabean", "bell pepper": "bell_pepper"}
CONDITION_ALIASES = {
    "healthy leaf": "healthy", "healthy leaves": "healthy", "normal": "healthy",
    "corn rust": "common rust", "rust leaf": "common rust",
    "bacterialblight": "bacterial blight", "brownspot": "brown spot",
    "gray leaf spot": "gray leaf spot", "leaf blight": "blight",
    "redrot": "red rot", "stripe rust": "stripe rust",
}


def canonical_pair(raw: str) -> tuple[str, str] | None:
    import re
    text = re.sub(r"[_-]+", " ", raw.lower()).strip()
    text = re.sub(r"\s+", " ", text)
    crops = ["bell pepper", "sugarcane", "soyabean", "strawberry", "blueberry", "raspberry",
             "cotton", "cherry", "potato", "tomato", "pepper", "squash", "grape", "apple",
             "peach", "wheat", "jute", "corn", "maize", "rice", "paddy"]
    crop = next((name for name in crops if text == name or text.startswith(name + " ")), None)
    if crop is None:
        return None
    condition = text[len(crop):].strip()
    if condition.startswith("leaf ") and condition not in {"leaf mold", "leaf spot"}:
        condition = condition[5:]
    if condition.endswith(" leaf"):
        condition = condition[:-5]
    condition = condition or "healthy"
    condition = CONDITION_ALIASES.get(condition, condition)
    crop = CROP_ALIASES.get(crop, crop)
    if crop == "corn" and condition == "rust":
        condition = "common rust"
    return crop, condition


def plantdoc_sets(known_labels: list[str], primary: list[Sample], smoke: bool) -> tuple[list[Sample], list[Sample], list[Sample], dict]:
    from difflib import SequenceMatcher
    roots = list((DATA / "plantdoc").glob("PlantDoc-Dataset-*/train"))
    if (DATA / "plantdoc_safe" / "train").is_dir():
        roots.insert(0, DATA / "plantdoc_safe" / "train")
    if not roots:
        raise RuntimeError("PlantDoc train folder not found after download.")
    root = roots[0].parent
    known_pairs = {canonical_pair(label): label for label in known_labels}
    known_pairs.pop(None, None)
    labels: dict[str, list[Sample]] = defaultdict(list)
    for split in ("train", "test"):
        for folder in (root / split).iterdir():
            if folder.is_dir():
                for path in folder.rglob("*"):
                    if path.suffix.lower() in IMAGE_SUFFIXES:
                        labels[folder.name].append(Sample(path, folder.name, "plantdoc"))
    unseen, external_known, ambiguous = {}, [], []
    for label, group in sorted(labels.items()):
        pair = canonical_pair(label)
        if pair is None:
            ambiguous.append(label)
        elif pair in known_pairs:
            external_known.extend(Sample(sample.path, known_pairs[pair], sample.source) for sample in group)
        elif any(pair[0] == k[0] and SequenceMatcher(None, pair[1], k[1]).ratio() >= .72 for k in known_pairs):
            ambiguous.append(label)
        else:
            unseen[label] = group
    if len(unseen) < 2:
        raise RuntimeError("PlantDoc needs at least two distinct verified unseen crop-condition classes.")
    rng = random.Random(SEED)
    class_names = sorted(unseen)
    rng.shuffle(class_names)
    cut = max(1, len(class_names)//2)
    val_classes, test_classes = class_names[:cut], class_names[cut:]
    ood_val = [s for name in val_classes for s in unseen[name]]
    ood_test = [s for name in test_classes for s in unseen[name]]
    if smoke:
        ood_val = ood_val[:24]
        ood_test = ood_test[:24]
        external_known = external_known[:24]
    report = {"calibration_classes": val_classes, "test_classes": test_classes,
              "external_known": len(external_known), "ambiguous_classes": ambiguous}
    LOGGER.info("PlantDoc split report: %s", report)
    return ood_val, ood_test, external_known, report


def cifar_sets(revision: str, smoke: bool) -> tuple[list[Sample], list[Sample]]:
    from datasets import load_dataset
    from PIL import Image
    target = DATA / "cifar10"
    counts = (64, 32) if smoke else (2000, 1000)
    result = []
    for split, count, folder in (("train", counts[0], "calibration"), ("test", counts[1], "test")):
        destination = target / folder
        destination.mkdir(parents=True, exist_ok=True)
        paths = sorted(destination.glob("*.png"))
        if len(paths) < count:
            LOGGER.info("Preparing %d CIFAR-10 %s images", count, folder)
            dataset = load_dataset("uoft-cs/cifar10", split=split, revision=revision, streaming=True)
            dataset = dataset.shuffle(seed=SEED, buffer_size=10000)
            for index, row in enumerate(dataset.take(count)):
                image = row.get("img") or row.get("image")
                image.convert("RGB").save(destination / f"{index:05d}.png")
            paths = sorted(destination.glob("*.png"))
        if len(paths) < count:
            raise RuntimeError(f"CIFAR-10 {folder} yielded only {len(paths)} images.")
        result.append([Sample(path, "non_agricultural", "cifar10") for path in paths[:count]])
    return result[0], result[1]


def digital_green_known(known_labels: list[str], smoke: bool) -> tuple[list[Sample], dict]:
    from datasets import load_dataset
    source = DATA / "digital_green"
    parquet = source / "annotations.parquet"
    if not parquet.exists():
        raise RuntimeError("Digital Green annotations.parquet not found.")
    known_pairs = {canonical_pair(label): label for label in known_labels}
    rows = load_dataset("parquet", data_files=str(parquet), split="train")
    grouped = defaultdict(set)
    for row in rows:
        if row.get("country", "India") != "India" or not row.get("image_file"):
            continue
        diagnosis = row.get("diagnosis") or ""
        if ";" in diagnosis:
            continue
        pair = canonical_pair(f"{row.get('crop', '')} {diagnosis}")
        grouped[row["image_file"]].add(known_pairs.get(pair))
    samples, excluded = [], 0
    for file_name, possible in grouped.items():
        if len(possible) != 1 or None in possible:
            excluded += 1
            continue
        path = source / file_name
        if path.is_file():
            samples.append(Sample(path, next(iter(possible)), "digital_green"))
        else:
            excluded += 1
    if smoke:
        samples = samples[:24]
    report = {"mapped_known": len(samples), "unmapped_or_conflicting": excluded}
    LOGGER.info("Digital Green mapping: %s", report)
    return samples, report


def make_preflight(smoke: bool, revisions: dict, run_dir: Path):
    raw = primary_samples()
    primary, dedup_report = deduplicate(raw)
    splits, labels, split_report = split_known(primary, smoke)
    plant_val, plant_test, external_plant, plant_report = plantdoc_sets(labels, primary, smoke)
    cifar_val, cifar_test = cifar_sets(revisions["cifar10"]["revision"], smoke)
    digital_known, digital_report = digital_green_known(labels, smoke)
    # Cross-source duplicates are excluded from all external evaluations.
    reference = [Sample(s.path, s.label, "reference") for s in primary]
    plant_val, plant_val_dedup = deduplicate(plant_val, reference)
    plant_test, plant_test_dedup = deduplicate(plant_test, [*reference, *[Sample(s.path,s.label,"reference") for s in plant_val]])
    external_plant, _ = deduplicate(external_plant, reference)
    digital_known, _ = deduplicate(digital_known, reference)
    if not plant_val or not plant_test or not cifar_val or not cifar_test:
        raise RuntimeError("OOD validation/test data empty after duplicate filtering.")
    report = {"primary": dedup_report, "split": split_report, "plantdoc": plant_report,
              "plantdoc_calibration_filter": plant_val_dedup, "plantdoc_test_filter": plant_test_dedup,
              "digital_green": digital_report,
              "counts": {"agricultural_ood_calibration": len(plant_val), "agricultural_ood_test": len(plant_test),
                         "cifar_calibration": len(cifar_val), "cifar_test": len(cifar_test)}}
    write_json(run_dir / "preflight.json", report)
    LOGGER.info("Preflight complete: %s", report["counts"])
    return splits, labels, plant_val, plant_test, cifar_val, cifar_test, external_plant, digital_known


def make_loader(samples, label_to_index, batch_size, train=False):
    import torch
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    from PIL import Image, ImageOps
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip() if train else transforms.Lambda(lambda image: image),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])

    class Images(Dataset):
        def __len__(self):
            return len(samples)

        def __getitem__(self, index):
            sample = samples[index]
            with Image.open(sample.path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                tensor = transform(image)
            return tensor, label_to_index.get(sample.label, -1)

    return DataLoader(Images(), batch_size=batch_size, shuffle=train, num_workers=0, pin_memory=torch.cuda.is_available())


def build_model(class_count: int, pretrained: bool):
    import torch
    from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights
    model = efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None)
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, class_count)
    return model


def set_training_phase(model, epoch: int):
    frozen = epoch < 2
    for parameter in model.features.parameters():
        parameter.requires_grad = not frozen
    return "head" if frozen else "fine_tune"


def optimizer_for(model, phase: str):
    import torch
    if phase == "head":
        return torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
    return torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": 2e-5},
        {"params": model.classifier.parameters(), "lr": 1e-4},
    ], weight_decay=1e-4)


def evaluate_classifier(model, samples, label_to_index, device, batch_size):
    import numpy as np
    import torch
    from sklearn.metrics import accuracy_score, f1_score
    model.eval()
    truths, predictions = [], []
    with torch.inference_mode():
        for images, targets in make_loader(samples, label_to_index, batch_size):
            logits = model(images.to(device))
            truths.extend(targets.tolist())
            predictions.extend(logits.argmax(1).cpu().tolist())
    return (accuracy_score(truths, predictions), f1_score(truths, predictions, average="macro", zero_division=0), truths, predictions)


def save_checkpoint(path, payload):
    import torch
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def train_model(splits, labels, revisions, run_dir, args):
    import copy
    import torch
    from torch.amp import GradScaler, autocast
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info("Training device: %s; CUDA GPU: %s", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "none")
    label_to_index = {name: index for index, name in enumerate(labels)}
    run_config = {"epochs": args.epochs, "batch_size": args.batch_size, "image_size": 224,
                  "seed": SEED, "architecture": "efficientnet_b3", "pretrained": "imagenet1k_v1"}
    write_json(run_dir / "training_config.json", run_config)
    split_manifest = {name: [str(sample.path.relative_to(ROOT)) for sample in group] for name, group in splits.items()}
    write_json(run_dir / "split_manifest.json", split_manifest)
    signature = hashlib.sha256(json.dumps({"labels": labels, "revisions": revisions,
                                            "splits": split_manifest, "smoke": args.smoke_test}, sort_keys=True).encode()).hexdigest()
    checkpoint_path = run_dir / "latest_checkpoint.pt"
    checkpoint = None
    if args.resume:
        if not checkpoint_path.exists():
            raise RuntimeError("No matching checkpoint exists; run without --resume first.")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint["signature"] != signature or checkpoint["smoke_test"] != args.smoke_test:
            raise RuntimeError("Checkpoint dataset/class configuration differs; refusing unsafe resume.")
        if checkpoint.get("config") and checkpoint["config"] != run_config:
            raise RuntimeError("Checkpoint training configuration differs; refusing unsafe resume.")
    model = build_model(len(labels), pretrained=checkpoint is None).to(device)
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
    epochs = 1 if args.smoke_test else args.epochs
    start_epoch = checkpoint["epoch"] + 1 if checkpoint else 0
    best_f1 = checkpoint["best_f1"] if checkpoint else -1.0
    stale = checkpoint["stale"] if checkpoint else 0
    micro_batch = checkpoint.get("micro_batch", args.batch_size) if checkpoint else args.batch_size
    optimizer = None
    scheduler = None
    current_phase = None
    scaler = GradScaler("cuda", enabled=device.type == "cuda")
    if checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])
    for epoch in range(start_epoch, epochs):
        phase = set_training_phase(model, epoch)
        if optimizer is None or phase != current_phase:
            optimizer = optimizer_for(model, phase)
            phase_end = 2 if phase == "head" else epochs
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, phase_end-epoch))
            current_phase = phase
            if checkpoint and epoch == start_epoch and checkpoint["phase"] == phase:
                optimizer.load_state_dict(checkpoint["optimizer"])
                if "scheduler" in checkpoint:
                    scheduler.load_state_dict(checkpoint["scheduler"])
        LOGGER.info("Epoch %d/%d (%s), micro-batch %d", epoch+1, epochs, phase, micro_batch)
        while True:
            original_model, original_optimizer, original_scaler = (copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict()), copy.deepcopy(scaler.state_dict()))
            try:
                model.train()
                loader = make_loader(splits["train"], label_to_index, micro_batch, train=True)
                accumulation = max(1, math.ceil(args.batch_size / micro_batch))
                optimizer.zero_grad(set_to_none=True)
                started = time.perf_counter()
                for step, (images, targets) in enumerate(loader):
                    images, targets = images.to(device), targets.to(device)
                    with autocast("cuda", enabled=device.type == "cuda"):
                        logits = model(images)
                        loss = torch.nn.functional.cross_entropy(logits, targets) / accumulation
                    scaler.scale(loss).backward()
                    if (step+1) % accumulation == 0 or step+1 == len(loader):
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                    if (step+1) % 100 == 0:
                        LOGGER.info("Epoch %d: %d/%d batches", epoch+1, step+1, len(loader))
                elapsed = time.perf_counter()-started
                break
            except torch.cuda.OutOfMemoryError:
                if micro_batch <= 1:
                    raise
                model.load_state_dict(original_model)
                optimizer.load_state_dict(original_optimizer)
                scaler.load_state_dict(original_scaler)
                torch.cuda.empty_cache()
                micro_batch = max(1, micro_batch//2)
                LOGGER.warning("CUDA OOM; retrying epoch with micro-batch %d and gradient accumulation", micro_batch)
        val_accuracy, val_f1, _, _ = evaluate_classifier(model, splits["validation"], label_to_index, device, micro_batch)
        LOGGER.info("Epoch %d: %.1f s, validation accuracy %.4f, macro F1 %.4f", epoch+1, elapsed, val_accuracy, val_f1)
        if epoch == 0:
            LOGGER.info("First epoch took %.1f minutes; estimated remaining training %.1f minutes (before early stopping)", elapsed/60, elapsed*(epochs-1)/60)
        if val_f1 > best_f1:
            best_f1, stale = val_f1, 0
            save_checkpoint(run_dir / "best_model.pt", model.state_dict())
        else:
            stale += 1
        scheduler.step()
        save_checkpoint(checkpoint_path, {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                         "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "phase": phase, "best_f1": best_f1,
                                         "stale": stale, "micro_batch": micro_batch, "signature": signature,
                                         "smoke_test": args.smoke_test, "split_manifest_hash": signature,
                                         "config": run_config})
        if stale >= 3 and not args.smoke_test:
            LOGGER.info("Early stopping after %d epochs without macro F1 improvement", stale)
            break
    if not (run_dir / "best_model.pt").exists():
        raise RuntimeError("No best model checkpoint was saved.")
    model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True))
    return model.eval(), device, micro_batch, label_to_index


def extract_features(model, samples, label_to_index, device, batch_size):
    import numpy as np
    import torch
    if not samples:
        return np.empty((0, 0)), np.empty((0, 0)), np.empty(0, dtype=int)
    features, logits, labels = [], [], []
    model.eval()
    with torch.inference_mode():
        for images, targets in make_loader(samples, label_to_index, batch_size):
            hidden = model.avgpool(model.features(images.to(device))).flatten(1)
            output = model.classifier(hidden)
            features.append(hidden.cpu().numpy())
            logits.append(output.cpu().numpy())
            labels.append(targets.numpy())
    return np.concatenate(features), np.concatenate(logits), np.concatenate(labels)


def score_components(features, logits, means, precision):
    import numpy as np
    energy = -np.logaddexp.reduce(logits, axis=1)
    difference = features[:, None, :] - means[None, :, :]
    distance = np.min(np.einsum("nkd,d,nkd->nk", difference, precision, difference), axis=1)
    return energy, distance


def ood_matrix(energy, distance, calibration):
    import numpy as np
    clip = calibration["score_clip"]
    return np.column_stack((
        np.clip((energy-calibration["energy_center"])/calibration["energy_scale"], -clip, clip),
        np.clip((distance-calibration["distance_center"])/calibration["distance_scale"], -clip, clip),
    ))


def calibrate_scores(id_energy, id_distance, ood_energy, ood_distance, smoke):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    e_center = float(np.median(id_energy))
    d_center = float(np.median(id_distance))
    e_scale = float(max(np.quantile(id_energy, .75)-np.quantile(id_energy, .25), 1e-6))
    d_scale = float(max(np.quantile(id_distance, .75)-np.quantile(id_distance, .25), 1e-6))
    calibration = {"version": 2, "calibrated": not smoke, "score_clip": 8.0,
                   "energy_center": e_center, "energy_scale": e_scale,
                   "distance_center": d_center, "distance_scale": d_scale}
    known_matrix = ood_matrix(id_energy, id_distance, calibration)
    ood_features = ood_matrix(ood_energy, ood_distance, calibration)
    classifier = LogisticRegression(class_weight="balanced", max_iter=500, random_state=SEED)
    classifier.fit(np.concatenate([known_matrix, ood_features]),
                   np.concatenate([np.zeros(len(known_matrix)), np.ones(len(ood_features))]))
    # Larger energy and distance must never make an image look more familiar.
    weights = np.maximum(classifier.coef_[0], 0)
    if not np.any(weights):
        raise RuntimeError("OOD calibration produced no usable positive score direction.")
    known_risk = classifier.intercept_[0] + known_matrix @ weights
    calibration.update({"energy_weight": float(weights[0]), "distance_weight": float(weights[1]),
                        "intercept": float(classifier.intercept_[0]),
                        "threshold": float(np.quantile(known_risk, .95)),
                        "target_known_coverage": .95, "known_validation_count": len(known_matrix),
                        "ood_calibration_count": len(ood_features)})
    return calibration


def fit_ood(model, splits, labels, plant_val, cifar_val, device, batch_size, run_dir, smoke):
    import numpy as np
    label_to_index = {name: i for i, name in enumerate(labels)}
    train_features, _, train_targets = extract_features(model, splits["train"], label_to_index, device, batch_size)
    means = np.stack([train_features[train_targets == i].mean(axis=0) for i in range(len(labels))])
    centered = train_features - means[train_targets]
    variance = centered.var(axis=0) + .1 * train_features.var(axis=0) + 1e-4
    precision = 1 / variance
    np.savez_compressed(run_dir / "ood_stats.npz", means=means, precision=precision)
    known_features, known_logits, _ = extract_features(model, splits["validation"], label_to_index, device, batch_size)
    ood_features, ood_logits, _ = extract_features(model, [*plant_val, *cifar_val], label_to_index, device, batch_size)
    id_energy, id_distance = score_components(known_features, known_logits, means, precision)
    ood_energy, ood_distance = score_components(ood_features, ood_logits, means, precision)
    calibration = calibrate_scores(id_energy, id_distance, ood_energy, ood_distance, smoke)
    write_json(run_dir / "ood_calibration.json", calibration)
    return means, precision, calibration


def risk_scores(features, logits, means, precision, calibration):
    energy, distance = score_components(features, logits, means, precision)
    features = ood_matrix(energy, distance, calibration)
    return calibration["intercept"] + features @ [calibration["energy_weight"], calibration["distance_weight"]]


def evaluate_export(model, splits, labels, plant_test, cifar_test, external_plant, digital_known,
                    means, precision, calibration, device, batch_size, run_dir, smoke):
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score, roc_curve
    label_to_index = {name: i for i, name in enumerate(labels)}
    known_features, known_logits, truth = extract_features(model, splits["test"], label_to_index, device, batch_size)
    prediction = known_logits.argmax(axis=1)
    accuracy = float(accuracy_score(truth, prediction))
    macro_f1 = float(f1_score(truth, prediction, average="macro", zero_division=0))
    matrix = confusion_matrix(truth, prediction, labels=list(range(len(labels)))).tolist()
    id_risk = risk_scores(known_features, known_logits, means, precision, calibration)
    plant_features, plant_logits, _ = extract_features(model, plant_test, label_to_index, device, batch_size)
    cifar_features, cifar_logits, _ = extract_features(model, cifar_test, label_to_index, device, batch_size)
    plant_risk = risk_scores(plant_features, plant_logits, means, precision, calibration)
    cifar_risk = risk_scores(cifar_features, cifar_logits, means, precision, calibration)
    all_ood = np.concatenate([plant_risk, cifar_risk])
    auroc = float(roc_auc_score(np.r_[np.zeros(len(id_risk)), np.ones(len(all_ood))], np.r_[id_risk, all_ood]))
    # ID is the positive class for the standard FPR95 definition: OOD accepted at 95% ID recall.
    fpr, tpr, _ = roc_curve(np.r_[np.ones(len(id_risk)), np.zeros(len(all_ood))], np.r_[-id_risk, -all_ood])
    fpr95 = float(fpr[np.where(tpr >= .95)[0][0]])
    order = np.argsort(id_risk)
    curve = []
    for coverage in np.linspace(.1, 1.0, 10):
        count = max(1, int(len(order) * coverage))
        chosen = order[:count]
        curve.append({"coverage": float(count/len(order)), "risk": float(1 - np.mean(truth[chosen] == prediction[chosen]))})
    external = {}
    for name, samples in (("plantdoc_known", external_plant), ("digital_green_known", digital_known)):
        if samples:
            _, outputs, targets = extract_features(model, samples, label_to_index, device, batch_size)
            external[name] = {"count": len(samples), "accuracy": float(accuracy_score(targets, outputs.argmax(axis=1)))}
        else:
            external[name] = {"count": 0, "accuracy": None}
    evaluation = {"smoke_test": smoke, "known_test_count": len(truth), "agricultural_ood_test_count": len(plant_test),
                  "cifar_ood_test_count": len(cifar_test), "accuracy": accuracy, "macro_f1": macro_f1,
                  "auroc": auroc, "fpr95": fpr95, "confusion_matrix": {"labels": labels, "values": matrix},
                  "risk_coverage": curve, "known_test_coverage": float(np.mean(id_risk <= calibration["threshold"])),
                  "agricultural_ood_rejection": float(np.mean(plant_risk > calibration["threshold"])),
                  "cifar_ood_rejection": float(np.mean(cifar_risk > calibration["threshold"])),
                  "external_known": external}
    write_json(run_dir / "evaluation.json", evaluation)
    LOGGER.info("Test results: accuracy %.4f macro F1 %.4f AUROC %.4f FPR95 %.4f", accuracy, macro_f1, auroc, fpr95)
    return evaluation


def main():
    parser = argparse.ArgumentParser(description="Download, train, calibrate and export Agricultural Vision")
    parser.add_argument("--smoke-test", action="store_true", help="One epoch on tiny subsets; outputs stay separate")
    parser.add_argument("--resume", action="store_true", help="Resume matching latest checkpoint")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or (args.resume and args.smoke_test):
        parser.error("Epochs and batch size must be positive; smoke runs cannot resume a full run.")
    run_dir = ROOT / "artifacts" / ("smoke" if args.smoke_test else "full")
    setup_logging(run_dir)
    try:
        random.seed(SEED)
        import numpy as np
        import torch
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
        revisions = download_sources(run_dir)
        splits, labels, plant_val, plant_test, cifar_val, cifar_test, external_plant, digital_known = make_preflight(args.smoke_test, revisions, run_dir)
        model, device, batch_size, _ = train_model(splits, labels, revisions, run_dir, args)
        means, precision, calibration = fit_ood(model, splits, labels, plant_val, cifar_val, device, batch_size, run_dir, args.smoke_test)
        evaluate_export(model, splits, labels, plant_test, cifar_test, external_plant, digital_known,
                        means, precision, calibration, device, batch_size, run_dir, args.smoke_test)
        torch.save(model.cpu().state_dict(), run_dir / "model.pt")
        class_map = []
        for label in labels:
            pair = canonical_pair(label)
            if pair is None:
                raise RuntimeError(f"Cannot export crop and condition from class {label!r}")
            class_map.append({"label": label, "crop": pair[0].replace("_", " ").title(), "condition": pair[1].title()})
        write_json(run_dir / "class_map.json", class_map)
        write_json(run_dir / "preprocess.json", {"size": 224, "mean": MEAN, "std": STD, "color_mode": "RGB"})
        LOGGER.info("Export complete: %s", run_dir)
    except Exception:
        LOGGER.exception("Training pipeline failed")
        raise


if __name__ == "__main__":
    main()
