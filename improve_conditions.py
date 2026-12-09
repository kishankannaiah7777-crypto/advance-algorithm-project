"""Fit a 24-class leaf readout on the two existing EfficientNet encoders and audit it against the live pipeline."""
import argparse
import csv
import hashlib
import shutil
import json
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import train
from backend.app.inference import ModelInferenceService
from field_adapt import FIELD_LABELS

OUT = Path("artifacts/domain_refinement")
LIVE = Path("artifacts/full")
SEED = 1204
PARTS = ("train", "validation", "test")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2), encoding="utf-8")


def fingerprint(path):
    with Image.open(path) as im:
        # pHash distances are also checked against the mirrored reference.
        gray = im.convert("L")
        return [int(str(imagehash.phash(view)), 16) for view in (gray, ImageOps.mirror(gray))]


def build_manifest(labels):
    base = read(LIVE / "split_manifest.json")
    fitted = read("artifacts/healthy_paddy/fit_splits.json")
    membership = defaultdict(set)
    for part in PARTS:
        for manifest in (base, read("artifacts/field_candidate/field_split_manifest.json"),
                         read("artifacts/rice_specialist/split_manifest.json"), read("artifacts/rice_plus/split_manifest.json")):
            for path in manifest[part]:
                membership[path].add(part)
        for name, paths in fitted.items():
            if name.endswith("_" + part):
                for path in paths:
                    membership[path].add(part)
    for path, _, part, _ in read("artifacts/panicle/split_manifest.json"):
        membership[path].add(part)

    groups = defaultdict(list)
    for part in PARTS:
        for source, paths in (("primary", base[part]), ("paddy", fitted["paddy_" + part]),
                              ("bangladesh", fitted["bangladesh_" + part])):
            for path in paths:
                raw = Path(path).parent.name
                label = FIELD_LABELS.get(raw) if source == "paddy" else ("Rice_Healthy" if raw == "Healthy" else raw)
                if membership[path] == {part} and label in labels:
                    groups[part, source, label].append(path)
    # External sources never supply training or validation images.
    pairs = {train.canonical_pair(k): k for k in labels}
    for path in Path("data/plantdoc_safe").glob("*/*/*"):
        label = pairs.get(train.canonical_pair(path.parent.name))
        if label and path.suffix.lower() in train.IMAGE_SUFFIXES:
            groups["test", "plantdoc", label].append(str(path))
    import pyarrow.parquet as pq
    diagnoses = defaultdict(set)
    for rec in pq.read_table("data/digital_green/annotations.parquet").to_pylist():
        if rec.get("country", "India") != "India" or not rec.get("image_file"):
            continue
        term = rec.get("diagnosis") or ""
        label = pairs.get(train.canonical_pair(f"{rec.get('crop', '')} {term}")) if term.strip() and ";" not in term else None
        diagnoses[rec["image_file"]].add(label)
    for file, options in diagnoses.items():
        path = Path("data/digital_green") / file
        if len(options) == 1 and None not in options and path.is_file():
            groups["test", "digital_green", next(iter(options))].append(str(path))

    rng = random.Random(SEED)
    rows = []
    for (part, source, label), paths in sorted(groups.items()):
        cap = 260 if part == "train" else 85
        rows.extend((path, part, source, label) for path in rng.sample(sorted(paths), min(cap, len(paths))))
    references = sorted(p for p, parts in membership.items() if 'train' in parts)
    validations = sorted(p for p, parts in membership.items() if 'validation' in parts)
    all_paths = sorted(set(references + validations + [r[0] for r in rows]))
    print("Checking photo fingerprints:", len(all_paths), flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        hashes = dict(zip(all_paths, pool.map(fingerprint, all_paths)))
    # Test against every contributing training set, including unused images of the original encoders.
    train_hashes = np.asarray([hashes[p] for p in references], dtype=np.uint64).reshape(-1)
    val_hashes = np.asarray([hashes[p] for p in validations], dtype=np.uint64).reshape(-1)
    retained = []
    for part in PARTS:
        seen = train.BKTree()
        for row in (r for r in rows if r[1] == part):
            h, mirror = hashes[row[0]]
            if part != "train" and np.any(np.bitwise_count(train_hashes ^ np.uint64(h)) <= 4):
                continue
            if part == "test" and np.any(np.bitwise_count(val_hashes ^ np.uint64(h)) <= 4):
                continue
            if seen.find(h, 4) is not None or seen.find(mirror, 4) is not None:
                continue
            seen.add(h, row[0])
            retained.append(row)
    write("split_manifest.json", retained)
    write("preflight.json", {"labels": labels, "seed": SEED, "fingerprints_checked": len(all_paths),
                              "conflicting_partition_paths": sum(len(v)>1 for v in membership.values()),
                              "sampled": len(rows), "retained": len(retained)})
    print("Retained", Counter(r[1] for r in retained), flush=True)
    return retained


@torch.inference_mode()
def extract(service, rows, part):
    rows = [r for r in rows if r[1] == part]
    features, baseline = [], []
    branch = service.healthy_paddy
    for start in range(0, len(rows), 8):
        rgbs = []
        for path, *_ in rows[start:start+8]:
            with Image.open(path) as im:
                rgbs.append(ImageOps.exif_transpose(im).convert("RGB"))
        tensor = torch.stack([service.transform(im) for im in rgbs]).to(service.device)
        general = service.model.avgpool(service.model.features(tensor)).flatten(1)
        rice = branch.net(tensor)
        features.append(torch.cat([torch.nn.functional.normalize(v) for v in (general, rice)], dim=1).cpu().numpy())
        if part != "train":
            logits = service.model.classifier(general).cpu().numpy()
            scores = train.risk_scores(general.cpu().numpy(), logits, service.means, service.precision, service.calibration)
            pred = np.where(scores <= service.calibration["threshold"], logits.argmax(1), -1)
            health_score = (rice @ branch.weight + branch.bias).cpu().numpy()
            dist = ((rice[:, None, :] - branch.means[None, :, :]).square()*branch.precision).sum(-1).amin(1).cpu().numpy()
            matches = (health_score >= 0) & (dist <= branch.max_distance)
            pred[matches] = np.where(health_score[matches] >= branch.threshold, len(service.class_map)-1, -1)
            for i in np.flatnonzero(pred >= 0):
                embed = service.subject_detector.encode(rgbs[i])
                if service.subject_detector.classify_embedding(embed) != "plant" or service.panicle_weights @ embed >= service.panicle_cutoff:
                    pred[i] = -1
            baseline.extend(pred)
        if start % 640 == 0:
            print(part, start, "/", len(rows), flush=True)
    return np.concatenate(features), np.array(baseline, dtype=int)


def summary(y, pred):
    return dict(photos=len(y), correct=int((pred == y).sum()), wrong=int(((pred >= 0) & (pred != y)).sum()),
                withheld=int((pred < 0).sum()))


def paired(rows, y, old, new, labels):
    report = {}
    for key, values in (("overall", ["all"] * len(rows)), ("condition", [r[3] for r in rows]),
                        ("crop", [labels[t].split("_")[0] for t in y]), ("source", [r[2] for r in rows])):
        values = np.array(values)
        report[key] = {name: {"before": summary(y[values == name], old[values == name]),
                              "after": summary(y[values == name], new[values == name])} for name in np.unique(values)}
    return report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    os.environ["MODEL_DEVICE"] = "cuda" if torch.cuda.is_available() else "cpu"
    service = ModelInferenceService(LIVE)
    labels = [r["label"] for r in service.class_map]
    rows = build_manifest(labels)
    def data(part):
        subset = [r for r in rows if r[1] == part]
        y = np.array([labels.index(r[3]) for r in subset])
        if len(set(y)) != len(labels):
            raise ValueError(f"{part} missing classes")
        x, old = extract(service, rows, part)
        return subset, y, x, old
    _, y, x, _ = data("train")
    clf = LogisticRegression(C=8, class_weight="balanced", max_iter=450)
    with threadpool_limits(limits=3):
        clf.fit(x, y)
    vr, vy, vx, vo = data("validation")
    prob = clf.predict_proba(vx)
    # Choose the confidence cutoff on validation only. Keeping acceptance fixed isolates label errors.
    best_score, cutoff = (0., 0), 1.
    for threshold in (.55, .7, .8, .9, .95):
        new = np.where((vo >= 0) & (prob.max(1) >= threshold), prob.argmax(1), vo)
        gains = [((new[vy==i]==i).mean() - (vo[vy==i]==i).mean()) for i in range(len(labels))]
        score = (float(np.mean(gains)), int((new==vy).sum() - (vo==vy).sum()))
        if score > best_score and score[1] > 0:
            best_score, cutoff = score, threshold
    def predict(x, old):
        p = clf.predict_proba(x)
        return np.where((old >= 0) & (p.max(axis=1) >= cutoff), p.argmax(1), old)
    report = {"labels": labels, "threshold": cutoff, "train_count": len(y),
              "validation": paired(vr, vy, vo, predict(vx,vo), labels)}
    tr, ty, tx, to = data("test")
    new = predict(tx, to)
    report["test"] = paired(tr, ty, to, new, labels)
    crop = report["test"]["crop"]
    gains = {k:v["after"]["correct"]-v["before"]["correct"] for k,v in crop.items()}
    report["release"] = bool(best_score[1]>0 and sum(gains.values())>0 and min(gains.values())>=0 and
                             sum(((new[ty==i]==i).mean()-(to[ty==i]==i).mean()) for i in range(len(labels)))>0)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    train.save_checkpoint(OUT/"condition_head.pt", dict(version=1, labels=labels, threshold=cutoff,
                          weights=torch.tensor(clf.coef_,dtype=torch.float32), bias=torch.tensor(clf.intercept_,dtype=torch.float32),
                          base_sha256=digest(LIVE/"model.pt"), rice_sha256=digest(LIVE/"healthy_paddy.pt")))
    report["head_sha256"] = digest(OUT/"condition_head.pt")
    write("comparison.json", report)
    print("Test", report["test"]["overall"], "crop gains", gains, "release", report["release"], flush=True)


def install():
    report = read(OUT / "comparison.json")
    head = OUT / "condition_head.pt"
    digest = hashlib.sha256(head.read_bytes()).hexdigest()
    if not report.get("release") or digest != report.get("head_sha256"):
        raise ValueError("This trained artifact has no matching approved evaluation.")
    classes = read(LIVE / "class_map.json") + [{"label": "Rice_Healthy", "crop": "Rice", "condition": "Healthy"}]
    # Check the intended destination's encoders and class order prior to replacing an installed head.
    state = torch.load(head, map_location="cpu", weights_only=True)
    expected = [c["label"] for c in classes]
    if state["labels"] != expected:
        raise ValueError("Class map has changed since fitting.")
    for key, filename in [("base_sha256", "model.pt"), ("rice_sha256", "healthy_paddy.pt")]:
        if hashlib.sha256((LIVE / filename).read_bytes()).hexdigest() != state[key]:
            raise ValueError(f"{filename} has changed since fitting.")
    conditions = [{"label": f"{c['crop']} - {c['condition']}", **report["test"]["condition"][c["label"]]} for c in classes]
    summary = {"overall": report["test"]["overall"]["all"], "conditions": conditions, "sources": report["test"]["source"]}
    audit = LIVE / "condition_evaluation.json"
    audit.with_suffix(".tmp").write_text(json.dumps({"model_hash": digest, "summary": summary}, indent=2))
    with (OUT / "per_condition.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["crop_condition", "photos", "correct_before", "correct_after", "wrong_before",
                         "wrong_after", "withheld_before", "withheld_after"])
        for row in conditions:
            before, after = row["before"], row["after"]
            writer.writerow([row["label"], after["photos"], before["correct"], after["correct"], before["wrong"],
                             after["wrong"], before["withheld"], after["withheld"]])
    staged = LIVE / "condition_head.tmp"
    shutil.copyfile(head, staged)
    staged.replace(LIVE / "condition_head.pt")
    audit.with_suffix(".tmp").replace(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--install", action="store_true", help="Install the previously fitted and approved export.")
    if parser.parse_args().install:
        install()
    else:
        main()
