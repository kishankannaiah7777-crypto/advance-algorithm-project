"""Train and audit grain-head routing on the local labeled rice photograph collections."""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from backend.app.relevance import SubjectDetector, REVISION

ROOT = Path("data/grain_field")
OUT = Path("artifacts/panicle")
SPLITS = ("train", "validation", "test")
# Manually reviewed visible grain heads in a seeded draw of source-labeled normal rice.
PADDY = {"train": [3, 10, 12, 13, 17, 26, 41, 44, 47, 48, 55, 56, 60, 64, 66, 70, 71, 76, 79],
         "validation": [1, 6, 11, 19, 30, 34, 35, 39, 40, 41, 45, 47],
         "test": [4, 5, 7, 15, 19, 24, 29, 31, 34, 42, 43, 45]}
# Assign related Ahmed scenes, including mirrored and near-consecutive shots, together.
AHMED = {
    "Healthy": {"train": [142, 145, 146, 166, 180, 183, 184, 185, 186],
                "validation": [182], "test": [181, 187]},
    "False Smut": {"validation": [16, 17, 18, 23, 25, 33, 34, 35, 36, 45],
                   "test": [4, 5, 11, 26, 27, 28, 29, 39, 40, 43, 44]},
    "Neck Blast": {"validation": [76, 78, 85, 89, 94, 95, 96, 97, 100, 115, 118, 123, 124, 125],
                   "test": [101, 102, 103, 104, 105, 106, 107, 108, 109, 111, 112, 98]},
}


def examples():
    fitted = json.loads(Path("artifacts/healthy_paddy/fit_splits.json").read_text())
    rows = []
    for split in SPLITS:
        normal = [x for x in fitted["paddy_" + split] if Path(x).parent.name == "normal"]
        draw = random.Random(520).sample(normal, 80 if split == "train" else 48)
        rows.extend((Path(draw[i]), "healthy", split, "paddy") for i in PADDY[split])
        primary = sorted(fitted["primary_" + split])
        rows.extend((Path(x), "leaf", split, "primary") for x in random.Random(37).sample(primary, 110))
    for folder, assignments in AHMED.items():
        for file in sorted((ROOT / folder).glob("*.jpg")):
            number = int(file.stem.split("_")[-1])
            split = next((s for s, ids in assignments.items() if number in ids), None)
            if split is None and folder == "Healthy":
                continue
            rows.append((file, "healthy" if folder == "Healthy" else "diseased", split or "train", "ahmed"))
    # These isolated ears supplement fitting only. Evaluation uses field photographs.
    for path in sorted(Path("data/rice_panicle_blast/unpacked").rglob("*.jpg")):
        rows.append((path, "healthy" if path.parent.name == "Healthy" else "diseased", "train", "studio"))
    return rows


def oriented(image):
    rgb = image.convert("RGB")
    orientation = image.getexif().get(274, 1)
    rgb.info.clear()
    rgb.getexif()[274] = orientation
    return ImageOps.exif_transpose(rgb)


def fingerprints(path):
    with Image.open(path) as im:
        view = oriented(im).convert("L")
        return tuple(int(str(imagehash.phash(image)), 16) for image in (view, ImageOps.mirror(view)))


def dedup(rows, exclude):
    # Connected components include mirrors and cross-label conflicts, before any feature fitting.
    parents = list(range(len(rows)))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    unique, hashes = {}, []
    for i, (path, *_rest) in enumerate(rows):
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest in unique:
            old = unique[digest]
            parents[i] = root(old)
            hashes.append(hashes[old])
            continue
        values = fingerprints(path)
        for old in unique.values():
            if min((v ^ hashes[old][0]).bit_count() for v in values) <= 8:
                parents[root(old)] = root(i)
        unique[digest] = i
        hashes.append(values)
    groups = {}
    for i in range(len(rows)):
        groups.setdefault(root(i), []).append(i)
    challenge = fingerprints(exclude) if exclude else ()
    kept = []
    for ids in groups.values():
        if len({rows[i][1] for i in ids}) > 1:
            continue
        if any((v ^ c).bit_count() <= 8 for i in ids for v in hashes[i] for c in challenge):
            continue
        # Drop groups spanning existing partitions rather than moving their members into training.
        if len({rows[i][2] for i in ids}) == 1:
            kept.append(rows[ids[0]])
    return kept


def run(exclude):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = dedup(examples(), exclude)
    (OUT / "split_manifest.json").write_text(json.dumps([[str(p), *rest] for p, *rest in rows], indent=2))
    detector = SubjectDetector()
    vectors, relevance = [], []
    for i, (path, *_rest) in enumerate(rows):
        with Image.open(path) as im:
            vector = detector.encode(oriented(im))
        vectors.append(vector)
        relevance.append(detector.classify_embedding(vector) == "plant")
        if i % 100 == 0:
            print("Encoded", i, "of", len(rows), flush=True)
    x = np.stack(vectors)
    classes, splits, sources = np.array([r[1:] for r in rows]).T
    grain, healthy = classes != "leaf", classes == "healthy"
    train, val, test = [splits == s for s in SPLITS]
    weights = {"revision": REVISION}
    def fit(name, mask, labels):
        model = LogisticRegression(C=1., class_weight="balanced", max_iter=500).fit(x[mask] * 8, labels[mask])
        coef = model.coef_[0] * 8
        weights[name + "_weights"] = coef.tolist()
        weights[name + "_bias"] = float(model.intercept_[0])
        return x @ coef + model.intercept_[0]
    subject = fit("grain", train, grain)
    condition = fit("healthy", train & grain, healthy)
    weights["grain_min"] = max(0., float(subject[val & ~grain].max()) + .1)
    weights["healthy_min"] = max(2.2, float(condition[val & grain & ~healthy].max()) + .15)
    routed = (subject >= weights["grain_min"]) & np.array(relevance)
    accepted = routed & (condition >= weights["healthy_min"])
    report = {}
    for split in SPLITS:
        for label in ("healthy", "diseased", "leaf"):
            mask = (classes == label) & (splits == split)
            report[split + "_" + label] = {"total": int(mask.sum()), "routed": int(routed[mask].sum()),
                                            "healthy_calls": int(accepted[mask].sum())}
    # Enable a health claim only after substantial independent field evidence in both classes.
    # A small or one-sided holdout can support a photo-type message, but cannot justify diagnosis.
    weights["healthy_enabled"] = all(report[s + "_healthy"]["healthy_calls"] >= 10
                                     and report[s + "_diseased"]["total"] >= 30
                                     and report[s + "_diseased"]["healthy_calls"] == 0
                                     for s in ("validation", "test"))
    report["healthy_enabled"] = weights["healthy_enabled"]
    report["retained_sources"] = dict(Counter(sources))
    (OUT / "evaluation.json").write_text(json.dumps(report, indent=2))
    (OUT / "panicle.json").write_text(json.dumps(weights))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exclude-photo", type=Path, help="Exclude matching challenge images before fitting.")
    run(parser.parse_args().exclude_photo)


