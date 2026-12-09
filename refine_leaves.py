"""Refine the live classifier on known leaf classes with the original familiarity gate fixed."""
import copy
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

import field_adapt
import train as base

ROOT = Path(__file__).resolve().parent
LIVE = ROOT / "artifacts/full"
OUT = ROOT / "artifacts/leaf_refinement"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sample_by_class(samples, limit):
    grouped = defaultdict(list)
    for s in samples:
        grouped[s.label].append(s)
    rng = random.Random(base.SEED)
    return [s for _, group in sorted(grouped.items()) for s in rng.sample(group, min(len(group), limit))]


def metrics(y, prediction, accepted):
    return {
        "count": len(y), "accepted": int(accepted.sum()),
        "wrong_accepted": int(((prediction != y) & accepted).sum()),
        "accuracy": float((y == prediction).mean()),
        "macro_f1": float(f1_score(y, prediction, labels=np.unique(y), average="macro", zero_division=0)),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base.setup_logging(OUT)
    torch.manual_seed(base.SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    original, labels = field_adapt.original_splits()
    index = {label: i for i, label in enumerate(labels)}
    field = {}
    for part, files in read(ROOT / "artifacts/field_candidate/field_split_manifest.json").items():
        samples = [base.Sample(ROOT / f, field_adapt.FIELD_LABELS[Path(f).parent.name], "paddy_doctor") for f in files]
        field[part] = [s for s in samples if s.label in index]

    model = field_adapt.candidate_model(labels).eval().to(device)
    stats = np.load(LIVE / "ood_stats.npz")
    cal = read(LIVE / "ood_calibration.json")
    head = copy.deepcopy(model.classifier[1]).cpu()
    train_samples = sample_by_class(original["train"], 120) + sample_by_class(field["train"], 180)
    base.write_json(OUT / "training_manifest.json", [str(s.path.relative_to(ROOT)) for s in train_samples])

    def features(samples, name):
        base.LOGGER.info("Encoding %s (%d images) on %s", name, len(samples), device)
        x, logits, y = base.extract_features(model, samples, index, device, 8)
        risk = np.concatenate([base.risk_scores(x[i:i+64], logits[i:i+64], stats["means"], stats["precision"], cal)
                               for i in range(0, len(y), 64)])
        return torch.from_numpy(x), logits.argmax(1), y, risk <= cal["threshold"]

    x, _, truth, _ = features(train_samples, "training")
    val = [features(original["validation"], "primary validation"), features(field["validation"], "field validation")]
    y = torch.from_numpy(truth)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.00015)
    for epoch in range(3):
        for ids in torch.randperm(len(y)).split(48):
            loss = torch.nn.functional.cross_entropy(head(x[ids]), y[ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        base.save_checkpoint(OUT / "checkpoint.pt", {"epoch": epoch+1, "optimizer": optimizer.state_dict(), "head": head.state_dict()})
        base.LOGGER.info("Completed classifier epoch %d/3; validation wrong accepted: %s", epoch+1,
                         [int(((head(v).detach().argmax(1).numpy() != truth) & accepted).sum()) for v, _, truth, accepted in val])

    # Fixed training length. One paired comparison, with identical acceptance decisions.
    report = {"base_weights_sha256": hashlib.sha256((LIVE/"model.pt").read_bytes()).hexdigest(),
              "labels": labels, "train_count": len(train_samples), "epochs": 3, "device": str(device),
              "gate": "Original backbone, energy logits, Mahalanobis statistics and calibrated threshold.", "groups": {}}
    def compare(data, name):
        v, before, truth, accepted = data
        after = head(v).detach().argmax(1).numpy()
        report["groups"][name] = {key: metrics(truth, pred, accepted) for key,pred in [("live",before),("candidate",after)]}
        base.LOGGER.info("%s %s",name,report["groups"][name])
    for name, data in zip(("primary_validation","field_validation"), val):
        compare(data,name)
    for name, samples in [("primary_test",original["test"]), ("field_test",field["test"])]:
        compare(features(samples,name),name)
    base.save_checkpoint(OUT / "classification_head.pt",head.state_dict())
    base.write_json(OUT / "comparison.json",report)


if __name__ == "__main__":
    main()
