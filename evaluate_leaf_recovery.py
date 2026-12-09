"""Evaluate, in isolation, recovery of familiar leaves withheld by the general OOD score."""
import json
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

import improve_conditions as domain
import train
from backend.app.inference import ModelInferenceService

OUT = domain.OUT


def negatives(labels):
    cal, test, _, _ = train.plantdoc_sets(labels, [], False)
    bank = domain.read("artifacts/healthy_paddy/fit_splits.json")
    existing = {r[0] for r in domain.read(OUT/"split_manifest.json")}
    result = []
    rng = random.Random(1204)
    for part, plantdoc, cifar in [("validation", cal, "calibration"), ("test", test, "test")]:
        sources = {"plantdoc_ood": [str(s.path.relative_to(train.ROOT)) for s in plantdoc],
                   "rice_ood": bank["unseen_"+part],
                   "noncrop": [str(p) for p in Path("data/cifar10", cifar).glob("*.png")]}
        for source, paths in sources.items():
            paths = sorted(set(paths) - existing)
            result.extend((p, part, source, "unfamiliar") for p in rng.sample(paths, min(650,len(paths))))
    # Exclude near duplicates from both negative partitions and all labeled reference photos.
    reference = [train.Sample(Path(p), "reference", "reference") for p in sorted(existing)]
    clean, _ = train.deduplicate([train.Sample(Path(r[0]), r[3], r[2]) for r in result], reference)
    kept = {str(r.path) for r in clean}
    return [r for r in result if r[0] in kept]


@torch.inference_mode()
def eligible(service, rows, readout, centers, labels):
    # Only run the additional decision when subject, grain-head and healthy-rice policies permit it.
    out = []
    w, b = (readout[k].to(service.device) for k in ("weights","bias"))
    branch = service.healthy_paddy
    for start in range(0,len(rows),8):
        images = []
        for path, *_ in rows[start:start+8]:
            with Image.open(path) as im:
                images.append(ImageOps.exif_transpose(im).convert("RGB"))
        batch = torch.stack([service.transform(im) for im in images]).to(service.device)
        base = service.model.avgpool(service.model.features(batch)).flatten(1)
        rice = branch.net(batch)
        logits = service.model.classifier(base).cpu().numpy()
        risk = train.risk_scores(base.cpu().numpy(), logits, service.means, service.precision, service.calibration)
        healthy = rice @ branch.weight + branch.bias
        distances = ((rice[:,None,:]-branch.means[None,:,:]).square()*branch.precision).sum(-1).amin(1)
        possible = (risk > service.calibration["threshold"]) & ~((healthy>=0)&(distances<=branch.max_distance)).cpu().numpy()
        x = torch.cat([F.normalize(base),F.normalize(rice)],dim=1)
        prob, predicted = F.linear(x,w,b).softmax(1).max(1)
        sims = (F.normalize(x) @ centers.T).reshape(len(x),len(labels),-1).amax(2)
        neighbor = sims.argmax(1)
        for j in range(len(x)):
            if not possible[j] or neighbor[j] != predicted[j] or prob[j] < .90:
                continue
            e = service.subject_detector.encode(images[j])
            if service.subject_detector.classify_embedding(e) != "plant" or e @ service.panicle_weights >= service.panicle_cutoff:
                continue
            path, part, source, truth = rows[start+j]
            pred = predicted[j].item()
            out.append(dict(path=path, part=part, source=source, truth=truth, predicted=labels[pred],
                            similarity=sims[j,pred].item(), confidence=prob[j].item()))
        if start % 960 == 0:
            print("Checking",rows[0][1], start, "/", len(rows),flush=True)
    return out


def main():
    os.environ["MODEL_DEVICE"] = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(3)
    service = ModelInferenceService(domain.LIVE)
    readout = torch.load(OUT/"condition_head.pt",weights_only=True,map_location="cpu")
    labels = readout["labels"]
    rows = domain.read(OUT/"split_manifest.json")
    x,_ = domain.extract(service,rows,"train")
    y = np.array([r[3] for r in rows if r[1]=="train"])
    with threadpool_limits(limits=3):
        centers = np.vstack([KMeans(n_clusters=6, n_init=2, random_state=1204).fit(x[y==label]).cluster_centers_
                             for label in labels])
    centers = F.normalize(torch.as_tensor(centers,device=service.device))
    rows += negatives(labels)
    domain.write("recovery_ood_manifest.json",[r for r in rows if r[3]=="unfamiliar"])
    val = eligible(service,[r for r in rows if r[1]=="validation"],readout,centers,labels)
    # A new acceptance requires both heads to agree and the image to lie close to a labeled cluster.
    # The threshold clears all eligible validation mistakes for its predicted class with a margin.
    cutoffs = {}
    for label in labels:
        candidates = [r for r in val if r["predicted"]==label]
        errors = [r["similarity"] for r in candidates if r["truth"] != label]
        cutoff = max([.76]+[v+.035 for v in errors])
        positives = sum(r["truth"]==label and r["similarity"]>=cutoff for r in candidates)
        cutoffs[label] = cutoff if positives>=3 else 2.
    test = eligible(service,[r for r in rows if r[1]=="test"],readout,centers,labels)
    report = {"thresholds":cutoffs}
    for part, pool in [("validation",val),("test",test)]:
        recovered = [r for r in pool if r["similarity"]>=cutoffs[r["predicted"]]]
        report[part] = {"known_correct":sum(r["predicted"]==r["truth"] for r in recovered),
                        "known_wrong":sum(r["truth"]!="unfamiliar" and r["truth"]!=r["predicted"] for r in recovered),
                        "ood_newly_accepted":sum(r["truth"]=="unfamiliar" for r in recovered),
                        "sample_counts":dict(Counter(r[2] for r in rows if r[1]==part)),
                        "recovered":recovered}
    t = report["test"]
    # This is an independent release gate for additional acceptances. Test errors never tune the cutoffs.
    report["release"] = t["known_correct"]>=5 and t["known_wrong"]==0 and t["ood_newly_accepted"]==0
    domain.write("recovery_evaluation.json",report)
    train.save_checkpoint(OUT/"recovery.pt",{"centers":centers.cpu(),"cutoffs":torch.tensor([cutoffs[k] for k in labels]),
                         "condition_sha256":domain.hashlib.sha256((OUT/"condition_head.pt").read_bytes()).hexdigest()})
    print({k:v for k,v in t.items() if k!="recovered"}, "Release recovery", report["release"],flush=True)


if __name__=="__main__":
    main()
