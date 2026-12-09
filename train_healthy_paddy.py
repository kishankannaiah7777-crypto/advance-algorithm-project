"""Train a conservative Healthy Rice branch using the existing split manifests."""
import hashlib
import json
import random
import zipfile
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import train as base
import field_adapt

ROOT = base.ROOT
OUT = ROOT / "artifacts/healthy_paddy"
SOURCE = "LeafNet75/Rice-Disease-Classification-Dataset"
REV = "2f1db61320aa14a422107dbb0da9112f9b673286"
SEED = 42


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def new_source():
    from huggingface_hub import HfFileSystem
    dest = base.DATA / "leafnet_extra"
    inventory = dest / "inventory.json"
    if not inventory.exists():
        dest.mkdir(parents=True, exist_ok=True)
        remote = f"datasets/{SOURCE}@{REV}/rename.zip"
        records = []
        with HfFileSystem().open(remote, "rb", block_size=4*1024**2) as stream, zipfile.ZipFile(stream) as z:
            for item in z.infolist():
                if not item.filename.lower().endswith((".jpg",".jpeg",".png")):
                    continue
                folder = item.filename.split("/")[0]
                if folder == "Rice___Healthy":
                    label = "Healthy"
                elif folder == "Rice___Leaf_Blast" and item.header_offset < 6_000_000:
                    label = "Other"
                else:
                    continue
                raw = z.read(item)
                path = dest / label / (hashlib.sha256(raw).hexdigest()+".jpg")
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(raw)
                records.append(dict(source_path=item.filename,path=str(path.relative_to(ROOT)),label=label))
        base.write_json(inventory,records)
    return [base.Sample(ROOT/r["path"],r["label"],"leafnet") for r in read(inventory)]


def sample(paths, limit):
    return random.Random(SEED).sample(sorted(paths),min(limit,len(paths)))


def groups():
    original = read(ROOT/"artifacts/full/split_manifest.json")
    field = read(ROOT/"artifacts/rice_specialist/split_manifest.json")
    bangla = read(ROOT/"artifacts/rice_plus/split_manifest.json")
    groups = {}
    for part in original:
        primary = [ROOT/f for f in original[part]]
        if part == "train":
            primary = [p for label in sorted({p.parent.name for p in primary}) for p in sample([x for x in primary if x.parent.name==label],95)]
        groups[f"primary_{part}"] = primary
        for origin, splits in [("paddy",field),("bangladesh",bangla)]:
            groups[f"{origin}_{part}"] = [ROOT/f for f in splits[part]]
    full_reference = {ROOT/p for manifest in [original,field,bangla] for split in manifest.values() for p in split}
    downy=sorted((base.DATA/"paddy_doctor/images/downy_mildew").glob("*.jpg"))
    unseen=[p for cls in ["Rice_Stripes","Rice_Leaffolder"] for p in (base.DATA/"rice_bangladesh/images"/cls).glob("*")]
    cal=[p for cls in ["Leaf_Scald","Insect"] for p in (base.DATA/"rice_bangladesh/images"/cls).glob("*")]
    challenges=[p for p in field_adapt.CHALLENGE_FILES if p.is_file()]
    ref=[base.Sample(p,"reference","reference") for p in sorted(full_reference.union(challenges))]
    # Compare all additions and both unfamiliar-condition partitions to the established splits.
    additions=new_source()
    others=[base.Sample(p,"Other",src) for src,paths in [("unseen_test",downy+unseen),("unseen_validation",cal)] for p in paths]
    result, audit=base.deduplicate(others+additions,ref)
    for name in ["unseen_test","unseen_validation","leafnet"]:
        groups[name if name!="leafnet" else "leafnet_train"]=[s.path for s in result if s.source==name]
    base.write_json(OUT/"preflight.json",{"repo":SOURCE,"revision":REV,"new_raw":len(additions),"counts":{k:dict(Counter(p.parent.name for p in v)) for k,v in groups.items()},"filtered":audit["duplicate_or_unreadable"]})
    base.write_json(OUT/"splits.json",{k:[str(p.relative_to(ROOT)) for p in v] for k,v in groups.items()})
    return groups



def train(groups):
    from sklearn.linear_model import LogisticRegression
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base.LOGGER.info("Training Healthy Rice classifier using %s", device)
    old = ROOT / "artifacts/rice_plus"
    sources = {**read(ROOT/"artifacts/full/source_manifest.json"), **read(old/"source_manifest.json"),
               "leafnet": {"repo": SOURCE, "revision": REV}}
    base.write_json(OUT/"sources.json", sources)
    net = base.build_model(len(read(old/"class_map.json")), pretrained=False)
    net.load_state_dict(torch.load(old/"model.pt", map_location="cpu", weights_only=True))
    net = net.eval().to(device)
    # Use one seeded half of each negative development class for fitting and
    # keep the other half for threshold selection. Final unseen classes stay separate.
    groups = dict(groups)
    pool = groups["unseen_validation"]
    hard = set()
    for cls in sorted({p.parent.name for p in pool}):
        same = [p for p in pool if p.parent.name == cls]
        hard.update(sample(same, len(same)//2))
    groups["lookalike_train"] = sorted(hard)
    groups["unseen_validation"] = [p for p in pool if p not in hard]
    base.write_json(OUT/"fit_splits.json", {k:[str(p.relative_to(ROOT)) for p in paths] for k,paths in groups.items()})
    data = {}
    for name, paths in groups.items():
        samples = [base.Sample(p,"healthy" if p.parent.name in {"normal","Healthy"} else "other",name) for p in paths]
        x,_,y = base.extract_features(net,samples,{"healthy":1,"other":0},device,8)
        data[name] = x,y
        base.LOGGER.info("%s: %d photos, %d healthy",name,len(y),int(y.sum()))
    train_groups=[(x,y) for key,(x,y) in data.items() if key.endswith("_train")]
    x=np.concatenate([x for x,y in train_groups]); y=np.concatenate([y for x,y in train_groups])
    clf=LogisticRegression(C=0.1,max_iter=500,class_weight="balanced",random_state=SEED).fit(x,y)
    means=np.stack([x[y==1].mean(0) for x,y in train_groups if y.any()])
    precision=1/(x[y==1].var(0)+0.1*x.var(0)+1e-4)
    def scores(x):
        z=x@clf.coef_[0]+clf.intercept_[0]
        d=np.min(np.stack([((x-m)**2*precision).sum(1) for m in means]),axis=0)
        return z,d
    validation=[(scores(x),y) for k,(x,y) in data.items() if k.endswith("_validation")]
    # Choose a cutoff on validation only. Screen against each negative source individually.
    threshold=max(0.,max(float(np.quantile(z[y==0],.99,method="higher")) for (z,d),y in validation if np.any(y==0)))
    max_dist=float(np.quantile(np.concatenate([d[y==1] for (z,d),y in validation]),.99))
    groups_report={}
    for k,(x,y) in data.items():
        if k.endswith("_train"): continue
        z,d=scores(x); accepted=(z>=threshold)&(d<=max_dist)
        groups_report[k]={"photos":len(y),"healthy":int(y.sum()),"healthy_recognized":int((accepted&(y==1)).sum()),
                          "nonhealthy":int((y==0).sum()),"false_healthy":int((accepted&(y==0)).sum())}
    report={"training_photos":sum(len(v) for _,v in train_groups),
            "healthy_training_photos":sum(int(v.sum()) for _,v in train_groups),"logit_threshold":threshold,
            "max_distance":max_dist,"evaluation_scope":"Healthy Rice branch before input relevance check","groups":groups_report}
    base.write_json(OUT/"evaluation.json",report)
    payload={"version":1,"base_sha256":hashlib.sha256((ROOT/"artifacts/full/model.pt").read_bytes()).hexdigest(),
             "features":net.cpu().features.state_dict(),"weight":torch.tensor(clf.coef_[0],dtype=torch.float32),
             "bias":float(clf.intercept_[0]),"means":torch.tensor(means),"precision":torch.tensor(precision),
             "max_distance":max_dist,"threshold":threshold}
    base.save_checkpoint(OUT/"healthy_paddy.pt",payload)
    print(json.dumps(report,indent=2),flush=True)


def verify_service(groups):
    from collections import Counter
    from backend.app.healthy_paddy import HealthyPaddy
    from backend.app.inference import ModelInferenceService

    live = ROOT / "artifacts/full"
    service = ModelInferenceService(live)
    service.healthy_paddy = HealthyPaddy(OUT/"healthy_paddy.pt", live/"model.pt", service.device)
    summary = {}
    first_demo = None
    for name in ["paddy_test", "bangladesh_test", "unseen_test", "primary_test"]:
        for healthy in [True,False]:
            subset = [p for p in groups[name] if (p.parent.name in {"normal","Healthy"}) == healthy]
            if not subset:
                continue
            paths = sorted(subset) if healthy else sample(subset,48)
            counts = Counter()
            for path in paths:
                answer = service.predict(path.read_bytes())
                tag = ("rice_healthy" if answer.crop=="Rice" and answer.condition=="Healthy"
                       else "other_class" if answer.accepted else answer.rejection_kind)
                counts[tag] += 1
                if healthy and tag=="rice_healthy" and first_demo is None:
                    first_demo = str(path.relative_to(ROOT))
            summary[name+("_healthy" if healthy else "_negative")] = dict(counts)
    summary["selected_heldout_demo"] = first_demo
    summary["scope"] = "All healthy field test images and a seeded sample of up to 48 negatives per source"
    summary["comparison_note"] = "These held-out splits were also inspected during previous experiments."
    summary["regression_examples"] = {}
    for name in ["healthy-corn.jpg","rice-blast.jpg","unfamiliar-apple-leaf.jpg"]:
        r=service.predict((ROOT/"demo_images"/name).read_bytes())
        summary["regression_examples"][name]=[r.crop,r.condition,r.rejection_kind]
    base.write_json(OUT/"service_check.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    base.setup_logging(OUT)
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Check an existing trained branch using its recorded test split")
    args = parser.parse_args()
    if args.verify_only:
        splits = {k:[ROOT/f for f in files] for k,files in read(OUT/"splits.json").items()}
    else:
        splits=groups()
        train(splits)
    verify_service(splits)

