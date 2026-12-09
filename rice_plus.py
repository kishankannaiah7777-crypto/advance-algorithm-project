"""Add an independent raw rice dataset to the experimental rice specialist.

All source images are duplicate-filtered against previous splits and the four
user-provided challenge images. The live general model is never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve, confusion_matrix

import field_adapt
import rice_full
import train as base

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts/rice_plus"
SOURCE = "Project-AgML/rice_disease_classification_bangladesh"
REVISION = "54d3e9039cdc74fd9b1200609d45414280cb6f81"
KNOWN = {"Healthy": "Rice_Healthy", "Rice Blast": "Rice_Blast", "Rice Tungro": "Rice_Tungro"}
OOD_CAL = {"Leaf Scald", "Insect"}
OOD_TEST = {"Rice Stripes", "Rice Leaffolder"}
EXCLUDED = {"Rice"}
HEALTHY_CHALLENGE = Path(r"C:\Users\LENOVO\AppData\Local\Temp\codex-clipboard-513f82af-95e5-47cd-9173-7dda1ba0af54.jpg")


def source_images():
    import pyarrow.parquet as pq
    root = base.DATA / "rice_bangladesh"
    shards = sorted((root / "raw").glob("*.parquet"))
    if len(shards) != 2:
        from huggingface_hub import snapshot_download
        snapshot_download(SOURCE, repo_type="dataset", revision=REVISION,
                          allow_patterns=["README.md", "raw/*.parquet"], local_dir=root, max_workers=2)
        shards = sorted((root / "raw").glob("*.parquet"))
    if len(shards) != 2:
        raise RuntimeError("Bangladesh raw source is incomplete; expected two Parquet shards.")
    result = defaultdict(list)
    for shard in shards:
        reader = pq.ParquetFile(shard)
        names = json.loads(reader.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
        if set(names) != set(KNOWN) | OOD_CAL | OOD_TEST | EXCLUDED:
            raise RuntimeError(f"Unexpected source labels: {names}")
        for batch in reader.iter_batches(batch_size=64):
            for row in batch.to_pylist():
                raw = names[row["label"]]
                if raw in EXCLUDED:
                    continue
                content = row["image"].get("bytes")
                if not content:
                    continue
                digest = hashlib.sha256(content).hexdigest()
                suffix = Path(row["image"].get("path") or "image.jpg").suffix.lower()
                if suffix not in base.IMAGE_SUFFIXES:
                    suffix = ".jpg"
                path = root / "images" / raw.replace(" ", "_") / (digest + suffix)
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    path.write_bytes(content)
                result[raw].append(base.Sample(path, KNOWN.get(raw, "unseen_" + raw), "rice_bangladesh"))
    expected = set(KNOWN) | OOD_CAL | OOD_TEST
    if set(result) != expected:
        raise RuntimeError(f"Missing Bangladesh labels: {expected-set(result)}")
    base.LOGGER.info("Bangladesh raw source counts: %s", {k: len(v) for k,v in result.items()})
    return result


def prior_splits():
    original, _ = field_adapt.original_splits()
    manifest = json.loads((ROOT / "artifacts/rice_specialist/split_manifest.json").read_text())
    field = {name: [base.Sample(ROOT / rel, rice_full.label_for((ROOT / rel).parent.name), "paddy_doctor")
                    for rel in paths] for name,paths in manifest.items()}
    return original, field


def prepare(original, field):
    raw = source_images()
    reference = [base.Sample(s.path, s.label, "reference") for group in [*original.values(), *field.values()] for s in group]
    reference += [base.Sample(path, "Rice_Blast", "reference") for path in field_adapt.CHALLENGE_FILES if path.is_file()]
    if HEALTHY_CHALLENGE.is_file():
        reference.append(base.Sample(HEALTHY_CHALLENGE, "Rice_Healthy", "reference"))
    ordered = [s for name in sorted(raw) for s in raw[name]]
    clean, report = base.deduplicate(ordered, reference)
    by_raw = defaultdict(list)
    for s in clean:
        by_raw[s.path.parent.name.replace("_", " ")].append(s)
    if set(by_raw) != set(KNOWN) | OOD_CAL | OOD_TEST:
        raise RuntimeError("Bangladesh source lost a required class after duplicate filtering.")
    rng = random.Random(base.SEED)
    known = {name: [] for name in ("train", "validation", "test")}
    for raw_label in sorted(KNOWN):
        group = sorted(by_raw[raw_label], key=lambda s: str(s.path))
        rng.shuffle(group)
        n = len(group)
        test_n, val_n = max(1,round(.15*n)), max(1,round(.15*n))
        known["test"] += group[:test_n]
        known["validation"] += group[test_n:test_n+val_n]
        known["train"] += group[test_n+val_n:]
    cal_ood = [s for name in sorted(OOD_CAL) for s in by_raw[name]]
    test_ood = [s for name in sorted(OOD_TEST) for s in by_raw[name]]
    base.LOGGER.info("Bangladesh splits %s; OOD calibration %d, OOD test %d; removed %d duplicate/unreadable",
        {k:len(v) for k,v in known.items()},len(cal_ood),len(test_ood),report["duplicate_or_unreadable"])
    base.write_json(OUT / "preflight.json", {"source":SOURCE,"revision":REVISION,
        "raw_counts":{k:len(v) for k,v in raw.items()},"split_counts":{k:dict(Counter(s.label for s in v)) for k,v in known.items()},
        "ood_calibration_classes":sorted(OOD_CAL),"ood_test_classes":sorted(OOD_TEST),
        "ood_calibration_count":len(cal_ood),"ood_test_count":len(test_ood),
        "removed_duplicates_or_unreadable":report["duplicate_or_unreadable"],
        "conflicts":report["conflicts"],"challenge_excluded":[str(p) for p in [*field_adapt.CHALLENGE_FILES,HEALTHY_CHALLENGE] if p.is_file()]})
    base.write_json(OUT / "split_manifest.json", {k:[str(s.path.relative_to(ROOT)) for s in v] for k,v in known.items()})
    return known,cal_ood,test_ood


def initialize(labels):
    model=base.build_model(len(labels),pretrained=False)
    model.load_state_dict(torch.load(ROOT / "artifacts/rice_specialist/model.pt",map_location="cpu",weights_only=True))
    return model


def train_model(model,labels,train_samples,validation,epochs):
    import copy
    from torch.amp import GradScaler,autocast
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=model.to(device)
    index={name:i for i,name in enumerate(labels)}
    signature=hashlib.sha256(json.dumps({"labels":labels,"train":sorted(str(s.path) for s in train_samples),
        "validation":sorted(str(s.path) for s in validation),"revision":REVISION},sort_keys=True).encode()).hexdigest()
    checkpoint_path=OUT/"latest_checkpoint.pt"
    checkpoint=torch.load(checkpoint_path,map_location="cpu",weights_only=False) if checkpoint_path.exists() else None
    if checkpoint and checkpoint["signature"]!=signature:
        raise RuntimeError("Rice-plus checkpoint does not match the source split.")
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
    start=checkpoint["epoch"]+1 if checkpoint else 0
    best=checkpoint["best"] if checkpoint else -1.0
    micro=checkpoint["micro"] if checkpoint else 8
    scaler=GradScaler("cuda",enabled=device.type=="cuda")
    if checkpoint: scaler.load_state_dict(checkpoint["scaler"])
    for epoch in range(start,epochs):
        for parameter in model.features.parameters():parameter.requires_grad=True
        while True:
            previous=copy.deepcopy(model.state_dict())
            optimizer=torch.optim.AdamW([{"params":model.features.parameters(),"lr":8e-6},
                {"params":model.classifier.parameters(),"lr":3e-5}],weight_decay=1e-4)
            try:
                model.train();loader=base.make_loader(train_samples,index,micro,train=True)
                accumulation=max(1,(8+micro-1)//micro)
                optimizer.zero_grad(set_to_none=True);started=time.perf_counter()
                for step,(images,targets) in enumerate(loader):
                    with autocast("cuda",enabled=device.type=="cuda"):
                        logits=model(images.to(device));loss=torch.nn.functional.cross_entropy(logits,targets.to(device))/accumulation
                    scaler.scale(loss).backward()
                    if (step+1)%accumulation==0 or step+1==len(loader):
                        scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
                    if (step+1)%100==0:base.LOGGER.info("Epoch %d: %d/%d batches",epoch+1,step+1,len(loader))
                break
            except torch.cuda.OutOfMemoryError:
                if micro<=1:raise
                model.load_state_dict(previous);torch.cuda.empty_cache();micro//=2
                base.LOGGER.warning("CUDA OOM; retrying with micro-batch %d",micro)
        accuracy,f1,_,_=base.evaluate_classifier(model,validation,index,device,micro)
        elapsed=time.perf_counter()-started
        base.LOGGER.info("Epoch %d/%d: %.1f min; mixed-source validation accuracy %.4f macro F1 %.4f",
                         epoch+1,epochs,elapsed/60,accuracy,f1)
        if epoch==0:base.LOGGER.info("Estimated remaining training %.1f min",elapsed*(epochs-1)/60)
        if f1>best:
            best=f1;base.save_checkpoint(OUT/"best_model.pt",model.cpu().state_dict());model.to(device)
        base.save_checkpoint(checkpoint_path,{"epoch":epoch,"model":model.cpu().state_dict(),
            "optimizer":optimizer.state_dict(),"scaler":scaler.state_dict(),"best":best,
            "micro":micro,"signature":signature});model.to(device)
    model.load_state_dict(torch.load(OUT/"best_model.pt",map_location=device,weights_only=True))
    return model.eval(),device,micro,index


def evaluate(model,device,batch,index,labels,original,field,extra,extra_cal,extra_test):
    supported=sorted(set(field_adapt.FIELD_LABELS.values()))
    ids=[index[s] for s in supported]
    old_known={k:[s for s in v if s.label in supported] for k,v in original.items()}
    known_train=[*old_known["train"],*[s for s in field["train"] if s.label in supported],*extra["train"]]
    known_val=[*old_known["validation"],*[s for s in field["validation"] if s.label in supported],*extra["validation"]]
    known_test=[*old_known["test"],*[s for s in field["test"] if s.label in supported],*extra["test"]]
    train_features,_,train_targets=base.extract_features(model,known_train,index,device,batch)
    means=np.stack([train_features[train_targets==i].mean(axis=0) for i in ids])
    targets_to_mean={value:position for position,value in enumerate(ids)}
    centered=train_features-np.stack([means[targets_to_mean[int(i)]] for i in train_targets])
    precision=1/(centered.var(axis=0)+.1*train_features.var(axis=0)+1e-4)
    np.savez_compressed(OUT/"ood_stats.npz",means=means,precision=precision)
    cifar_rev=json.loads((ROOT/"artifacts/full/source_manifest.json").read_text())["cifar10"]["revision"]
    cifar_cal,cifar_test=base.cifar_sets(cifar_rev,False)
    old_unsupported_val=[s for s in field["validation"] if s.label not in supported]
    old_unsupported_test=[s for s in field["test"] if s.label not in supported]
    other_val=[s for s in original["validation"] if s.label not in supported]
    other_test=[s for s in original["test"] if s.label not in supported]
    # Similar rice OOD examples receive meaningful weight during calibration.
    rng=random.Random(base.SEED)
    cal_groups=[old_unsupported_val,extra_cal,other_val,cifar_cal]
    balanced_cal=[s for group in cal_groups for s in rng.sample(group,min(400,len(group)))]
    downy_raw=[base.Sample(p,"unseen_downy_mildew","paddy_doctor")
        for p in sorted((base.DATA/"paddy_doctor/images/downy_mildew").glob("*"))
        if p.suffix.lower() in base.IMAGE_SUFFIXES]
    downy_reference=[base.Sample(s.path,s.label,"reference")
        for group in [*original.values(),*field.values(),*extra.values()] for s in group]
    downy_test,_=base.deduplicate(downy_raw,downy_reference)
    test_groups={"old_unsupported":old_unsupported_test,"bangladesh_unseen":extra_test,
                 "old_unseen_downy":downy_test,"other_crops":other_test,"cifar10":cifar_test}
    def extract(samples):return base.extract_features(model,samples,index,device,batch)
    vf,vl,_=extract(known_val);of,ol,_=extract(balanced_cal)
    ve,vd=base.score_components(vf,vl[:,ids],means,precision)
    oe,od=base.score_components(of,ol[:,ids],means,precision)
    calibration=base.calibrate_scores(ve,vd,oe,od,False)
    calibration.update({"supported_labels":supported,"supported_indices":ids,
        "ood_calibration_groups":{name:len(group) for name,group in zip(("paddy_unsupported","bangladesh_unseen","other_crops","cifar10"),cal_groups)}})
    base.write_json(OUT/"ood_calibration.json",calibration)
    tf,tl,truth=extract(known_test)
    test_ood=[s for group in test_groups.values() for s in group]
    xf,xl,_=extract(test_ood)
    prediction=tl.argmax(axis=1);ood_prediction=xl.argmax(axis=1)
    known_risk=base.risk_scores(tf,tl[:,ids],means,precision,calibration)
    ood_risk=base.risk_scores(xf,xl[:,ids],means,precision,calibration)
    known_accepted=np.isin(prediction,ids)&(known_risk<=calibration["threshold"])
    ood_accepted=np.isin(ood_prediction,ids)&(ood_risk<=calibration["threshold"])
    result={"experimental":True,"source":{"repo":SOURCE,"revision":REVISION},
        "known_test_count":len(known_test),"ood_test_count":len(test_ood),
        "accuracy":float(accuracy_score(truth,prediction)),
        "macro_f1":float(f1_score(truth,prediction,labels=ids,average="macro",zero_division=0)),
        "known_coverage":float(known_accepted.mean()),"ood_rejection":float((~ood_accepted).mean()),
        "auroc_energy_mahalanobis":float(roc_auc_score(np.r_[np.zeros(len(known_risk)),np.ones(len(ood_risk))],np.r_[known_risk,ood_risk])),
        "confusion_matrix":{"labels":supported,"values":confusion_matrix(truth,prediction,labels=ids).tolist()},
        "groups":{}}
    start=0
    for name,group in test_groups.items():
        stop=start+len(group)
        result["groups"][name]={"count":len(group),"rejection":float((~ood_accepted[start:stop]).mean())}
        start=stop
    boundaries=[("primary_rice",len(old_known["test"])),
                ("paddy_doctor_rice",len([s for s in field["test"] if s.label in supported])),
                ("bangladesh_rice",len(extra["test"]))]
    start=0
    for name,count in boundaries:
        stop=start+count
        result["groups"][name]={"count":count,
            "accuracy":float(accuracy_score(truth[start:stop],prediction[start:stop])),
            "coverage":float(known_accepted[start:stop].mean())}
        start=stop
    base.write_json(OUT/"evaluation.json",result)
    return result,calibration,means,precision


def challenge_check(model,index,labels,calibration,means,precision):
    from PIL import Image,ImageOps
    from torchvision import transforms
    pre=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize(base.MEAN,base.STD)])
    paths=[HEALTHY_CHALLENGE,*field_adapt.CHALLENGE_FILES]
    answers=[]
    model=model.cpu().eval()
    for path in paths:
        if not path.is_file():continue
        with Image.open(path) as raw:x=pre(ImageOps.exif_transpose(raw).convert("RGB")).unsqueeze(0)
        with torch.inference_mode():f=model.avgpool(model.features(x)).flatten(1);z=model.classifier(f)
        probabilities=torch.softmax(z,1)[0]
        top=int(probabilities.argmax())
        ids=calibration["supported_indices"]
        risk=float(base.risk_scores(f.numpy(),z[:,ids].numpy(),means,precision,calibration)[0])
        answers.append({"file":path.name,"predicted":labels[top],"confidence":float(probabilities[top]),
            "accepted":bool(top in ids and risk<=calibration["threshold"]),
            "risk":risk,"threshold":calibration["threshold"]})
    base.write_json(OUT/"challenge_results.json",answers)
    base.LOGGER.info("Challenge results: %s",answers)


def main():
    parser=argparse.ArgumentParser(description="Add raw Bangladesh rice images to the experimental model")
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--epochs",type=int,default=4)
    args=parser.parse_args()
    if args.epochs<1:parser.error("--epochs must be positive")
    base.setup_logging(OUT)
    random.seed(base.SEED);np.random.seed(base.SEED);torch.manual_seed(base.SEED)
    original,field=prior_splits()
    extra,extra_cal,extra_test=prepare(original,field)
    if args.prepare_only:return
    labels=[row["label"] for row in json.loads((ROOT/"artifacts/rice_specialist/class_map.json").read_text())]
    supported=sorted(set(field_adapt.FIELD_LABELS.values()))
    rng=random.Random(base.SEED)
    train=[]
    for label in labels:
        group=[s for s in field["train"] if s.label==label]
        train+=rng.sample(group,min(len(group),600 if label in {"Rice_Blast","Rice_Healthy"} else 350))
    for label in supported:
        group=[s for s in original["train"] if s.label==label]
        train+=rng.sample(group,min(len(group),100))
    for label in sorted(KNOWN.values()):
        group=[s for s in extra["train"] if s.label==label]
        train+=rng.sample(group,min(len(group),500))
    rng.shuffle(train)
    validation=[s for s in [*field["validation"],*extra["validation"]] if s.label in labels]
    base.LOGGER.info("Rice-plus train %d: %s",len(train),dict(Counter(s.label for s in train)))
    model,device,batch,index=train_model(initialize(labels),labels,train,validation,args.epochs)
    result,calibration,means,precision=evaluate(model,device,batch,index,labels,original,field,extra,extra_cal,extra_test)
    torch.save(model.cpu().state_dict(),OUT/"model.pt")
    base.write_json(OUT/"class_map.json",json.loads((ROOT/"artifacts/rice_specialist/class_map.json").read_text()))
    base.write_json(OUT/"preprocess.json",json.loads((ROOT/"artifacts/rice_specialist/preprocess.json").read_text()))
    base.write_json(OUT/"source_manifest.json",{"paddy_doctor":{"repo":field_adapt.SOURCE_ID,"revision":field_adapt.SOURCE_REVISION},
        "bangladesh_raw":{"repo":SOURCE,"revision":REVISION}})
    challenge_check(model,index,labels,calibration,means,precision)
    base.LOGGER.info("Rice-plus evaluation: %s",result)


if __name__=="__main__":main()
