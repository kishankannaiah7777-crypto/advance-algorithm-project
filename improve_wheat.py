"""Fit a wheat candidate on additional labeled wheat images and screen it against unfamiliar crops."""
from collections import Counter
import hashlib
import os
import random

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import improve_conditions as domain
from backend.app.inference import ModelInferenceService
from pathlib import Path

TARGETS = ["Wheat_Healthy", "Wheat_stripe_rust"]


def vectors(service, rows):
    return domain.extract(service,[(r[0],"train",r[2],r[3]) for r in rows],"train")[0]


def main():
    from train import save_checkpoint
    os.environ["MODEL_DEVICE"]="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(3)
    service=ModelInferenceService(domain.LIVE)
    reference=domain.read(domain.OUT/"split_manifest.json")
    bcdd=domain.read(domain.OUT/"bcdd_manifest.json")
    negatives=domain.read(domain.OUT/"recovery_ood_manifest.json")
    # Loose smut supplies a final novel wheat condition. Its training and validation files are unused.
    train=[r for r in bcdd if r[1]=="train" and r[3]!="unfamiliar_loose_smut"]
    rng=random.Random(1204)
    for label in sorted({r[3] for r in reference}):
        paths=[r for r in reference if r[1]=="train" and r[3]==label]
        train.extend(rng.sample(paths,min(len(paths),180 if label.startswith("Wheat") else 45)))
    def target(row): return TARGETS.index(row[3])+1 if row[3] in TARGETS else 0
    x=vectors(service,train)
    with threadpool_limits(limits=3):
        clf=LogisticRegression(C=8,max_iter=400,class_weight="balanced").fit(x,[target(r) for r in train])
    report={"training_count":len(train),"classes":TARGETS, "parts":{}}
    for split in ("validation","test"):
        rows=[r for r in reference+negatives+bcdd if r[1]==split and (split=="test" or r[3]!="unfamiliar_loose_smut")]
        prob=clf.predict_proba(vectors(service,rows))
        best=prob.argmax(axis=1)
        if split=="validation":
            cutoffs=[]
            for i in (1,2):
                wrong=[prob[j,i] for j,r in enumerate(rows) if best[j]==i and target(r)!=i]
                threshold=max([.95]+[p+.01 for p in wrong])
                correct=sum(r[2]=="bcdd" and target(r)==i and best[j]==i and prob[j,i]>=threshold for j,r in enumerate(rows))
                cutoffs.append(threshold if correct>=3 else 2.)
            report["probability_thresholds"]=cutoffs
        changes=[]
        matched=Counter()
        for j,row in enumerate(rows):
            i=best[j]
            if i==0 or prob[j,i]<cutoffs[i-1]: continue
            answer=service.predict(Path(row[0]).read_bytes())
            # Never supersede an explicit subject/grain/overlapping-healthy refusal.
            if answer.energy_score is None: continue
            pred=TARGETS[i-1]
            previous=next((c["label"] for c in service.class_map if c["crop"]==answer.crop and c["condition"]==answer.condition),None)
            if previous==pred: continue
            matched[row[2]]+=1
            changes.append(dict(path=row[0],source=row[2],truth=row[3],old=previous,new=pred))
        report["parts"][split]=dict(samples=dict(Counter(r[2] for r in rows)),changes=changes)
        print(split, "changed",matched,"correct",sum(r["truth"]==r["new"] for r in changes),flush=True)
    test=report["parts"]["test"]["changes"]
    report["release"]=(sum(r["truth"]==r["new"] and r["source"]=="bcdd" for r in test)>=4
                       and all(r["truth"]==r["new"] for r in test))
    domain.write("wheat_evaluation.json",report)
    save_checkpoint(domain.OUT/"wheat_head.pt",{"labels":TARGETS,"weights":torch.tensor(clf.coef_,dtype=torch.float32),
        "bias":torch.tensor(clf.intercept_,dtype=torch.float32),"cutoffs":torch.tensor(cutoffs,dtype=torch.float32),
        "condition_sha256":hashlib.sha256((domain.LIVE/"condition_head.pt").read_bytes()).hexdigest()})
    print("Release wheat:",report["release"],flush=True)


if __name__=="__main__": main()
