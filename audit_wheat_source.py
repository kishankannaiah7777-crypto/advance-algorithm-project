"""Audit the published BCDD wheat partitions against all images used by the existing encoders."""
import hashlib
import io
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
import improve_conditions as domain

ROOT=Path("data/bcdd")
LABELS={"Wheat Healthy":"Wheat_Healthy", "Wheat Yellow rust":"Wheat_stripe_rust",
        "Wheat Brown rust":"unfamiliar_brown_rust", "Wheat Loose Smut":"unfamiliar_loose_smut"}
REVISION="101305a41cf6a03d28a3c5bde0ecd6d919563ad0"


def prepare():
    archive=ROOT/"BCDD.zip"
    rows=[]
    with zipfile.ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            parts=name.split("/")
            if len(parts)!=4 or parts[2] not in LABELS or not parts[-1].lower().endswith((".jpg",".jpeg",".png")): continue
            part={"train":"train","test":"test","val":"validation"}[parts[1]]
            raw=z.read(name)
            with Image.open(io.BytesIO(raw)) as im: im.verify()
            p=ROOT/"wheat"/(hashlib.sha256(raw).hexdigest()+".jpg")
            p.parent.mkdir(parents=True, exist_ok=True)
            if not p.exists(): p.write_bytes(raw)
            rows.append((str(p),part,"bcdd",LABELS[parts[2]]))
    manifests=["artifacts/full/split_manifest.json","artifacts/healthy_paddy/fit_splits.json",
               "artifacts/field_candidate/field_split_manifest.json","artifacts/rice_plus/split_manifest.json",
               "artifacts/rice_specialist/split_manifest.json"]
    references={p for f in manifests for v in domain.read(f).values() for p in v}
    references.update(r[0] for r in domain.read("artifacts/panicle/split_manifest.json"))
    references.update(r[0] for r in domain.read(domain.OUT/"split_manifest.json"))
    # Keep a source-level holdout. Quarantine duplicate groups crossing partitions or labels.
    with ThreadPoolExecutor(max_workers=4) as pool:
        ref=np.asarray(list(pool.map(domain.fingerprint,sorted(references))),dtype=np.uint64).ravel()
    def orientations(p):
        import imagehash
        with Image.open(p) as im:
            gray=im.convert("L")
            return [int(str(imagehash.phash(gray)),16)]+[int(str(imagehash.phash(gray.transpose(op))),16) for op in Image.Transpose]
    all_paths=sorted({r[0] for r in rows})
    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes=dict(zip(all_paths,pool.map(orientations,all_paths)))
    same=defaultdict(set)
    for p,part,_,label in rows: same[p].add((part,label))
    h=np.array([hashes[p][0] for p in all_paths],dtype=np.uint64)
    parents=list(range(len(h)))
    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]; i=parents[i]
        return i
    overlaps=set()
    for i,p in enumerate(all_paths):
        for v in hashes[p]:
            if np.any(np.bitwise_count(ref ^ np.uint64(v))<=6): overlaps.add(p)
            for j in np.flatnonzero(np.bitwise_count(h[:i] ^ np.uint64(v))<=6):
                parents[root(int(j))]=root(i)
    families=defaultdict(list)
    for i,p in enumerate(all_paths): families[root(i)].append(p)
    clean=[]
    for group in families.values():
        splits=set.union(*(same[p] for p in group))
        if len(splits)!=1 or overlaps.intersection(group): continue
        part,label=splits.pop()
        clean.append([group[0],part,"bcdd",label])
    domain.write("bcdd_manifest.json",clean)
    domain.write("bcdd_source.json",{"repository":"musfiqurtuhin/BCDD","revision":REVISION,"license":"CC-BY-SA-4.0",
                 "archive_sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),"raw_images":len(rows),
                 "reference_images":len(references),"retained":len(clean),"counts":dict(Counter(r[1]+"/"+r[3] for r in clean))})
    print("BCDD after overlap filtering:",Counter((r[1],r[3]) for r in clean),flush=True)


if __name__=="__main__": prepare()
