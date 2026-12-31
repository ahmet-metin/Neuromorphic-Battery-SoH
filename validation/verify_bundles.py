"""Verify retained model files against their original bundle and physical report hashes."""
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
reports = ROOT / "hardware/recovered/E33D_physical"
with (ROOT/"results/predictions/predictions.csv").open(newline="") as f:
    predictions = defaultdict(list)
    for r in csv.DictReader(f):
        if r["experiment"] == "E33D":
            predictions[(r["dataset"],int(r["fold"]),int(r["seed"]),r["arm"])].append(r)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

rows = []
for p in sorted((ROOT/"hardware/model_bundles").glob("*/*/*/bundle.json")):
    root = p.parent
    m = json.loads(p.read_text())
    ds, fold_seed, arm = root.relative_to(ROOT/"hardware/model_bundles").parts
    fold, seed = map(int,re.fullmatch(r"outer(\d+)_seed(\d+)",fold_seed).groups())
    tag = arm.split("_")[2]
    report = json.loads((reports/f"{ds}_{fold_seed}_{tag}.report.json").read_text())
    # Original manifest records the hash of the omitted battery input vectors.
    retained = {name:value for name,value in m["files"].items() if name != "hardware_vectors.npz"}
    hash_matches = all((root/name).is_file() and sha(root/name)==value for name,value in retained.items())
    model_matches = sha(root/"model_akida.fbz") == report["model_sha256"]
    saved = predictions[(ds,fold,seed,arm)]
    count_matches = len(saved) == report["n"]
    vector = root/"hardware_vectors.npz"
    vectors_status = "not distributed" if not vector.exists() else ("hash matches" if sha(vector)==m["files"][vector.name] else "hash mismatch")
    ok = hash_matches and model_matches and count_matches and vectors_status != "hash mismatch"
    rows.append(dict(dataset=ds,fold=fold,seed=seed,architecture=tag,records=len(saved),
                     retained_bundle_hashes_match=hash_matches,physical_model_sha_match=model_matches,
                     prediction_count_matches=count_matches,vectors_status=vectors_status,
                     status="PASS" if ok else "MISMATCH"))
with (ROOT/"validation/bundle_checks.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
passed=sum(r["status"]=="PASS" for r in rows)
print(f"{passed}/{len(rows)} model bundles passed; input vectors are not distributed.")
if passed!=180 or len(rows)!=180: raise SystemExit(1)
