"""Recalculate cell-balanced errors from the saved test predictions.

The first-RPT sensitivity analysis changes scoring only; trained models,
reference curves and predictions are unchanged. All SoH values are fractions.
"""
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "validation"
RESULTS = ROOT / "results"

def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def key(r):
    return (r["dataset"], r["held_cell"], int(r["fold"]), int(r["seed"]), r["arm"], r["backend"])

def score(rows, field, exclude=False):
    errors = [float(r[field]) - float(r["soh_true"]) for r in rows
              if not exclude or int(r["rpt"]) != 0]
    return math.sqrt(mean(e*e for e in errors)), mean(abs(e) for e in errors)

def by_cell(rows, field):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["held_cell"])].append(r[field])
    return {k: mean(v) for k, v in groups.items()}

def balanced(rows, field):
    return mean(by_cell(rows, field).values())

def check(name, actual, expected, tol=0.0):
    checks.append(dict(check=name, calculated=actual, expected=expected,
                       tolerance=tol, status="PASS" if abs(actual-expected)<=tol+1e-12 else "MISMATCH"))

checks = []
predictions = read_csv(RESULTS / "predictions/predictions.csv")
# Check consistency of recorded targets across runs, not against a raw dataset.
truth = {}
for r in predictions:
    truth.setdefault((r["dataset"], r["held_cell"], int(r["rpt"])), float(r["soh_true"]))
check("Unique records in prediction results", len(truth), 865)
check("First RPT records", sum(k[2] == 0 for k in truth), 18)
check("Remaining prediction record identities", sum(k[2] != 0 for k in truth), 847)
groups = defaultdict(list)
for r in predictions:
    groups[(r["experiment"], *key(r))].append(r)
check("Saved prediction files", len(groups), 841)
check("Saved prediction rows", len(predictions), 41445)
check("Prediction identities unique", len({(r["experiment"],*key(r),int(r["rpt"])) for r in predictions}), len(predictions))
check("Prediction rows consistent with saved SoH targets", sum((r["dataset"],r["held_cell"],int(r["rpt"])) in truth and
      abs(float(r["soh_true"])-truth[(r["dataset"],r["held_cell"],int(r["rpt"]))]) < 1e-8 for r in predictions), len(predictions))

m29 = {key(r): r for r in read_csv(RESULTS / "E29E2_Followup/metrics_all.csv")}
selected = {key(r) for r in read_csv(RESULTS / "E29E2_Followup/selected_metrics.csv")}
fixed = {k for k in m29 if k[4] in ("IC","A") and k[5] in ("ANN","SNN")}
m33 = {key(dict(r,backend="AKIDA1")): r for r in read_csv(RESULTS / "E33D_Akida1_Native_Validation_v1_cpu_full/held_cell_results.csv")}
check("E29E2 runs recovered", sum(k[0] == "E29E2" for k in groups), len(fixed|selected))
check("E33D runs recovered", sum(k[0] == "E33D" for k in groups), len(m33))
check("E29E2 run identity coverage", sum(("E29E2",*k) in groups for k in fixed|selected), len(fixed|selected))
check("E33D run identity coverage", sum(("E33D",*k) in groups for k in m33), len(m33))
runs = []
for (experiment, *k), rows in sorted(groups.items()):
    k = tuple(k)
    ds, cell, fold, seed, arm, backend = k
    expected = (m29 if experiment == "E29E2" else m33)[k]
    field = "soh_pred" if backend in ("ANN","SNN") else "akida_soh"
    rmse, mae = score(rows, field)
    excluded_rmse, excluded_mae = score(rows, field, exclude=True)
    expected_rpts = {rpt for (d,c,rpt) in truth if d == ds and c == cell}
    check(f"{experiment}/{ds}/{fold}/{seed}/{arm}/{backend} full RPT coverage",
          len({int(r["rpt"]) for r in rows} & expected_rpts), len(expected_rpts))
    check(f"{experiment}/{ds}/{fold}/{seed}/{arm}/{backend} saved RMSE", rmse, float(expected["rmse"]), 1e-7)
    check(f"{experiment}/{ds}/{fold}/{seed}/{arm}/{backend} saved MAE", mae, float(expected["mae"]), 1e-7)
    runs.append(dict(experiment=experiment,dataset=ds,held_cell=cell,fold=fold,seed=seed,arm=arm,backend=backend,
                     validation_selected=int(k in selected),n=len(rows),n_excluded=len(rows)-1,
                     rmse_pp=100*rmse,mae_pp=100*mae,rmse_without_first_pp=100*excluded_rmse,mae_without_first_pp=100*excluded_mae))

write_csv(OUT / "prediction_run_metrics.csv", runs)
# Table 3A: validation-selected software/virtual models, fixed Akida 1.0 designs.
summary = []
for ds, all_targets, excluded_targets in [
    ("D1",(.644,.743,1.397,1.487,1.193,1.374),(.647,.762,1.242,1.387,1.082,1.375)),
    ("D2",(.578,.594,1.049,.920,.911,1.230),(.581,.598,1.045,.910,.912,1.227)),
    ("D3",(.308,.330,.416,.370,.443,.908),(.308,.331,.403,.362,.442,.909))]:
    for label, full, excl in zip(("ANN","SNN","PTQ","QAT","FLAT","GAP"), all_targets, excluded_targets):
        rs = [r for r in runs if r["dataset"] == ds and
              ((r["experiment"]=="E29E2" and r["backend"]==label and r["validation_selected"]) if label not in ("FLAT","GAP")
               else r["experiment"]=="E33D" and r["arm"] == "v1_qml_"+label.lower()+"_QAT")]
        avg, avg_excl = balanced(rs,"rmse_pp"), balanced(rs,"rmse_without_first_pp")
        check(f"Table 3A {ds} {label} all RPT", avg,full,.00051)
        check(f"Table 3A {ds} {label} first RPT excluded",avg_excl,excl,.00051)
        summary.append(dict(panel="A",dataset=ds,model=label,arm="selected" if label not in ("FLAT","GAP") else "fixed",
                            rmse_pp=avg,rmse_without_first_pp=avg_excl,cell_sd_pp=stdev(by_cell(rs,"rmse_pp").values())))
# Table 3B: paired IC-only and IC-plus-reference comparison, including excluded scoring.
reference_gains = []
cell_results = []
for ds, fulls, excls, gains, ex_gains in [
    ("D1", (1.047,1.229,.590,.632),(1.028,1.203,.590,.636),(43.7,48.5),(42.6,47.2)),
    ("D2", (.797,.846,.541,.589),(.799,.848,.544,.592),(32.1,30.4),(32.0,30.2)),
    ("D3", (.919,.892,.427,.440),(.914,.887,.428,.441),(53.5,50.7),(53.2,50.3))]:
    for i, model in enumerate(("ANN","SNN")):
        arms = {arm: [r for r in runs if r["experiment"]=="E29E2" and r["dataset"]==ds and r["backend"]==model and r["arm"]==arm]
                for arm in ("IC","A")}
        for j, arm in enumerate(("IC","A")):
            r = arms[arm]
            a, b = balanced(r,"rmse_pp"),balanced(r,"rmse_without_first_pp")
            check(f"Table 3B {ds} {model} {arm} all RPT",a,fulls[i+2*j],.00051)
            check(f"Table 3B {ds} {model} {arm} first RPT excluded",b,excls[i+2*j],.00051)
            summary.append(dict(panel="B",dataset=ds,model=model,arm=arm,rmse_pp=a,rmse_without_first_pp=b,cell_sd_pp=stdev(by_cell(r,"rmse_pp").values())))
        pair = {}
        for field, target, name in [("rmse_pp",gains[i],"all"),("rmse_without_first_pp",ex_gains[i],"exclude_first")]:
            a, b = (by_cell(arms[arm],field) for arm in ("IC","A"))
            reduction = 100*(1-mean(b.values())/mean(a.values()))
            check(f"Table 3B {ds} {model} {name} gain (%)",reduction,target,.051)
            improved = sum(b[k]<a[k] for k in a)
            check(f"{ds} {model} {name} cells improved",improved,len(a))
            pair[name] = reduction
            for (_,cell),v in a.items():
                cell_results.append(dict(dataset=ds,held_cell=cell,model=model,scoring=name,ic_rmse_pp=v,ref_rmse_pp=b[(ds,cell)]))
        reference_gains.append(dict(dataset=ds,model=model,reduction_all_pct=pair["all"],reduction_excluding_first_pct=pair["exclude_first"]))
write_csv(OUT / "first_rpt_summary.csv",summary)
write_csv(OUT / "reference_gains.csv",reference_gains)
write_csv(OUT / "reference_by_cell.csv",cell_results)
# Physical E33D is separately sourced from the hardware logs; do not call virtual CSVs physical samples.
reports = {}
physical = ROOT / "hardware/recovered/E33D_physical"
for p in physical.glob("*.report.json"):
    m = re.fullmatch(r"(D[123])_outer(\d+)_seed(\d+)_(flat|gap)\.report\.json",p.name)
    if not m: continue
    r=json.loads(p.read_text())
    reports[(m[1],int(m[2]),int(m[3]),r["arm"])] = r
check("Physical AKD1000 model reports",len(reports),180)
check("Physical chip flag",sum(r["physical_chip_used"] for r in reports.values()),180)
check("Physical first integer exact",sum(r["integer_exact"] for r in reports.values()),174)
check("FLAT first discrepancies",sum(not r["integer_exact"] and "_flat_" in r["arm"] for r in reports.values()),6)
check("Physical/virtual parity after warm-up",sum(r["physical_virtual_parity_max"]==0 for r in reports.values()),180)
check("Held-cell physical predictions",sum(r["n"] for r in reports.values()),8650)
physical_summary=[]
for (ds,cell,fold,seed,arm,_),m in sorted(m33.items()):
    r=reports[(ds,fold,seed,arm)]
    check(f"Physical {ds}/{fold}/{seed}/{arm} RMSE",r["rmse"],float(m["rmse"]))
    check(f"Physical {ds}/{fold}/{seed}/{arm} MAE",r["mae"],float(m["mae"]))
    physical_summary.append(dict(dataset=ds,held_cell=cell,fold=fold,seed=seed,arm=arm,n=r["n"],
                                 first_integer_exact=r["integer_exact"],parity_max=r["physical_virtual_parity_max"],
                                 rmse_pp=100*r["rmse"],mae_pp=100*r["mae"],inference_median_ms=r["inference_only_median_ms"],
                                 inference_p95_ms=r["inference_only_p95_ms"]))
write_csv(OUT / "physical_model_summary.csv",physical_summary)
follow = [json.loads(l) for l in (ROOT/"hardware/recovered/E33D_flat_followup/verify.jsonl").read_text().splitlines() if l.strip()]
check("Targeted follow-up checks",len(follow),120)
check("Follow-up model count",len({r["k"] for r in follow}),6)
check("Follow-up exact integer + decoded output",sum(r["batch"]==0 and r["single"]==0 and r["delta"]==0 for r in follow),120)
check("Early rail trace files",len(list((ROOT/"hardware/recovered/E33D_rail_measurements/rails01").glob("*.adc"))),180)
write_csv(OUT/"prediction_checks.csv",checks)
failed=[r for r in checks if r["status"]!="PASS"]
print(f"{len(checks)-len(failed)}/{len(checks)} checks passed")
for r in failed[:20]: print(r)
raise SystemExit(bool(failed))
