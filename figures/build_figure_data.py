"""Export plotting data from saved results and the independent scoring outputs."""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent

def table(path):
    with (ROOT / path).open(newline="") as f:
        return list(csv.DictReader(f))

def number(row, columns):
    return {k: float(v) if k in columns else v for k,v in row.items()}

def runs(path):
    return [json.loads(p.read_text()) for p in sorted((ROOT/path).rglob("result.json"))]

def label(r):
    if "ANN" in r["model"]: return "ANN"
    if "SNN" in r["model"]: return "LIF-SNN"
    return ("FLAT" if "flat" in r["model"] else "GAP") + (" AKD1000" if r["mode"]=="chip" else " CPU")

main=runs("hardware/02_CPU_Esdegerlik_2026-12-07/rpi_check/main")
groups=defaultdict(list)
for r in main:
    groups[(re.search("D[123]",r["model"]).group(),label(r))].append(r)
saturation=[dict(dataset=d,model=m,n=len(rs),active_w=mean(r["active_w"] for r in rs),
                 idle_w=mean(r["idle_w"] for r in rs),total_mj=mean(r["total_mj"] for r in rs),
                 incremental_mj=mean(r["extra_mj"] for r in rs),median_ms=mean(r["p50_ms"] for r in rs),
                 throughput=mean(r["rate"] for r in rs),rmse_pp=100*mean(r["rmse"] for r in rs))
            for (d,m),rs in sorted(groups.items())]
startup=json.loads((ROOT/"hardware/06_Baslangic_2026-12-09/sonuclar.json").read_text())
groups=defaultdict(list)
for r in startup:
    groups[(r["phase"],"FLAT" if "flat" in r["k"] else "GAP")].append(r)
phase={"A":"Model reload","B":"Application restart","C":"System reboot","D":"Power interruption"}
startup_rates=[dict(phase=phase[p],model=m,n=len(rs),
                      first_mismatches=sum(r["first"]["raw_diff"]!=0 or abs(r["first"]["err"])>1e-5 for r in rs),
                      second_mismatches=sum(r["second"]["raw_diff"]!=0 or abs(r["second"]["err"])>1e-5 for r in rs))
               for (p,m),rs in sorted(groups.items())]
manifest={
    "schema_version":1,
    "source_notes":"Numerical source data for independent verification plots; not the legacy figure orchestration format.",
    "reference_by_cell": [number(r,{"ic_rmse_pp","ref_rmse_pp"}) for r in table("validation/reference_by_cell.csv")],
    "reference_gains": [number(r,{"reduction_all_pct","reduction_excluding_first_pct"}) for r in table("validation/reference_gains.csv")],
    "first_rpt_summary": [number(r,{"rmse_pp","rmse_without_first_pp","cell_sd_pp"}) for r in table("validation/first_rpt_summary.csv")],
    "physical_models": [number(r,{"fold","seed","n","parity_max","rmse_pp","mae_pp","inference_median_ms","inference_p95_ms"}) for r in table("validation/physical_model_summary.csv")],
    "energy_changes": [number(r,{"active_power_change_pct","throughput_change_pct","total_energy_change_pct","incremental_energy_change_pct"}) for r in table("validation/energy_changes.csv")],
    "saturation_summary": saturation,
    "startup_rates": startup_rates,
    "board_sessions": [dict(configuration=c,model=label(r),repeat=r["repeat"],idle_w=r["idle_w"],active_w=r["active_w"],
                            total_mj=r["total_mj"],extra_mj=r["extra_mj"])
                       for c in ("Bagli","Sokulu") for r in runs("hardware/D1_board_sessions/"+c)],
    "periodic_windows": json.loads((ROOT/"hardware/10_D1_10Hz_2026-12-11/windows.json").read_text()),
    "e2e":json.loads((ROOT/"hardware/04_E2E_2026-12-09/summary.json").read_text()),
}
(HERE/"figure_data_manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
print("Wrote figure_data_manifest.json")
