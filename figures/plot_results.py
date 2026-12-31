"""Independent verification plots, generated from the numerical manifest."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PLOT = HERE / "plots"
PLOT.mkdir(exist_ok=True)
d = json.loads((HERE/"figure_data_manifest.json").read_text())
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "figure.dpi":150,"savefig.bbox":"tight","axes.grid":True,"axes.axisbelow":True,
                     "grid.alpha":0.25,"pdf.fonttype":42})

def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(PLOT/f"{name}.{ext}",dpi=300)
    plt.close(fig)

r=d["reference_gains"]
fig,ax=plt.subplots(figsize=(7,3))
x=list(range(len(r)))
ax.bar([i-.19 for i in x],[v["reduction_all_pct"] for v in r],width=.38,label="All RPTs",color="#235d83")
ax.bar([i+.19 for i in x],[v["reduction_excluding_first_pct"] for v in r],width=.38,label="First RPT excluded",color="#a8c4d7",edgecolor="#235d83")
ax.set_xticks(x,[v["dataset"]+"\n"+("LIF-SNN" if v["model"]=="SNN" else v["model"]) for v in r])
ax.set_ylabel("RMSE reduction (%)");ax.legend(frameon=False,ncol=2,loc="lower center",bbox_to_anchor=(.5,1.02))
save(fig,"reference_sensitivity")

r=d["energy_changes"]
fig,ax=plt.subplots(figsize=(7.6,3.7))
x=list(range(len(r)))
for off,field,label,color in [(-.25,"active_power_change_pct","Active power","#235d83"),(0,"throughput_change_pct","Throughput","#7e9fac"),(.25,"total_energy_change_pct","Energy per prediction","#c96820")]:
    ax.bar([i+off for i in x],[v[field] for v in r],width=.23,label=label,color=color)
ax.axhline(0,color="#222",lw=.8)
ax.set_xticks(x,[v["dataset"]+"\n"+v["architecture"] for v in r])
ax.set_ylabel("AKD1000 relative to CPU (%)")
ax.legend(frameon=False,ncol=3,loc="lower center",bbox_to_anchor=(.5,1.02))
save(fig,"energy_power_throughput")

r=d["startup_rates"];phases=list(dict.fromkeys(v["phase"] for v in r));x=list(range(len(phases)))
fig,ax=plt.subplots(figsize=(7,3))
for i,(m,c) in enumerate((("FLAT","#c96820"),("GAP","#235d83"))):
    values=[next(v for v in r if v["model"]==m and v["phase"]==p) for p in phases]
    pos=[j+(.36*i-.18) for j in x]
    bars=ax.bar(pos,[100*v["first_mismatches"]/v["n"] for v in values],width=.32,label=m,color=c)
    ax.bar_label(bars,labels=[f'{v["first_mismatches"]}/{v["n"]}' for v in values],padding=2,fontsize=8)
ax.set_xticks(x,["Model\nreload","Application\nrestart","System\nreboot","Power\ninterruption"])
ax.set_ylabel("First-prediction mismatch (%)")
ax.set_ylim(0,43);ax.legend(frameon=False)
save(fig,"startup")
