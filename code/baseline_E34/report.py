"""Cell-balanced comparison, never pool duplicated seed or incomplete cells as independent data."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
P=Path(sys.argv[1]);ROOT=Path(__file__).resolve().parent
N={'D1':5,'D2':8,'D3':5}
try:d=pd.read_csv(P/'summary.csv')
except (FileNotFoundError,pd.errors.EmptyDataError):d=pd.DataFrame()
if len(d):
 d['model_KiB']=d.model_bytes/1024
 extra=d[d.is_inner_selected_K==True].copy();extra['model']='Inner-selected-K';d=pd.concat([d,extra],ignore_index=True)
 d.to_csv(P/'per_cell_with_selected_K.csv',index=False)
 metrics=['rmse_pp','mae_pp','model_KiB','update_p50_ms','update_p95_ms','sequence_wall_ms_per_record','process_cpu_ms_per_record','rss_after_replay_bytes','process_peak_rss_bytes','package_energy_mJ_per_record','package_incremental_mJ_per_record']
 for m in metrics:
  if m not in d:d[m]=np.nan
  d[m]=pd.to_numeric(d[m],errors='coerce')
 rows=[]
 for (ds,model),g in d.groupby(['dataset','model']):
  r=dict(dataset=ds,model=model,n_cells=g.cell.nunique(),expected_cells=N[ds],complete=g.cell.nunique()==N[ds]);assert len(g)==g.cell.nunique()
  for m in metrics:r[m+'_mean']=g[m].mean();r[m+'_sd']=g[m].std();r[m+'_n']=g[m].notna().sum()
  rows.append(r)
 agg=pd.DataFrame(rows);agg.to_csv(P/'cell_balanced_summary.csv',index=False)
 # Only complete, same-cell aggregate sets for publication-oriented Pareto.
 pareto=[]
 for ds,g in agg[agg.complete].groupby('dataset'):
  for metric in ('model_KiB','update_p50_ms','package_energy_mJ_per_record'):
   h=g[(g[metric+'_n']==N[ds])&(g.rmse_pp_n==N[ds])].copy();x=metric+'_mean';y='rmse_pp_mean'
   for _,r in h.iterrows():
    dom=h[(h[x]<=r[x])&(h[y]<=r[y])&((h[x]<r[x])|(h[y]<r[y]))];pareto.append(dict(dataset=ds,model=r.model,metric=metric,value=r[x],rmse_pp=r[y],pareto=dom.empty,dominated_by=';'.join(dom.model)))
   if len(h):
    try:
     import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
     fig,ax=plt.subplots(figsize=(9,5));ax.scatter(h[x],h[y]);
     for _,r in h.iterrows():ax.annotate(r.model,(r[x],r[y]),xytext=(4,4),textcoords='offset points',fontsize=8)
     if (h[x]>0).all():ax.set_xscale('log')
     ax.set(xlabel=metric,ylabel='Cell-mean RMSE (pp)',title=f'{ds}: complete held-cell coverage, fresh seed-0 / classical');ax.grid(alpha=.2);fig.tight_layout();fig.savefig(P/f'{ds}_{metric}.png',dpi=180);plt.close(fig)
    except Exception as e:print('Plot failed',e)
 pd.DataFrame(pareto,columns=['dataset','model','metric','value','rmse_pp','pareto','dominated_by']).to_csv(P/'pareto_complete.csv',index=False)
# Historical accuracy not same-session measurements; cell-mean across 5 seeds.
a=pd.read_csv(ROOT/'inputs/E29E2_metrics_all.csv');a=a[(a.selected==True)&a.backend.isin(['ANN','SNN'])].copy();a['model']=a.backend.replace({'SNN':'LIF-SNN'});n=pd.read_csv(ROOT/'inputs/E33D_held_cell_results.csv');n['model']=n.arm.map({'v1_qml_flat_QAT':'FLAT-SDK','v1_qml_gap_QAT':'GAP-SDK'});n=n[n.model.notna()];a=pd.concat([a[['dataset','held_cell','seed','model','rmse','mae']],n[['dataset','held_cell','seed','model','rmse','mae']]],ignore_index=True);a.to_csv(P/'historical_5seed_accuracy_raw.csv',index=False)
c=a.groupby(['dataset','held_cell','model']).agg(rmse_pp=('rmse',lambda x:100*x.mean()),mae_pp=('mae',lambda x:100*x.mean()),n_seeds=('seed','nunique')).reset_index();c.to_csv(P/'historical_5seed_cell_accuracy.csv',index=False)
print('Report ready; historical accuracy separate. No missing energy imputation.')
