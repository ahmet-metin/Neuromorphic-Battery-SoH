import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,pickle,time,traceback,hashlib,subprocess,argparse,importlib,importlib.metadata,shutil,random
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits
import benchmark as b
ROOT=Path(__file__).resolve().parent
POOL={'D1':9,'D2':10,'D3':10};PILOT=b.CELLS.copy()
def table(ds):
 d=pd.read_csv(ROOT/'inputs'/f'{ds}.csv');return d.sort_values(['cell','cycle_number']+(['rpt_index'] if 'rpt_index' in d else []),kind='stable').reset_index(drop=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sync(local,remote):
 if not remote:return
 for p in Path(local).rglob('*'):
  if p.is_file() and p.suffix not in ('.pkl','.tmp') and 'native_tmp' not in p.parts and 'neural_tmp' not in p.parts:
   q=Path(remote)/p.relative_to(local);q.parent.mkdir(parents=True,exist_ok=True)
   if not q.exists() or q.stat().st_size!=p.stat().st_size or p.stat().st_mtime>q.stat().st_mtime:shutil.copy2(p,q)
def select(ds,cell,out,smoke=False,remote=None):
 L=importlib.import_module('legacy.'+ds);d=table(ds);tr=d[d.cell!=cell].reset_index(drop=True);cells=sorted(tr.cell.unique());assert cell not in cells
 base=L.make_tabular_models();assert len(base)==POOL[ds] and {'CatBoost','LightGBM','XGBoost'}<=set(base)
 wins=list(L.WINDOWS)
 if smoke:base={k:base[k] for k in ('Ridge','LightGBM','CatBoost')};wins=wins[:1]
 ranks=[];logs=[];oof={};failed=False
 for w in wins:
  cols=L.get_window_feature_cols(tr,w,True,True)
  for name,est in base.items():
   P=np.full(len(tr),np.nan);A=np.zeros(len(tr));rms=[];mas=[];sizes=[]
   for val in cells:
    fi=tr.cell!=val;vi=tr.cell==val;idx=np.flatnonzero(vi);v=tr.loc[vi,cols];avail=v.notna().mean(axis=1).to_numpy();ok=avail>=L.BMS_MIN_AVAILABILITY
    try:
     assert fi.sum()>=5 and ok.sum()>=2
     m=clone(est);m.fit(tr.loc[fi,cols],tr.loc[fi,'soh'].to_numpy(float));p=np.clip(m.predict(v.loc[ok,cols]),.5,1.05);assert np.isfinite(p).all()
     y=tr.loc[idx[ok],'soh'].to_numpy();r=float(np.sqrt(np.mean((p-y)**2)));a=float(np.mean(abs(p-y)));s=L.safe_model_size_kb(m);assert np.isfinite(s)
     P[idx[ok]]=p;A[idx]=avail;rms.append(r);mas.append(a);sizes.append(s);logs.append(dict(window=w,model_name=name,val_cell=val,rmse=r,mae=a,size_KiB=s,n_fit=int(fi.sum()),n_eval=int(ok.sum()),status='OK'))
    except Exception as e:failed=True;logs.append(dict(window=w,model_name=name,val_cell=val,status='FAILED',error=repr(e)))
   if len(rms)==len(cells):
    r=float(np.mean(rms));s=float(np.mean(sizes));ranks.append(dict(window=w,model_name=name,feature_cols=cols,inner_rmse=r,inner_mae=float(np.mean(mas)),inner_valid_folds=len(rms),inner_model_size_kb=s,rank_score=r*(1+.02*np.log1p(max(s,0))),n_features=len(cols)));oof[w,name]=(P,A)
   pd.DataFrame(logs).to_csv(out/'inner_folds.csv',index=False);sync(out,remote);print('RANK',ds,cell,w,name,len(rms),flush=True)
 assert not failed and len(ranks)==len(base)*len(wins),'Incomplete full pool; inspect inner_folds.csv'
 r=pd.DataFrame(ranks).sort_values('rank_score',kind='stable').reset_index(drop=True);r.drop(columns='feature_cols').to_csv(out/'fresh_ranking.csv',index=False)
 # K selection scores use the outer training cells only; ranking and K reuse inner OOF labels.
 # Not unbiased validation-performance estimates; outer held cell is the independent test.
 ks=sorted(set(range(1,min(10,len(r))+1))|{len(r)});scores=[]
 for k in ks:
  h=r.iloc[:k];P=np.stack([oof[x.window,x.model_name][0] for x in h.itertuples()],1);A=np.stack([oof[x.window,x.model_name][1] for x in h.itertuples()],1);W=np.where(np.isfinite(P),A**L.BMS_AVAILABILITY_GAMMA/(h.rank_score.to_numpy()+L.BMS_EPS),0);den=W.sum(1);pred=np.divide((np.nan_to_num(P)*W).sum(1),den,out=np.full(len(tr),np.nan),where=den>0);errs=[]
  for c in cells:
   idx=np.flatnonzero(tr.cell==c);last=1.;pp=[]
   for i in idx:
    if np.isfinite(pred[i]):last=float(np.clip(pred[i],.5,1.05))
    pp.append(last)
   errs.append(float(np.sqrt(np.mean((np.asarray(pp)-tr.loc[idx,'soh'].to_numpy())**2))))
  scores.append(dict(K=k,inner_oof_cell_mean_rmse=float(np.mean(errs))))
 k=min(scores,key=lambda x:(x['inner_oof_cell_mean_rmse'],x['K']))['K'];pd.DataFrame(scores).to_csv(out/'inner_K_selection.csv',index=False)
 (out/'selection_LOCKED_BEFORE_TEST.json').write_text(json.dumps(dict(dataset=ds,held_cell=cell,train_cells=cells,pool=list(base),windows=wins,selected_K=k,rank_sha256=sha(out/'fresh_ranking.csv'),smoke=smoke),indent=2))
 # Fit each candidate once on outer train; share exact fits across K values.
 es=[]
 for row in r.to_dict('records'):
  e=L.fit_direct_deploy(tr,row);e.update(inner_rmse=row['inner_rmse'],base_weight=1/(row['rank_score']+L.BMS_EPS));es.append(e)
 specs={'Best-single':es[0]}
 for n in ks:
  name='Full-MAW-GME' if n==len(r) else f'TopK{n}';ex=[dict(e) for e in es[:n]];s=sum(e['base_weight'] for e in ex)
  for e in ex:e['base_weight_norm']=e['base_weight']/s
  specs[name]={'experts':ex,'n_experts':n}
  if n==len(r) and n<=10:specs[f'TopK{n}']=specs[name]
 art=out/'artifacts';art.mkdir(exist_ok=True);rows=[]
 for name,dep in specs.items():
  (art/f'{name}.pkl').write_bytes(pickle.dumps(dep,protocol=4))
  for i,e in enumerate(dep.get('experts',[dep])):rows.append(dict(model=name,rank=i+1,window=e['window'],model_name=e['model_name'],weight=e.get('base_weight_norm',1.)))
 pd.DataFrame(rows).to_csv(out/'selected_experts.csv',index=False)
 return list(specs),k,len(r)

def worker(ds,cell,model,out,rounds,seconds,akida_root,project_root,ann_root):
 d=table(ds);tr=d[d.cell!=cell];te=d[d.cell==cell].reset_index(drop=True);y=te.soh.to_numpy();rpt=te.rpt_index.to_numpy() if 'rpt_index' in te else np.arange(len(te));b.CELLS[ds]=cell
 b.load=lambda _: (tr,te,{'y':y,'rpt':rpt});orig=b.setup
 def setup(ds,model,artifact_dir=None):
  if model.startswith('GPR-EKF'):return orig(ds,model,artifact_dir)
  if model in ('ANN','LIF-SNN'):
   arm='ANN' if model=='ANN' else 'SNN'
   if cell==PILOT[ds]:
    a=np.load(b.PIL/f'{ds}_ANN.npz',allow_pickle=False);assert np.allclose(y,a['y'],rtol=0,atol=1e-12) and np.array_equal(rpt,a['rpt']);b.load=lambda _: (tr,te,a)
    return orig(ds,model,artifact_dir)
   from restore_ann import restore
   dest=out/'neural_tmp'/arm;dest.mkdir(parents=True,exist_ok=True)
   restore(ds,cell,arm,y,rpt,project_root,ann_root,dest)
   b.PIL=dest;ref=np.load(dest/f'{ds}_{arm}.npz',allow_pickle=False);b.load=lambda _: (tr,te,ref)
   return orig(ds,model,artifact_dir)
  if model in ('FLAT-SDK','GAP-SDK'):
   if cell==PILOT[ds]:
    a=np.load(b.PIL/f'{ds}_ANN.npz',allow_pickle=False);assert np.allclose(y,a['y'],rtol=0,atol=1e-12) and np.array_equal(rpt,a['rpt']);b.load=lambda _: (tr,te,a);return orig(ds,model,artifact_dir)
   assert akida_root,'Native archive path missing';fold=sorted(d.cell.unique()).index(cell);arm='v1_qml_'+model.split('-')[0].lower()+'_QAT';src=Path(akida_root)/ds/f'outer{fold:02d}_seed0'/arm/'test'/'hardware_candidate';info=json.loads((src/'bundle.json').read_text())
   assert info['dataset']==ds and str(info['held_cell']).removeprefix('Cell').lstrip('0')==cell.removeprefix('Cell').lstrip('0') and info['arm']==arm and info['sample_role']=='held_cell'
   dest=out/'native_tmp';dest.mkdir(exist_ok=True);key=f'E33D_{ds}_{arm}'
   for old,new in [('model_akida.fbz',key+'.fbz'),('hardware_vectors.npz',key+'.npz')]:
    assert sha(src/old)==info['files'][old];shutil.copy2(src/old,dest/new)
   b.PIL=dest;z=np.load(dest/(key+'.npz'),allow_pickle=False);assert np.allclose(y,z['soh_true'],rtol=0,atol=1e-12);orig_data=np.load(Path(project_root)/'02_Veri/ara/e2'/f'{ds}_medium.npz',allow_pickle=False);ids=np.flatnonzero([str(v).removeprefix('Cell').lstrip('0')==cell.removeprefix('Cell').lstrip('0') for v in orig_data['hucre']]);assert np.array_equal(orig_data['rpt'][ids],rpt) and np.allclose(orig_data['soh'][ids],z['soh_true'],rtol=0,atol=1e-12);archive=pd.read_csv(ROOT/'inputs/E33D_held_cell_results.csv');row=archive[(archive.dataset==ds)&(archive.fold==fold)&(archive.seed==0)&(archive.arm==arm)];assert len(row)==1 and abs(np.sqrt(np.mean((z['expected_soh']-z['soh_true'])**2))-float(row.iloc[0].rmse))<=1e-7;b.load=lambda _: (tr,te,{'y':z['soh_true'],'rpt':rpt});return orig(ds,model,artifact_dir)
  L=importlib.import_module('legacy.'+ds);name=model.removesuffix('-NumPy');path=out/'artifacts'/f'{name}.pkl';dep=pickle.loads(path.read_bytes());single=name=='Best-single';ex=dep.get('experts',[dep]);rows=[r for _,r in te.iterrows()]
  def replay():
   ps=[];ts=[];ms=[];last=1.
   for row in rows:
    t=time.perf_counter_ns();p,_,_,_,mode=L.predict_direct_one(dep,row) if single else L.predict_maw_one(dep,row)
    if not np.isfinite(p):p=last;mode='prediction_only'
    else:last=p
    ps.append(p);ts.append((time.perf_counter_ns()-t)/1e6);ms.append(mode)
   return np.asarray(ps),np.asarray(ts),ms
  size=path.stat().st_size;payload=None;details={'selected':[(e['window'],e['model_name']) for e in ex],'n_experts':len(ex),'artifact_sha256':sha(path)};inv=[]
  for e in ex:
   est=e['model'].named_steps['model'];v=dict(model=e['model_name'],window=e['window'],n_features=len(e['feature_cols']))
   if hasattr(est,'coef_'):v['linear_dot_slots']=int(np.asarray(est.coef_).size)
   if hasattr(est,'estimators_'):v['tree_or_estimator_count']=int(np.asarray(est.estimators_,dtype=object).size)
   if hasattr(est,'get_booster'):v['tree_count']=len(est.get_booster().get_dump())
   if hasattr(est,'tree_count_'):v['tree_count']=int(est.tree_count_)
   if hasattr(est,'booster_'):v['tree_count']=int(est.booster_.num_trees())
   inv.append(v)
  if model.endswith('-NumPy'):
   from fast_linear import compile_linear
   ref,_,modes=replay();one,arrays=compile_linear(ex,te,L,single)
   def replay():
    p=[];t=[];m=[];last=1.
    for i in range(len(te)):
     t0=time.perf_counter_ns();last,mode=one(i,last);t.append((time.perf_counter_ns()-t0)/1e6);p.append(last);m.append(mode)
    return np.asarray(p),np.asarray(t),m
   q,_,mm=replay();assert np.max(abs(q-ref))<=1e-10 and mm==modes
   import io
   buf=io.BytesIO();np.savez(buf,**arrays);size=len(buf.getvalue())+len(json.dumps({'columns':[e['feature_cols'] for e in ex],'order':details['selected']}).encode());payload=sum(v.nbytes for v in arrays.values());details['max_parity_delta']=float(np.max(abs(q-ref)))
  return replay,y,rpt,size,payload,details,{'kind':'partial core inventory, not energy','experts':inv}
 b.setup=setup;b.worker(ds,model,out,rounds,seconds)
 f=out/f'{ds}_{model}_predictions.csv';p=pd.read_csv(f);p['cycle_number']=te.cycle_number.to_numpy();p['cycle_name']=te.cycle_name.to_numpy();p.to_csv(f,index=False)

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--drive-out');p.add_argument('--akida-root');p.add_argument('--project-root');p.add_argument('--ann-root');p.add_argument('--datasets',nargs='+',default=list(POOL));p.add_argument('--cell');p.add_argument('--model');p.add_argument('--rounds',type=int,default=5);p.add_argument('--energy-seconds',type=float,default=5);p.add_argument('--worker',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args();out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
 if a.worker:worker(a.datasets[0],a.cell,a.model,out,a.rounds,a.energy_seconds,a.akida_root,a.project_root,a.ann_root);return
 manifest=json.loads((ROOT/'input_manifest.json').read_text());assert all(sha(ROOT/k)==v for k,v in manifest.items());
 config=dict(experiment='E34_V3',smoke=a.smoke,rounds=a.rounds,energy_seconds=a.energy_seconds,packages={k:importlib.metadata.version(k) for k in ('numpy','pandas','scipy','scikit-learn','xgboost','lightgbm','catboost','torch')},code={str(f.relative_to(ROOT)):sha(f) for f in sorted(list(ROOT.glob('*.py'))+list((ROOT/'legacy').glob('*.py')))},input_sha256=manifest)
 lock=out/'run_config.json'
 if lock.exists():assert json.loads(lock.read_text())==config,'Resume configuration mismatch; choose new run ID'
 else:lock.write_text(json.dumps(config,indent=2))
 (out/'environment.json').write_text(json.dumps(dict(experiment='E34_V3',smoke=a.smoke,python=sys.version,packages={k:importlib.metadata.version(k) for k in ('numpy','pandas','scipy','scikit-learn','xgboost','lightgbm','catboost','torch')},input_sha256=manifest),indent=2))
 statuses=[];records=[]
 if (out/'coverage.csv').exists():
  old=pd.read_csv(out/'coverage.csv');statuses=[r for r in old.to_dict('records') if (out/r['dataset']/r['cell']/'CELL_COMPLETE.json').exists()]
 if (out/'summary.csv').exists():
  try:
   old=pd.read_csv(out/'summary.csv');records=[r for r in old.to_dict('records') if (out/r['dataset']/r['cell']/'CELL_COMPLETE.json').exists()]
  except pd.errors.EmptyDataError:pass
 for ds in a.datasets:
  cells=sorted(table(ds).cell.unique());cells=[a.cell] if a.cell else cells[:1] if a.smoke else cells
  for cell in cells:
   dest=out/ds/cell;dest.mkdir(parents=True,exist_ok=True)
   if (dest/'CELL_COMPLETE.json').exists():print('RESUME completed',ds,cell,flush=True);continue
   try:
    with threadpool_limits(limits=1):models,k,n=select(ds,cell,dest,a.smoke,Path(a.drive_out)/ds/cell if a.drive_out else None)
   except Exception:
    (dest/'selection_error.log').write_text(traceback.format_exc());statuses.append(dict(dataset=ds,cell=cell,model='FULL_POOL_SELECTION',status='FAILED'));pd.DataFrame(statuses).to_csv(out/'coverage.csv',index=False);sync(out,a.drive_out);continue
   if not a.smoke:models+=['GPR-EKF','GPR-EKF-tuned','FLAT-SDK','GAP-SDK']+['ANN','LIF-SNN']
   if ds=='D2':
    for m in ('Best-single','TopK3','TopK5'):
     if m in models:
      dep=pickle.loads((dest/'artifacts'/f'{m}.pkl').read_bytes())
      if all(e['model_name'] in ('Ridge','ElasticNet') for e in dep.get('experts',[dep])):models.append(m+'-NumPy')
   sync(out,a.drive_out);random.Random(761).shuffle(models)
   for m in models:
    print('RUN',ds,cell,m,flush=True);cmd=[sys.executable,__file__,'--worker','--out',str(dest),'--datasets',ds,'--cell',cell,'--model',m,'--rounds',str(a.rounds),'--energy-seconds',str(a.energy_seconds)]
    if a.akida_root:cmd+=['--akida-root',a.akida_root]
    if a.project_root:cmd+=['--project-root',a.project_root]
    if a.ann_root:cmd+=['--ann-root',a.ann_root]
    for old in (dest/f'{ds}_{m}.json',dest/f'{ds}_{m}_predictions.csv'):old.unlink(missing_ok=True)
    with (dest/f'{m}.log').open('w') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
    f=dest/f'{ds}_{m}.json';ok=r.returncode==0 and f.exists();statuses.append(dict(dataset=ds,cell=cell,model=m,status='OK' if ok else 'FAILED_OR_UNAVAILABLE'))
    if ok:
     rec=json.loads(f.read_text());rec.update(selected_K=k,is_inner_selected_K=m==('Full-MAW-GME' if k==n else f'TopK{k}'));records.append({key:v for key,v in rec.items() if not isinstance(v,(dict,list))})
    else:print((dest/f'{m}.log').read_text()[-2000:],flush=True)
    pd.DataFrame(statuses).to_csv(out/'coverage.csv',index=False);pd.DataFrame(records).to_csv(out/'summary.csv',index=False);sync(out,a.drive_out)
   shutil.rmtree(dest/'artifacts',ignore_errors=True)
   # Mark fully attempted folds only when every expected condition succeeds; failures remain retryable.
   subset=[z for z in statuses if z['dataset']==ds and z['cell']==cell]
   if len(subset)==len(models) and all(z['status']=='OK' for z in subset):(dest/'CELL_COMPLETE.json').write_text(json.dumps({'models':models,'selected_K':k},indent=2))
   sync(out,a.drive_out)
 print('DONE',len(records),'/',len(statuses),flush=True)
if __name__=='__main__':main()
