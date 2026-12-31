import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,time,json,pickle,hashlib,platform,subprocess,importlib,importlib.metadata,argparse,resource
from pathlib import Path
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent;IN=ROOT/'inputs';PIL=IN/'pilot'
FAST_MODELS=['Best-single-NumPy','TopK3-NumPy','TopK5-NumPy']
CHIP_MODELS=['FLAT-AKD','GAP-AKD']
CELLS={'D1':'Cell01','D2':'Cell1','D3':'Cell51'}
MODELS=['Best-single','TopK3','TopK5','GPR-EKF','ANN','LIF-SNN','FLAT-SDK','GAP-SDK','GPR-EKF-tuned']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(ds):
 d=pd.read_csv(IN/f'{ds}.csv');d['cell']=d.cell.astype(str);d=d.sort_values(['cell','cycle_number']+(['rpt_index'] if 'rpt_index' in d else []),kind='stable').reset_index(drop=True)
 te=d[d.cell==CELLS[ds]].reset_index(drop=True);tr=d[d.cell!=CELLS[ds]].copy();a=np.load(PIL/f'{ds}_ANN.npz',allow_pickle=False)
 assert len(te)==len(a['y']) and np.allclose(te.soh,a['y'],rtol=0,atol=1e-12)
 assert np.array_equal(te.rpt_index if 'rpt_index' in te else np.arange(len(te)),a['rpt']) and te.cycle_name.is_unique
 assert not set(tr.cell)&set(te.cell)
 return tr,te,a

def domains():
 out=[]
 for f in sorted(Path('/sys/class/powercap').glob('intel-rapl:[0-9]*')):
  if f.name.count(':')!=1:continue
  try:
   name=(f/'name').read_text().strip();m=int((f/'max_energy_range_uj').read_text());int((f/'energy_uj').read_text())
   if name.startswith('package-') and m>0:out.append((f/'energy_uj',m,name))
  except (OSError,ValueError):pass
 return out

def setup(ds,model,artifact_dir=None):
 fast=model in FAST_MODELS; original=model
 if fast:
  assert ds=='D2'
  model=model.removesuffix('-NumPy')
 tr,te,a=load(ds);y=a['y'];n=len(y);payload=None;ops={};details={}
 if model in MODELS[:4] or model=='GPR-EKF-tuned':
  L=importlib.import_module('legacy.'+ds);orig=L.make_tabular_models
  def one_thread():
   models=orig()
   for m in models.values():m.set_params(**{k:1 for k in m.get_params(deep=True) if k.endswith('__n_jobs') or k.endswith('__thread_count')})
   return models
  L.make_tabular_models=one_thread
  if model.startswith('GPR-EKF'):
   k=L.load_kadem_single_hi_table(pd.concat([tr,te]),L.KADEM_PMAX_WINDOW);train=k[k.cell!=CELLS[ds]];test=k[k.cell==CELLS[ds]].reset_index(drop=True);assert np.allclose(test.soh,y,rtol=0,atol=1e-12)
   tuned=model.endswith('-tuned');K=importlib.import_module('legacy.kadem_tuned') if tuned else L
   pred,meas=K.fit_kadem_gpr_ekf_models(train);size=len(pickle.dumps({'pred_gpr':pred,'meas_gpr':meas},protocol=4))
   details={'variant':('historical optimized kernel standalone reimplementation' if tuned else 'historical fixed-kernel runtime reimplementation')+', not original MATLAB','pmax_window':L.KADEM_PMAX_WINDOW}
   ops={'kind':'GPR core inventory','transition_training_n':len(pred.model.X_train_),'measurement_training_n':len(meas.model.X_train_),'kernel_calls_per_noninitial_transition':3,'kernel_calls_per_available_measurement':3,'variance_solves_per_transition_or_measurement':1}
   payload=sum(v.nbytes for g in [pred,meas] for v in vars(g.model).values() if isinstance(v,np.ndarray))
   def replay():
    p=K.run_kadem_gpr_ekf_on_cell(test,pred,meas,availability_prob=1.,seed=42)
    if tuned:
     p=p[0];return p.soh_pred.to_numpy(),p.update_time_ms.to_numpy(),p['mode'].tolist()
    return p.pred_soh.to_numpy(),p.total_update_time_ms.to_numpy(),p['mode'].tolist()
  else:
   ranks=pd.read_csv(IN/f'{ds}_ranking.csv').sort_values('rank_score').reset_index(drop=True);assert (ranks.test_cell==CELLS[ds]).all() and (ranks.inner_valid_folds==tr.cell.nunique()).all()
   ranks['feature_cols']=[L.get_window_feature_cols(tr,w,True,True) for w in ranks.window];assert [len(c) for c in ranks.feature_cols]==ranks.n_features.tolist()
   if model=='Best-single':dep=L.fit_direct_deploy(tr,ranks.iloc[0]);experts=[dep]
   else:dep=L.fit_maw_gme_deploy(tr,ranks,top_k=int(model[-1]),latency_label=True);experts=dep['experts']
   size=len(pickle.dumps({k:v for k,v in dep.items() if k!='candidate_ranking'},protocol=4));rows=[r for _,r in te.iterrows()]
   details={'selected':[(e['window'],e['model_name']) for e in experts],'variant':'frozen historical inner-LOCO ranks; refit; best-single is not single-HI'}
   inv=[]
   for e in experts:
    pipe=e['model'];est=pipe.named_steps['model'];cols=e['feature_cols'];mask=te[cols].notna().mean(axis=1)>=L.BMS_MIN_AVAILABILITY
    rec={'model':e['model_name'],'window':e['window'],'n_features':len(cols),'eligible_records':int(mask.sum())}
    if hasattr(est,'coef_'):rec['linear_dot_slots']=int(np.asarray(est.coef_).size)
    if hasattr(est,'decision_path') and hasattr(est,'estimators_') and mask.any():
     X=pipe[:-1].transform(te.loc[mask,cols]);path,_=est.decision_path(X);rec['mean_tree_comparisons']=float(np.mean(np.asarray(path.sum(axis=1)).ravel())-len(est.estimators_));rec['tree_count']=len(est.estimators_);rec['tree_array_bytes']=sum(sum(v.nbytes for v in t.tree_.__getstate__().values() if isinstance(v,np.ndarray)) for t in est.estimators_)
    if hasattr(est,'get_booster'):
     booster=est.get_booster();rec['booster_native_bytes']=len(booster.save_raw());rec['tree_count']=len(booster.get_dump())
     if mask.any():
      depths=[]
      for s in booster.get_dump(dump_format='json'):
       dd={}
       def walk(node,d=0):
        if 'leaf' in node:dd[node['nodeid']]=d
        else:
         for c in node['children']:walk(c,d+1)
       walk(json.loads(s));depths.append(dd)
      leaf=np.asarray(est.apply(pipe[:-1].transform(te.loc[mask,cols]))).reshape(int(mask.sum()),-1).astype(int)
      if leaf.shape[1]==len(depths):rec['mean_tree_comparisons']=float(np.mean([sum(depths[j][v] for j,v in enumerate(r)) for r in leaf]))
    inv.append(rec)
   ops={'kind':'tree and linear core inventory; not full energy','experts':inv}
   def replay():
    ps=[];ts=[];ms=[];last=1.
    for row in rows:
     t=time.perf_counter_ns();p,_,_,_,mode=L.predict_direct_one(dep,row) if model=='Best-single' else L.predict_maw_one(dep,row)
     if not np.isfinite(p):p=last;mode='prediction_only'
     else:last=p
     ts.append((time.perf_counter_ns()-t)/1e6);ps.append(p);ms.append(mode)
    return np.array(ps),np.array(ts),ms
   if fast:
    from fast_linear import compile_linear
    ref,_,ref_modes=replay();one,arrays=compile_linear(experts,te,L,model=='Best-single')
    import io
    buf=io.BytesIO();np.savez(buf,**arrays);size=len(buf.getvalue());payload=sum(v.nbytes for v in arrays.values())
    schema=json.dumps({'feature_columns':[e['feature_cols'] for e in experts],'expert_order':details['selected'],'dtype':'float64','notes':'numeric NPZ plus schema; excludes preprocessing and code'},indent=2);size+=len(schema.encode())
    if artifact_dir is not None:
     artifact_dir.mkdir(parents=True,exist_ok=True);(artifact_dir/f'{ds}_{original}_numeric.npz').write_bytes(buf.getvalue());(artifact_dir/f'{ds}_{original}_schema.json').write_text(schema)
    def replay():
     ps=[];ts=[];ms=[];last=1.
     for i in range(n):
      t=time.perf_counter_ns();last,mode=one(i,last);ts.append((time.perf_counter_ns()-t)/1e6);ps.append(last);ms.append(mode)
     return np.asarray(ps),np.asarray(ts),ms
    q,_,qm=replay();diff=float(np.max(abs(q-ref)));assert diff<=1e-10 and qm==ref_modes,('NumPy parity',diff)
    details.update(variant='same fitted D2 linear experts; compiled NumPy; prepared vectors',same_fit_parity_max_soh=diff,same_fit_modes_exact=True,artifact_format='numeric NPZ plus feature schema')
 elif model in ('ANN','LIF-SNN'):
  import torch
  sys.path.insert(0,str(PIL));from e29_arch import build
  torch.set_num_threads(1);torch.set_num_interop_threads(1)
  arm='ANN' if model=='ANN' else 'SNN';b=np.load(PIL/f'{ds}_{arm}.npz',allow_pickle=False);assert np.array_equal(b['y'],y) and np.array_equal(b['rpt'],a['rpt'])
  x=torch.from_numpy(b['x']);m=build(b['x'],arm=='SNN');p=PIL/f'{ds}_{arm}.pt';m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=True);m.eval();size=p.stat().st_size;payload=sum(t.numel()*t.element_size() for t in m.state_dict().values());mu=float(b['mu']);sd=float(b['sd'])
  def replay():
   ps=[];ts=[]
   with torch.inference_mode():
    for v in x:
     t=time.perf_counter_ns();p=float(m(v[None]).item()*sd+mu);ts.append((time.perf_counter_ns()-t)/1e6);ps.append(p)
   return np.array(ps),np.array(ts),['measurement_update']*n
  details={'sha256':sha(p),'parameter_count':sum(t.numel() for t in m.parameters())};ops={'kind':'restricted dense Conv/Linear slots','mac_slots':744800,'FP32_core_proxy_uJ':744800*4.6e-6}
  if arm=='SNN':
   spikes=[]
   def hook(_,inp):spikes.append(float(inp[0][...,:16].sum().item()))
   h=m.attend[0].register_forward_pre_hook(hook);replay();h.remove();ac=16*float(np.mean(spikes));ops.update(ideal_AC=ac,ideal_remaining_MAC=743776,ideal_core_proxy_uJ=(743776*4.6+ac*.9)*1e-6)
  assert np.max(abs(replay()[0]-b['expected']))<=1e-5
 else:
  import akida
  assert str(akida.__version__)=='2.19.3','Require SDK 2.19.3 for matched FBZ replay'
  arm=model.split('-')[0].lower();key=f'E33D_{ds}_v1_qml_{arm}_QAT';p=PIL/(key+'.fbz');b=np.load(PIL/(key+'.npz'),allow_pickle=False);assert np.array_equal(y,b['soh_true']);m=akida.Model(str(p));chip=model.endswith('-AKD');
  if chip:
   devs=akida.devices();assert len(devs)==1,'Exactly one Akida device required';dev=devs[0];assert dev.ip_version==akida.IpVersion.v1; m.map(dev,hw_only=True)
  x=b['x'];mu=float(b['y_mu']);sd=float(b['y_sd']);size=p.stat().st_size
  def replay():
   ps=[];ts=[]
   for v in x:
    t=time.perf_counter_ns();val=float(np.asarray(m.predict(v[None])).reshape(-1)[0])*sd+mu;ts.append((time.perf_counter_ns()-t)/1e6);ps.append(val)
   return np.array(ps),np.array(ts),['measurement_update']*n
  first_raw=np.asarray(m.forward(x[0:1])).copy();second_raw=np.asarray(m.forward(x[0:1])).copy();expected0=b['expected_integer'][0:1]
  assert np.array_equal(second_raw,expected0),'second known-vector integer mismatch'
  first_delta=float(np.max(abs(first_raw.astype(float)-expected0.astype(float))));second_soh=float(np.asarray(m.predict(x[0:1])).reshape(-1)[0])*sd+mu
  assert abs(second_soh-float(b['expected_soh'][0]))<=1e-5,'known-vector SoH mismatch'
  assert np.max(abs(replay()[0]-b['expected_soh']))<=1e-5
  assert np.array_equal(np.concatenate([np.asarray(m.forward(v[None])).copy() for v in x]),b['expected_integer'])
  slots=806416 if arm=='flat' else 745360;ops={'kind':'dense geometry proxy only; not actual native MAC/AC','dense_slots':slots,'hypothetical_INT8_mul_INT32_add_uJ':slots*.3e-6};details={'sha256':sha(p),'sdk':akida.__version__,'physical_chip_used':chip,'first_known_vector_raw_delta':first_delta,'native_weight_bias_count':66129 if arm=='flat' else 5073}
 return replay,y,a['rpt'],size,payload,details,ops

def worker(ds,model,out,rounds,energy_seconds):
 import psutil
 with threadpool_limits(limits=1):
  t=time.perf_counter();replay,y,rpt,size,payload,details,ops=setup(ds,model,out/'artifacts');setup_s=time.perf_counter()-t;p,_,modes=replay();assert len(p)==len(y) and np.isfinite(p).all()
  times=[];walls=[];cpus=[];energy=[];counts=[];dom=domains()
  for _ in range(rounds):
   start=time.perf_counter();c0=time.process_time();q,tt,mm=replay();dt=time.perf_counter()-start;ct=time.process_time()-c0
   assert np.allclose(q,p,rtol=0,atol=1e-6) and mm==modes;times.extend(tt);calls=len(y)
   walls.append(dt*1000/calls);cpus.append(ct*1000/calls);counts.append(calls)
  if ops.get('kind')=='GPR core inventory':
   ntr=ops['transition_training_n'];nme=ops['measurement_training_n'];nt=max(0,len(y)-1);nm=modes.count('measurement_update')
   ops.update(transition_updates=nt,measurement_updates=nm,rbf_exp_evaluations_estimate=3*(nt*ntr+nm*nme),mean_dot_slots_estimate=3*(nt*ntr+nm*nme),triangular_offdiag_mul_add_slots_estimate=nt*ntr*(ntr-1)//2+nm*nme*(nme-1)//2,triangular_divisions_estimate=nt*ntr+nm*nme,scope='kernel vector and triangular solve inventory; excludes scaling, diagonal kernel, other operations; not energy')
  from energy_blocks import measure
  blocks,energy_status=measure(dom,replay,p,modes,rounds,energy_seconds);energy=[b['total_mJ'] for b in blocks];extra=[b['incremental_mJ'] for b in blocks]
  rec=dict(dataset=ds,cell=CELLS[ds],model=model,n_unique=len(y),rmse_pp=float(np.sqrt(np.mean((p-y)**2))*100),mae_pp=float(np.mean(abs(p-y))*100),model_bytes=size,numerical_payload_partial_bytes=payload,rss_after_replay_bytes=psutil.Process().memory_info().rss,process_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),setup_seconds=setup_s,update_p50_ms=float(np.median(times)),update_p95_ms=float(np.percentile(times,95)),sequence_wall_ms_per_record=float(np.mean(walls)),process_cpu_ms_per_record=float(np.mean(cpus)),package_energy_mJ_per_record=float(np.mean(energy)) if energy else None,package_energy_sd_mJ=float(np.std(energy,ddof=1)) if len(energy)>1 else None,energy_status=energy_status,package_incremental_mJ_per_record=float(np.mean(extra)) if extra else None,package_incremental_sd_mJ=float(np.std(extra,ddof=1)) if len(extra)>1 else None,energy_blocks=blocks,n_measurement_updates=modes.count('measurement_update'),n_prediction_only=modes.count('prediction_only'),rounds=rounds,n_timed_records=sum(counts),details=details,operation_inventory=ops,round_wall_ms=walls,round_cpu_ms=cpus,round_package_mJ=energy,package_domains=[d[2] for d in dom])
  (out/f'{ds}_{model}.json').write_text(json.dumps(rec,indent=2,allow_nan=False));pd.DataFrame({'dataset':ds,'cell':CELLS[ds],'model':model,'rpt':rpt,'true_soh':y,'pred_soh':p,'mode':modes}).to_csv(out/f'{ds}_{model}_predictions.csv',index=False)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',default=str(ROOT/'results'));ap.add_argument('--datasets',nargs='+',default=list(CELLS));ap.add_argument('--models',nargs='+',default=MODELS+FAST_MODELS);ap.add_argument('--rounds',type=int,default=5);ap.add_argument('--energy-seconds',type=float,default=3.);ap.add_argument('--worker',action='store_true');ap.add_argument('--include-chip',action='store_true');a=ap.parse_args();out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
 if a.worker:worker(a.datasets[0],a.models[0],out,a.rounds,a.energy_seconds);return
 assert a.rounds>=1 and a.energy_seconds>=0
 expected=json.loads((ROOT/'input_manifest.json').read_text());assert all(sha(ROOT/k)==v for k,v in expected.items()),'Input hash mismatch'
 meta={'python':sys.version,'platform':platform.platform(),'cpu':next((l for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown'),'packages':{},'code_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(list(ROOT.glob('*.py'))+list((ROOT/'legacy').glob('*.py'))+list(PIL.glob('*.py')))},'input_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(IN.rglob('*')) if p.is_file()},'experiment':'E34_V2_FIX','condition_order_seed':761,'scope':'3 preselected pilot cells, 146 unique records; prepared native model inputs; raw feature extraction excluded'}
 for pkg in ['numpy','pandas','scipy','scikit-learn','torch','akida','xgboost','lightgbm','catboost','psutil']:
  try:meta['packages'][pkg]=importlib.metadata.version(pkg)
  except importlib.metadata.PackageNotFoundError:meta['packages'][pkg]=None
 (out/'environment.json').write_text(json.dumps(meta,indent=2));records=[];statuses=[]
 jobs=[(ds,model) for ds in a.datasets for model in a.models if model not in FAST_MODELS or ds=='D2']
 if a.include_chip:jobs.extend((ds,m) for ds in a.datasets for m in CHIP_MODELS if (ds,m) not in jobs)
 import random;random.Random(761).shuffle(jobs)
 for ds,model in jobs:
  if True:
   key=f'{ds}_{model}';print('RUN',key,flush=True)
   for suf in ['.json','_predictions.csv']:(out/(key+suf)).unlink(missing_ok=True)
   r=subprocess.run([sys.executable,__file__,'--worker','--out',str(out),'--datasets',ds,'--models',model,'--rounds',str(a.rounds),'--energy-seconds',str(a.energy_seconds)],capture_output=True,text=True);(out/(key+'.log')).write_text(r.stdout+'\n'+r.stderr)
   if r.returncode==0 and (out/(key+'.json')).exists():records.append(json.loads((out/(key+'.json')).read_text()));statuses.append({'dataset':ds,'model':model,'status':'OK','reason':''});print('OK',key,flush=True)
   else:statuses.append({'dataset':ds,'model':model,'status':'FAILED_OR_UNAVAILABLE','reason':r.stderr[-1500:]});print('FAIL',key,'returncode',r.returncode,'\n',r.stderr[-5000:] or r.stdout[-5000:] or '(no child output)',flush=True)
   pd.DataFrame(statuses).to_csv(out/'coverage.csv',index=False);pd.DataFrame([{k:v for k,v in x.items() if not isinstance(v,(dict,list))} for x in records]).to_csv(out/'summary.csv',index=False)
   print('CHECKPOINT',key,flush=True)
 (out/'all_details.json').write_text(json.dumps(records,indent=2));print('Complete',len(records),'/',len(statuses),flush=True)
if __name__=='__main__':main()
