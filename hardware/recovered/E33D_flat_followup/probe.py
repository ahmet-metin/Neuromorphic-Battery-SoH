import akida,numpy as np,random,json,time,sys
from pathlib import Path as P
from akd1000_e33d_run import load_bundle
bad=sorted(p.name.split('.')[0] for p in P('audit').glob('*.audit.json'))
assert len(bad)==6 and akida.__version__=='2.19.3'
dev=akida.devices()[0];assert dev.ip_version==akida.IpVersion.v1
cases={}
for k in bad:
 for name in [k,k[:-4]+'gap',k.split('seed')[0]+'seed1_flat']:
  m,v=load_bundle(P('inputs')/name,True);cases[name]={a:v[a] for a in v.files} if hasattr(v,'files') else v
def test(k,mode,i):
 v=cases[k];x=v['x'];ref=v['expected_integer'].reshape(-1);order=np.arange(len(x))
 if mode=='reverse':order=order[::-1]
 if mode=='single':order=order[:1]
 y=np.ascontiguousarray(x[order]);model=akida.Model(str(P('inputs')/k/'model_akida.fbz'));model.map(dev,hw_only=True)
 def diff(q,r):
  a=np.asarray(q).reshape(-1);return [[int(j),int(a[j]),int(r[j])] for j in np.flatnonzero(a!=r)]
 def pred(t):return np.asarray(model.predict(t)).reshape(-1)*float(v['y_sd'])+float(v['y_mu'])
 if mode=='predict':
  first=pred(y);err=[[int(j),float(first[j]),float(v['expected_soh'][j])] for j in np.flatnonzero(abs(first-v['expected_soh'])>1e-5)]
 else:
  raw=model.forward(y);snapshot=np.array(raw,copy=True);err=diff(snapshot,ref[order])
 second=diff(model.forward(x),ref);third=diff(model.forward(x),ref);delta=float(np.max(abs(pred(x)-v['expected_soh'])))
 return dict(k=k,mode=mode,i=i,group='target' if k in bad else k.split('_')[-1],first=err,second=second,third=third,soh=delta,mutated=False if mode=='predict' else not np.array_equal(raw,snapshot))
jobs=[(k,t,i) for k in cases for t in ['batch','single','reverse','predict'] for i in range(12)]
random.Random(733).shuffle(jobs)
with open('probe.jsonl','x') as f:
 for j,args in enumerate(jobs):
  r=test(*args);print(json.dumps(r),file=f,flush=True)
  if j%100==0:print(j,flush=True)
print('done',len(jobs))
