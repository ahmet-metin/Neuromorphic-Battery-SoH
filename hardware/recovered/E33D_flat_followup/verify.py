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
jobs=[(k,i) for k in bad for i in range(20)]
random.Random(735).shuffle(jobs)
with open('verify.jsonl','x') as f:
 for k,i in jobs:
  v=cases[k];x=v['x'];ref=v['expected_integer'];model=akida.Model(str(P('inputs')/k/'model_akida.fbz'));model.map(dev,hw_only=True)
  def pred(t):return np.asarray(model.predict(t)).reshape(-1)*float(v['y_sd'])+float(v['y_mu'])
  warm=pred(x[:1]).copy()
  actual=pred(x).copy()
  raw=model.forward(x).copy()
  single=np.concatenate([model.forward(z[None]).copy() for z in x])
  singlep=np.concatenate([pred(z[None]) for z in x])
  d=dict(k=k,i=i,warm=float(abs(warm[0]-v['expected_soh'][0])),batch=int(np.sum(raw!=ref)),single=int(np.sum(single!=ref)),delta=float(max(np.max(abs(actual-v['expected_soh'])),np.max(abs(singlep-v['expected_soh'])))))
  print(json.dumps(d),file=f,flush=True);del model
print('done')
