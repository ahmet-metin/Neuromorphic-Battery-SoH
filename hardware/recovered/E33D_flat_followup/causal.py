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
 v=cases[k];x=v['x'];ref=v['expected_integer'].reshape(-1)
 model=akida.Model(str(P('inputs')/k/'model_akida.fbz'))
 if mode!='software':model.map(dev,hw_only=True)
 if mode=='delay':time.sleep(.1)
 def diff(q,r):
  a=np.asarray(q).reshape(-1);return [[int(j),int(a[j]),int(r[j])] for j in np.flatnonzero(a!=r)]
 warm=[]
 if mode=='other':warm=diff(model.forward(x[-1:]),ref[-1:])
 if mode=='duplicate':warm=diff(model.forward(x[:1]),ref[:1])
 first=diff(model.forward(x),ref)
 second=diff(model.forward(x),ref)
 third=diff(model.forward(x),ref)
 pred=np.asarray(model.predict(x)).reshape(-1)*float(v['y_sd'])+float(v['y_mu'])
 return dict(k=k,group='target',mode=mode,i=i,warm=warm,first=first,second=second,third=third,mutated=False,soh=float(np.max(abs(pred-v['expected_soh']))))
jobs=[(k,t,i) for k in bad for t in ['immediate','delay','other','duplicate','software'] for i in range(20)]
random.Random(734).shuffle(jobs)
with open('causal.jsonl','x') as f:
 for j,args in enumerate(jobs):
  print(json.dumps(test(*args)),file=f,flush=True)
  if j%100==0:print(j,flush=True)
print('done',len(jobs))
