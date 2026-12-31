from pathlib import Path as P
import json,sys,numpy as np,hashlib,platform
p=P('pilot');sys.path.insert(0,str(p.resolve()))
for n,h in json.loads((p/'sha256.json').read_text()).items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h
mode=sys.argv[1];hw=mode=='chip'
if mode=='torch':
 import torch
 from e29_arch import build
 torch.set_num_threads(1);version=torch.__version__
else:
 import akida
 version=akida.__version__
 if hw:
  dev=akida.devices()[0];assert dev.ip_version==akida.IpVersion.v1
print(mode,version,platform.machine())
rows=[]
for f in sorted(p.glob('*.pt' if mode=='torch' else '*.fbz')):
 v=np.load(f.with_suffix('.npz'));x=v['x'];warm=None;exact=None
 if mode=='torch':
  net=build(x,f.stem.endswith('_SNN'));net.load_state_dict(torch.load(f,map_location='cpu',weights_only=True));net.eval()
  with torch.inference_mode():pred=np.concatenate([net(torch.from_numpy(z[None])).numpy() for z in x])*float(v['sd'])+float(v['mu'])
  ref=v['expected']
 else:
  net=akida.Model(str(f));ref=v['expected_soh']
  def run(z):return net.predict(z).reshape(-1).copy()*float(v['y_sd'])+float(v['y_mu'])
  if hw:
   net.map(dev,hw_only=True);warm=float(abs(run(x[:1])[0]-ref[0]))
  raw=np.concatenate([net.forward(z[None]).copy() for z in x])
  exact=bool(np.array_equal(raw,v['expected_integer']))
  pred=np.concatenate([run(z[None]) for z in x])
 err=float(np.max(abs(pred-ref)));print(f.stem,len(x),err,exact,warm)
 rows.append(dict(model=f.stem,mode=mode,version=version,n=len(x),error=err,integer=exact,warm=warm,pred=pred.tolist()))
 del net
P(mode+'.json').write_text(json.dumps(rows,indent=2))
assert len(rows)==6 and all(t['error']<=1e-5 and t['integer']!=False for t in rows)
