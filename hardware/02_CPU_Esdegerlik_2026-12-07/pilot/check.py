"""CPU only. python check.py torch OR python check.py akida. No map or device access."""
from pathlib import Path
import sys,hashlib,json,numpy as np
p=Path(__file__).resolve().parent
for n,h in json.loads((p/'sha256.json').read_text()).items():
 if hashlib.sha256((p/n).read_bytes()).hexdigest()!=h:raise ValueError(n)
mode=sys.argv[1]
if mode=='torch':
 import torch
 from e29_arch import build
 torch.set_num_threads(1)
 files=sorted(p.glob('*.pt'));print(torch.__version__)
elif mode=='akida':
 import akida
 files=sorted(p.glob('*.fbz'));print(akida.__version__)
else:raise ValueError(mode)
if len(files)!=6:raise ValueError('Missing models')
for f in files:
 v=np.load(f.with_suffix('.npz'),allow_pickle=False);x=v['x']
 if mode=='torch':
  net=build(x,f.stem.endswith('_SNN'));net.load_state_dict(torch.load(f,map_location='cpu',weights_only=True));net.eval()
  with torch.inference_mode():pred=np.concatenate([net(torch.from_numpy(z[None])).numpy() for z in x])*float(v['sd'])+float(v['mu'])
  ref=v['expected']
 else:
  net=akida.Model(str(f));raw=np.concatenate([net.forward(z[None]).copy() for z in x])
  if not np.array_equal(raw,v['expected_integer']):raise ValueError(f.name)
  pred=np.concatenate([net.predict(z[None]).reshape(-1).copy() for z in x])*float(v['y_sd'])+float(v['y_mu']);ref=v['expected_soh']
 err=float(np.max(abs(pred-ref)));print(f.stem,len(x),err)
 if pred.shape!=ref.shape or not err<=1e-5:raise ValueError(f.name)

