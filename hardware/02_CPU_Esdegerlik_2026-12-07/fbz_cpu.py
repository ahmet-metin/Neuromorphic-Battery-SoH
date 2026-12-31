import sys,json,zipfile,hashlib,io,tempfile,csv
from pathlib import Path as P
import numpy as np
out=P(__file__).resolve().parent;root=out.parent
sys.path.insert(0,str(root/'.akida_cpu_2193'))
import akida
assert akida.__version__=='2.19.3'
z=zipfile.ZipFile(next(root.glob('E33D*.zip')))
old=root/'../../../04_Deneyler/01_Donanim/2026-12-07_E33CD_Pilot_01/verified03'
result=[];pack=out/'pilot';pack.mkdir(exist_ok=True)
for path in sorted(z.namelist()):
 if '/pilot/' not in path or not path.endswith('/bundle.json'):continue
 p=path[:-11];meta=json.loads(z.read(path));ds=meta['dataset'];arm=meta['arm'];key='E33D_'+ds+'_'+arm
 hist=json.loads((old/(key+'.report.json')).read_bytes())
 assert all(hashlib.sha256(z.read(p+n)).hexdigest()==h for n,h in meta['files'].items())
 assert hist['physical_chip_used'] and hist['parity_pass'] and hist['model_sha256']==meta['files']['model_akida.fbz']
 v=np.load(io.BytesIO(z.read(p+'hardware_vectors.npz')),allow_pickle=False);x=v['x'];y=v['soh_true']
 with tempfile.TemporaryDirectory() as td:
  file=P(td)/'model.fbz';file.write_bytes(z.read(p+'model_akida.fbz'))
  model=akida.Model(str(file))
  print(key,[type(l).__name__ for l in model.layers])
  def call(a):return np.array(model.forward(a),copy=True),np.array(model.predict(a),copy=True).reshape(-1)*float(v['y_sd'])+float(v['y_mu'])
  vals=[call(a[None]) for a in x]
  raw,pred=[np.concatenate(g) for g in zip(*vals)]
  rb,pb=call(x)
  d=float(np.max(abs(pred-v['expected_soh'])));mx=float(np.max(abs(pred-pb)))
  exact=bool(np.array_equal(raw,v['expected_integer']) and np.array_equal(rb,raw))
  print(len(x),exact,d,mx)
  (pack/(key+'.fbz')).write_bytes(file.read_bytes());(pack/(key+'.npz')).write_bytes(z.read(p+'hardware_vectors.npz'))
  result.append(dict(layers=[l.to_dict()['parameters'] for l in model.layers],key=key,cell=meta['held_cell'],model_sha256=hist['model_sha256'],sdk=akida.__version__,n=len(x),integer=exact,soh_max=d,batch_max=mx,physical_ref_max=hist['physical_virtual_parity_max'],rmse=float(np.sqrt(np.mean((pred-y)**2))),physical_rmse=hist['rmse'],soh=pred.tolist(),raw=raw.ravel().tolist()))
assert len(result)==6
(out/'fbz_cpu.json').write_text(json.dumps(result,indent=2))
