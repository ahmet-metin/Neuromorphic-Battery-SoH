import zipfile,json,hashlib
from pathlib import Path as P
z=zipfile.ZipFile(next(P('..').glob('E33D*.zip')))
a=zipfile.ZipFile(next(P('..').glob('E33D_Flat*/*.zip')))
cases={}
for n in a.namelist():
 if not n.startswith('audit/') or not n.endswith('.json'):continue
 ds,fold,seed,_=P(n).name.split('.')[0].split('_')
 for arm in ['flat','gap']:
  k='_'.join([ds,fold,seed,arm]);p=next(x for x in z.namelist() if f'/full/{ds}/{fold}_{seed}/v1_qml_{arm}_QAT/test/hardware_candidate/bundle.json' in x)
  meta=json.loads(z.read(p));cases[k]=str(meta['held_cell'])
  d=P('models')/k;d.mkdir(parents=True,exist_ok=True)
  for f in ['model_akida.fbz','hardware_vectors.npz','bundle.json']:
   b=z.read(p.replace('bundle.json',f))
   if f!='bundle.json':assert hashlib.sha256(b).hexdigest()==meta['files'][f]
   (d/f).write_bytes(b)
print(cases);assert len(cases)==12
P('cases.json').write_text(json.dumps(cases))
