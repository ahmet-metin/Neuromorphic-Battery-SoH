from pathlib import Path as P
import sys,glob,numpy as np,json,zipfile,hashlib,csv,io,torch
out=P(__file__).resolve().parent
root=P('../SNN_Battery_Health_Estimation_S71').resolve()
zs=[zipfile.ZipFile(f) for f in sorted(glob.glob('04*.zip'))]
idx={n:z for z in zs for n in z.namelist()}
e=zipfile.ZipFile(glob.glob('E33D*.zip')[0]);code=zipfile.ZipFile(glob.glob('03_Kod*.zip')[0])
d=json.loads((out/'checks.json').read_bytes());b={}
for ds,a in [('D1','A'),('D2','fourbin_AD'),('D3','D')]:
 ref=d[ds];b[ds]={}
 for arm in ['ANN','SNN','SNNV4']:
  old=arm=='SNNV4'
  n=ref['ann'].replace('ANNV4','SNNV4') if old else next(n for n in idx if '/E29E2_' in n and n.endswith('/'+ds+'/outer00_seed0/'+a+'__'+arm+'/model.pt'))
  pref=n.rsplit('/',1)[0]+'/'
  def j(name):return json.loads(idx[pref+name].read(pref+name))
  p=ref['ann'].replace('models/outer00_seed0.pt','predictions/outer00_seed0.csv')
  q=n.replace('models/outer00_seed0.pt','predictions/outer00_seed0.csv') if old else pref+'predictions.csv'
  def rows(f):return [(int(t['rpt']),float(t['soh_true'])) for t in csv.DictReader(io.StringIO(idx[f].read(f).decode('utf-8-sig')))]
  eq=rows(p)==rows(q);w=idx[n].read(n);ck=torch.load(io.BytesIO(w),map_location='cpu',weights_only=True)
  extra={}
  if not old:
   pr=j('protocol.json');extra=dict(teacher=pr['teacher'],spec=pr['encoder']['spec'],sha_check=j('result.json')['files']['model.pt']==hashlib.sha256(w).hexdigest(),data=pr['data_sha']==hashlib.sha256((root/'02_Veri/ara/e2'/(ds+'_medium.npz')).read_bytes()).hexdigest())
  b[ds][arm]=dict(file=n,part=idx[n].filename,eq=eq,keys=list(ck)[:6],**extra)
  print(ds,arm,eq,str(list(ck)[:4]),extra,flush=True)
(out/'references.json').write_text(json.dumps(b,indent=2))

