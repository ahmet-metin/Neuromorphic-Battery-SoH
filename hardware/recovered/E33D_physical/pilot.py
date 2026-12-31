import time,json,subprocess,sys,urllib.request as u
from pathlib import Path as P
import os
from urllib.parse import quote
url=os.environ.get('SNNSOH_TAPO_URL','').rstrip('/')
meter_mac=os.environ.get('SNNSOH_TAPO_MAC','').lower()
meter_name=os.environ.get('SNNSOH_TAPO_NAME','pi5-priz')
meter_query=quote(meter_name,safe='')
if not url or not meter_mac:
 raise SystemExit('Set SNNSOH_TAPO_URL and SNNSOH_TAPO_MAC for the measurement service and meter.')
def get(s=''):
 for i in range(3):
  try:return json.load(u.urlopen(url+s,timeout=4))
  except Exception:
   if i==2:raise
   time.sleep(.3)
def stamp():
 a=get();p=next(x for x in a['prizler'] if x['ad']==meter_name)
 assert p['mac'].lower()==meter_mac and p['yas_sn']<4 and p['guc_w']!=None
 return a['zaman']
def power(k,a,b):
 d=get(f'/seri?priz={meter_query}&bas={a}&son={b}&ornek=1')
 P(k+'.power.json').write_text(json.dumps(d,indent=2))
 print(k,d['n'],d['ortalama_w'],d['kapsama'],flush=True)
import akida,numpy as np
print(akida.__version__,flush=True)
assert akida.__version__=='2.19.3'
a=stamp();time.sleep(10);b=stamp();time.sleep(1.5);power('idle',a,b)
for f in sorted(P('inputs').rglob('bundle.json')):
 m=json.loads(f.read_text());g=f.parts[1];k=g+'_'+m['dataset']+'_'+m['arm']
 cmd=[sys.executable,str(next(P('inputs',g).glob('akd*.py'))),str(f.parent),'--device-index','0','--output',k+'.report.json']+['--diagnostic']
 a=stamp();t=time.monotonic()
 with open(k+'.log','w') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=150)
 elapsed=time.monotonic()-t;b=stamp()
 with open('runs.jsonl','a') as out:print(json.dumps(dict(id=k,start=a,end=b,elapsed=elapsed,rc=r.returncode,cmd=cmd)),file=out)
 time.sleep(1.6);power(k,a,b)
 if r.returncode:print(P(k+'.log').read_text()[-420:],flush=True)

dev=akida.devices()[0]
for f in sorted(P('inputs').rglob('bundle.json')):
 m=json.loads(f.read_text());g=f.parts[1];k=g+'_'+m['dataset']+'_'+m['arm']
 if P(k+'.report.json').exists() and json.loads(P(k+'.report.json').read_text())['parity_pass']:
  x=np.load(f.parent/'hardware_vectors.npz')['x']
  model=akida.Model(str(f.parent/'model_akida.fbz'));model.map(dev,hw_only=True)
  for _ in range(10):model.predict(x[:1])
  a=stamp();t=time.monotonic();i=0
  while time.monotonic()-t<12:
   j=i%len(x);model.predict(x[j:j+1]);i+=1
  dt=time.monotonic()-t;b=stamp()
  del model
  P(k+'.load.json').write_text(json.dumps(dict(count=i,seconds=dt,start=a,end=b)))
  time.sleep(1.6);power(k+'.load',a,b)

