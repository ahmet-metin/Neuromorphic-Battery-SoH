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
import traceback,os
root=P.cwd();files=sorted((root/'inputs').glob('*/bundle.json'));assert len(files)==174
P('out').mkdir(exist_ok=True);os.chdir('out')
def save(n,d):P(n).write_text(json.dumps(d))
def meter(k,a,b):
 time.sleep(1.6)
 d=get(f'/seri?priz={meter_query}&bas={a}&son={b}&ornek=1')
 assert d['kapsama']==1 and d['n']>=10 and all(x[1]!=None for x in d['ornekler']),d
 save(k+'.power.json',d);print(k,d['n'],d['ortalama_w'],flush=True)
for f in files:
 k=f.parent.name
 if P(k+'.report.json').exists():continue
 cmd=[sys.executable,str(root/'akd1000_e33d_run.py'),str(f.parent),'--device-index','0','--diagnostic','--output',k+'.report.json']
 with open(k+'.log','w') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=100)
 print('check',k,r.returncode,flush=True)
 if r.returncode:print(P(k+'.log').read_text()[-400:],flush=True)
dev=akida.devices()[0]
for f in files:
 k=f.parent.name
 if P(k+'.load.power.json').exists():continue
 if not P(k+'.report.json').exists() or not json.loads(P(k+'.report.json').read_text())['parity_pass']:continue
 base=k[:2]+'.idle'
 if not P(base+'.power.json').exists():
  a=stamp();time.sleep(10);meter(base,a,stamp())
 for attempt in range(3):
  try:
   x=np.load(f.parent/'hardware_vectors.npz')['x']
   model=akida.Model(str(f.parent/'model_akida.fbz'));model.map(dev,hw_only=True)
   for _ in range(10):model.predict(x[:1])
   a=stamp();t=time.monotonic();i=0
   while time.monotonic()-t<12:
    j=i%len(x);model.predict(x[j:j+1]);i+=1
   dt=time.monotonic()-t;del model;b=stamp()
   assert abs(b-a-dt)<.25
   save(k+'.load.json',dict(count=i,seconds=dt,start=a,end=b))
   meter(k+'.load',a,b);break
  except Exception:traceback.print_exc();time.sleep(3)
print('FINISHED',len(list(P('.').glob('*.load.power.json'))),flush=True)

