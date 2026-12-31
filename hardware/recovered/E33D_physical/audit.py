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
import akd1000_e33d_run as runner
P('audit').mkdir();os.chdir('audit')
def save(n,d):P(n).write_text(json.dumps(d))
def meter(k,a,b):
 time.sleep(1.6)
 d=get(f'/seri?priz={meter_query}&bas={a}&son={b}&ornek=1')
 assert d['kapsama']==1 and d['n']>=10 and all(x[1]!=None for x in d['ornekler']),d
 save(k+'.power.json',d);print(k,d['n'],d['ortalama_w'],flush=True)
dev=akida.devices()[0]
for f in files:
 k=f.parent.name
 if P(k+'.load.power.json').exists():continue
 if json.loads((root/'out'/(k+'.report.json')).read_text())['parity_pass']:continue
 base=k[:2]+'.idle'
 if not P(base+'.power.json').exists():
  a=stamp();time.sleep(10);meter(base,a,stamp())
 for attempt in range(3):
  try:
   m,v=runner.load_bundle(f.parent,True);x=v['x']
   model=akida.Model(str(f.parent/'model_akida.fbz'));model.map(dev,hw_only=True)
   out=[]
   for _ in range(3):
    raw=np.asarray(model.forward(x));single=np.concatenate([np.asarray(model.forward(z[None])) for z in x])
    pred=lambda xx:np.asarray(model.predict(xx)).reshape(-1)*float(v['y_sd'])+float(v['y_mu'])
    q=runner.check_predictions(raw,pred(x),single,np.concatenate([pred(z[None]) for z in x]),v['expected_integer'],v['expected_soh'])
    for name,y in [('batch',raw),('single',single)]:
     delta=y.astype(np.int64)-v['expected_integer'].astype(np.int64)
     q[name]=dict(mismatches=int(np.count_nonzero(delta)),max_abs=int(np.abs(delta).max()),total=int(y.size),indices=np.argwhere(delta).tolist(),observed=y.tolist(),expected=v['expected_integer'].tolist())
    out.append(q)
   save(k+'.audit.json',out);print(k,[(e['batch']['mismatches'],e['single']['mismatches'],e['physical_virtual_parity_max']) for e in out])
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

