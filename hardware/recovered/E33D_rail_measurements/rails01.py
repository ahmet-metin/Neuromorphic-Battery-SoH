import time,json,subprocess,sys,urllib.request as u,random,traceback,os,re
from pathlib import Path as P
clock=time.monotonic
if sys.argv[1:]==['adc']:
 while True:
  t=clock();s=subprocess.check_output(['vcgencmd','pmic_read_adc'],text=True);b=clock()
  vals={k:float(n) for k,n in re.findall(r'(\w+_[AV])\s+\w+\(\d+\)=([0-9.]+)',s)}
  print(json.dumps([t,b,vals]),flush=True);time.sleep(max(0,.2-clock()+t))
import akida,numpy as np
from akd1000_e33d_run import load_bundle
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

assert akida.__version__=='2.19.3'
dev=akida.devices()[0];assert dev.ip_version==akida.IpVersion.v1
print('SDK',akida.__version__,dev.ip_version,stamp(),flush=True)
data=json.loads(P('rails_index.json').read_text());order=sorted(data);random.Random(761).shuffle(order)
dest=P('rails01');dest.mkdir(exist_ok=True)
def sync():
 samples=[]
 for _ in range(3):
  a=clock();z=stamp();b=clock();samples.append((b-a,z-(a+b)/2))
 r,offset=min(samples);assert r<.15
 return r,offset
def execute(k,trial):
 info=data[k];p=P('inputs')/k
 if info['pilot']:p=P.home()/'e33cd_20261207_01/inputs/E33D'/info['path'].split('/full/')[1].rsplit('/',1)[0]
 m,v=load_bundle(p,True);assert m['files']==info['meta']['files']
 model=akida.Model(str(p/'model_akida.fbz'));model.map(dev,hw_only=True)
 x=v['x'];mu=float(v['y_mu']);sd=float(v['y_sd'])
 warm=model.predict(x[:1]).copy().reshape(-1)*sd+mu
 def check():
  raw=model.forward(x).copy();pred=model.predict(x).copy().reshape(-1)*sd+mu
  return [int(np.count_nonzero(raw!=v['expected_integer'])),float(np.max(abs(pred-v['expected_soh'])))]
 pre=check();assert pre[0]==0 and pre[1]<=1e-5,pre
 for i in range(10):model.predict(x[:1])
 f=dest/(k+'.'+str(trial)+'.adc')
 with f.open('w') as out:
  proc=subprocess.Popen([sys.executable,__file__,'adc'],stdout=out)
  try:
   r,off=sync()
   time.sleep(3);a=clock();time.sleep(9);b=clock()
   def load(seconds):
    start=clock();n=0
    while clock()-start<seconds:
     j=n%len(x);model.predict(x[j:j+1]);n+=1
    return start,clock(),n
   load(3);c,d,n=load(12)
   time.sleep(1.65);r2,off2=sync()
  finally:proc.terminate();proc.wait()
 assert abs(off-off2)<.12,(off,off2)
 post=check();assert post[0]==0 and post[1]<=1e-5,post
 rows=list(map(json.loads,f.read_text().splitlines()))
 def phase(t0,t1):
  meter=get(f'/seri?priz={meter_query}&bas={t0+off}&son={t1+off}&ornek=1')
  assert meter['kapsama']==1 and meter['n']>=7 and meter['en_buyuk_bosluk_sn']<2.5,meter
  sel=[s for s in rows if s[0]>=t0 and s[1]<=t1]
  ts=[(l+h)/2 for l,h,w in sel];assert max(np.diff([t0]+ts+[t1]))<.55
  weights=np.diff([t0]+[(l+h)/2 for l,h in zip(ts,ts[1:])]+[t1])/(t1-t0)
  rails={q[:-2]:float(np.dot(weights,[w[q]*w[q[:-2]+'_V'] for _,_,w in sel])) for q in sel[0][2] if q.endswith('_A')}
  assert len(rails)==12,rails
  return dict(start=t0,end=t1,meter=meter,rails=rails,pmic=sum(rails.values()),samples=len(sel))
 idle=phase(a,b);active=phase(c,d)
 res=dict(k=k,n=n,idle=idle,active=active,sync=[r,off,r2,off2],warm_delta=float(abs(warm[0]-v['expected_soh'][0])),pre=pre,post=post,adc=f.name,throttle=subprocess.getoutput('vcgencmd get_throttled'))
 (dest/(k+'.json')).write_text(json.dumps(res))
 print(k,n,round(active['pmic']-idle['pmic'],3),active['meter']['ortalama_w']-idle['meter']['ortalama_w'],flush=True)
for k in order:
 if (dest/(k+'.json')).exists():continue
 for trial in range(3):
  try:execute(k,trial);break
  except Exception:traceback.print_exc();time.sleep(2)
 else:raise RuntimeError(k)
print('FINISHED',len(list(dest.glob('*.json'))),flush=True)
