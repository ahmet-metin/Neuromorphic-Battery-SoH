import time,sys,os,json,hashlib,subprocess,urllib.request as u,platform,threading,traceback,fcntl
from pathlib import Path as P
import numpy as np,psutil
clock=time.monotonic
plan=json.loads(P('pilot_protocol.json').read_text())
p=P('pilot');sys.path.insert(0,str(p.resolve()))
def write(f,d):
 t=f.with_suffix('.tmp');t.write_text(json.dumps(d,allow_nan=False,indent=1));t.replace(f)
def api(s=''):
 for i in range(4):
  try:return json.load(u.urlopen('http://aibox.example.invalid/api/tapo'+s,timeout=4))
  except Exception:
   if i==3:raise
   time.sleep(1)
def sync():
 pairs=[]
 for _ in range(3):
  a=clock();data=api();b=clock()
  q=next(v for v in data['prizler'] if v['ad']=='pi5-priz')
  assert q['mac'].lower()=='00:00:00:00:00:00' and q['acik'] and q['guc_w']!=None and q['yas_sn']<4,q
  pairs.append((b-a,data['zaman']-(a+b)/2))
 r,off=min(pairs);assert r<.15
 return [r,off]
def temp():return int(P('/sys/class/thermal/thermal_zone0/temp').read_text())/1000
import re
def pmic():
 a=clock()
 raw=subprocess.check_output(['vcgencmd','pmic_read_adc'],text=True,timeout=1)
 b=clock()
 z={k:float(v) for k,v in re.findall(r'(\w+_[AV])\s+\w+\(\d+\)=([.\d]+)',raw)}
 w={k[:-2]:v*z[k[:-2]+'_V'] for k,v in z.items() if k.endswith('_A')}
 assert len(w)==12
 return dict(mid=(a+b)/2,seconds=b-a,adc=z,watts=w)

def tele(stop,rows):
 proc=psutil.Process();proc.cpu_percent();psutil.cpu_percent()
 while not stop.is_set():
  t=clock();rows.append(dict(t=t,temp=temp(),freq_khz=int(P('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq').read_text()),cpu_pct=proc.cpu_percent(),system_pct=psutil.cpu_percent(),rss_mb=proc.memory_info().rss/1e6,throttle=subprocess.check_output(['vcgencmd','get_throttled'],text=True).strip()))
  rows[-1]["pmic"]=pmic()
  stop.wait(max(.01,1-(clock()-t)))
def one(j,d,smoke):
 meta=plan['order'][j];mode=meta['mode'];name=meta['model'];f=p/(name+('.pt' if mode=='torch' else '.fbz'))
 ts=temp();v=np.load(f.with_suffix('.npz'));x=v['x'];N=len(x)
 if mode=='torch':
  import torch
  from e29_arch import build
  torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
  net=build(x,name.endswith('_SNN'));net.load_state_dict(torch.load(f,map_location='cpu',weights_only=True));net.eval()
  inputs=[torch.from_numpy(z[None]) for z in x];ref=v['expected'];y=v['y'];mu=float(v['mu']);sd=float(v['sd'])
  def run(i):return float((net(inputs[i])*sd+mu).item())
  version=torch.__version__;precision='FP32';ctx=torch.inference_mode()
 else:
  import akida,contextlib
  version=akida.__version__;precision='FBZ uint8';assert version=='2.19.3'
  net=akida.Model(str(f));ref=v['expected_soh'];y=v['soh_true'];mu=float(v['y_mu']);sd=float(v['y_sd'])
  if mode=='chip':
   dev=akida.devices()[0];assert dev.ip_version==akida.IpVersion.v1
   net.map(dev,hw_only=True)
  inputs=[z[None] for z in x]
  def run(i):return float((net.predict(inputs[i])*sd+mu).item())
  ctx=contextlib.nullcontext()
 with ctx:
  warm=run(0)
  if mode!='torch':assert np.array_equal(np.concatenate([net.forward(z).copy() for z in inputs]),v['expected_integer']),'raw'
  pre=np.array([run(i) for i in range(N)])
  assert np.max(abs(pre-ref))<=1e-5, np.max(abs(pre-ref))
  off=sync();rows=[];stop=threading.Event();th=threading.Thread(target=tele,args=(stop,rows),daemon=True);th.start()
  idle,stabilize,act,post=(4,1,5,4) if smoke else (60,10,120,60)
  times=[];values=[];a=clock();time.sleep(idle);b=clock();i=0
  while clock()-b<stabilize:run(i%N);i+=1
  c=clock();i=0
  while clock()-c<act:
   idx=i%N;t=time.perf_counter_ns();value=run(idx);elapsed=time.perf_counter_ns()-t
   times.append(elapsed);values.append(value);i+=1
  end=clock();time.sleep(post);last=clock();stop.set();th.join()
  assert all("pmic" in r for r in rows) and len(rows)>last-a-4
  time.sleep(1.8);off2=sync();assert abs(off2[1]-off[1])<.3,(off,off2)
  def epoch(t):return t+off[1]+(t-a)/(last-a)*(off2[1]-off[1])
  power={}
  for key,t1,t2 in [('idle',a,b),('warm',b,c),('active',c,end),('post',end,last)]:
   z=api(f'/seri?priz=pi5-priz&bas={epoch(t1)}&son={epoch(t2)}&ornek=1')
   if key!='warm':assert z['kapsama']==1 and z['en_buyuk_bosluk_sn']<2.5 and z['n']>=.8*(t2-t1),(key,z['kapsama'],z['n'])
   power[key]=z
  active=[r for r in rows if c+1<=r['t']<end]
  v1=np.array(values);diff=abs(v1-np.resize(ref,i));bad=int(np.count_nonzero(~np.isfinite(diff)|(diff>1e-5)))
  np.savez_compressed(d/'trace.npz',latency_ns=np.array(times),soh=v1,ref=ref,y=y,pre=pre)
  write(d/'telemetry.json',dict(rows=rows,sync=[off,off2],bounds=[a,b,c,end,last],power=power))
  delay=np.array(times)*1e-6;wt=power['active'];w0=(power['idle']['ortalama_w']+power['post']['ortalama_w'])/2
  result=dict(**meta,index=j+1,smoke=smoke,version=version,precision=precision,python=sys.version,platform=platform.platform(),before_C=ts,warm_delta=float(abs(warm-ref[0])),rmse=float(np.mean((pre-y)**2)**.5),mae=float(np.mean(abs(pre-y))),elapsed=end-c,count=i,mismatch=bad,max_error=float(np.max(diff)),mean_ms=delay.mean(),sd_ms=delay.std(ddof=1),p50_ms=np.percentile(delay,50),p95_ms=np.percentile(delay,95),p99_ms=np.percentile(delay,99),max_ms=delay.max(),rate=i/(end-c),idle_w=w0,active_w=wt['ortalama_w'],total_mj=1000*wt['enerji_j']/i,extra_mj=1000*(wt['enerji_j']-w0*wt['sure_sn'])/i,cpu_pct=np.mean([r['cpu_pct'] for r in active]),system_pct=np.mean([r['system_pct'] for r in active]),rss_mb=np.mean([r['rss_mb'] for r in active]),max_C=max(r['temp'] for r in rows),throttling=sorted(set(r['throttle'] for r in rows)))
  write(d/'result.json',result);print(j+1,mode,name,i,bad,round(result['p50_ms'],4),round(w0,3),round(result['active_w'],3),flush=True)
  assert not bad,'reference mismatch'
if __name__=='__main__':
 if sys.argv[1]=='one':one(int(sys.argv[2]),P(sys.argv[3]),sys.argv[4]=='smoke');sys.exit()
 assert sys.argv[1]=='rails' and all((P('main')/('%03d'%i)/'ok').exists() for i in range(1,91)) and 'COMPLETE 90' in P('main.log').read_text()
 lock=open('job.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for n,h in json.loads((p/'sha256.json').read_text()).items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h
 smoke=sys.argv[1]=='smoke';root=P(sys.argv[1]);root.mkdir(exist_ok=True)
 jobs=[next(i for i,m in enumerate(plan['order']) if m['mode']==mode and m['model'].endswith(s)) for mode,s in [('torch','ANN'),('torch','SNN'),('akida','QAT'),('chip','QAT')]] if smoke else range(18)
 for j in jobs:
  dest=root/('%03d'%(j+1))
  if (dest/'ok').exists():continue
  dest.mkdir(exist_ok=True)
  for rep in range(3):
   trial=dest/str(time.time_ns());trial.mkdir()
   print('START',j+1,trial,flush=True)
   r=subprocess.run([sys.executable,'-u',__file__,'one',str(j),str(trial),sys.argv[1]],timeout=420)
   if r.returncode==0:
    (dest/'ok').write_text(trial.name);break
   if (trial/'result.json').exists():raise RuntimeError('active deviation: inspect')
   time.sleep(3)
  else:raise RuntimeError(str(j))
 print('COMPLETE',len(jobs),flush=True)

