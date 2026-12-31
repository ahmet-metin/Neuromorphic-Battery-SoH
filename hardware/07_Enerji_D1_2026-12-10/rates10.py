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
def tele(stop,rows):
 proc=psutil.Process();proc.cpu_percent();psutil.cpu_percent()
 while not stop.is_set():
  t=clock();rows.append(dict(t=t,temp=temp(),freq_khz=int(P('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq').read_text()),cpu_pct=proc.cpu_percent(),system_pct=psutil.cpu_percent(),rss_mb=proc.memory_info().rss/1e6,throttle=subprocess.check_output(['vcgencmd','get_throttled'],text=True).strip()))
  stop.wait(max(.01,1-(clock()-t)))
def one(j,d,smoke):
 meta=jobs[j];mode=meta['mode'];name=meta['model'];f=p/(name+('.pt' if mode=='torch' else '.fbz'))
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
  hz=meta['hz'];idle,stabilize,act,post=60,10,1800 if hz<1 else 120,60
  times=[];values=[];a=clock();time.sleep(idle);b=clock();i=0
  def wait(t):
   left=t-clock()
   if left>0:time.sleep(left)
  for i in range(max(1,int(stabilize*hz))):
   wait(b+i/hz);run(i%N)
  wait(b+stabilize);c=clock();starts=[]
  for i in range(round(act*hz)):
   target=c+i/hz;wait(target);idx=i%N;starts.append(clock()-c)
   t=time.perf_counter_ns();value=run(idx);elapsed=time.perf_counter_ns()-t
   times.append(elapsed);values.append(value)
  i=len(times);wait(c+act)
  end=clock();time.sleep(post);last=clock();stop.set();th.join()
  assert len(rows)>last-a-4
  time.sleep(1.8);off2=sync();assert abs(off2[1]-off[1])<.3,(off,off2)
  def epoch(t):return t+off[1]+(t-a)/(last-a)*(off2[1]-off[1])
  power={}
  for key,t1,t2 in [('idle',a,b),('warm',b,c),('active',c,end),('post',end,last)]:
   z=api(f'/seri?priz=pi5-priz&bas={epoch(t1)}&son={epoch(t2)}&ornek=1')
   if key!='warm':assert z['kapsama']==1 and z['en_buyuk_bosluk_sn']<2.5 and z['n']>=.8*(t2-t1),(key,z['kapsama'],z['n'])
   power[key]=z
  active=[r for r in rows if c+1<=r['t']<end]
  v1=np.array(values);diff=abs(v1-np.resize(ref,i));bad=int(np.count_nonzero(~np.isfinite(diff)|(diff>1e-5)))
  np.savez_compressed(d/'trace.npz',start_s=np.array(starts),latency_ns=np.array(times),soh=v1,ref=ref,y=y,pre=pre)
  write(d/'telemetry.json',dict(rows=rows,sync=[off,off2],bounds=[a,b,c,end,last],power=power))
  delay=np.array(times)*1e-6;wt=power['active'];w0=(power['idle']['ortalama_w']+power['post']['ortalama_w'])/2
  result=dict(**meta,index=j+1,smoke=smoke,version=version,precision=precision,python=sys.version,platform=platform.platform(),before_C=ts,warm_delta=float(abs(warm-ref[0])),rmse=float(np.mean((pre-y)**2)**.5),mae=float(np.mean(abs(pre-y))),elapsed=end-c,count=i,mismatch=bad,max_error=float(np.max(diff)),mean_ms=delay.mean(),sd_ms=delay.std(ddof=1),p50_ms=np.percentile(delay,50),p95_ms=np.percentile(delay,95),p99_ms=np.percentile(delay,99),max_ms=delay.max(),rate=i/(end-c),idle_w=w0,active_w=wt['ortalama_w'],total_mj=1000*wt['enerji_j']/i,extra_mj=1000*(wt['enerji_j']-w0*wt['sure_sn'])/i,cpu_pct=np.mean([r['cpu_pct'] for r in active]),system_pct=np.mean([r['system_pct'] for r in active]),rss_mb=np.mean([r['rss_mb'] for r in active]),max_C=max(r['temp'] for r in rows),throttling=sorted(set(r['throttle'] for r in rows)))
  write(d/'result.json',result);print(j+1,mode,name,i,bad,round(result['p50_ms'],4),round(w0,3),round(result['active_w'],3),flush=True)
  assert max(np.array(starts)-np.arange(i)/hz)<1/hz and not bad,'reference mismatch'

import random
models=[x for x in plan['order'][:18] if 'D1' in x['model'] and x['mode']!='akida']
assert len(models)==4
rng=random.Random(610)
jobs=[]
for hz in [10,1,1/60]:
 rng.shuffle(models);jobs.extend([dict(x,hz=hz,repeat=1) for x in models])
if __name__=='__main__':
 if len(sys.argv)>1:one(int(sys.argv[1]),P(sys.argv[2]),False);sys.exit()
 lock=open('job.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for n,h in json.loads((p/'sha256.json').read_text()).items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h
 root=P('rates10');root.mkdir(exist_ok=True);write(root/'jobs.json',jobs)
 for j,job in enumerate(jobs):
  dest=root/('%02d'%(j+1));dest.mkdir(exist_ok=True)
  if (dest/'ok').exists():continue
  for attempt in range(3):
   d=dest/str(time.time_ns());d.mkdir();print('START',j+1,job,flush=True)
   ret=subprocess.run([sys.executable,'-u',__file__,str(j),str(d)],timeout=2100)
   if ret.returncode==0:(dest/'ok').write_text(d.name);break
   if (d/'result.json').exists():raise RuntimeError('inspect')
   time.sleep(4)
  else:raise RuntimeError(j)
 print('COMPLETE',flush=True)
