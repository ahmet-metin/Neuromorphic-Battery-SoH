from pathlib import Path
b=next(Path('..').glob('02_CPU*/rpi_check/bench.py')).read_text()
b=b[:b.index('if __name__')]
b=b.replace("meta=plan['order'][j]","meta=jobs[j]").replace("idle,stabilize,act,post=(4,1,5,4) if smoke else (60,10,120,60)","hz=meta['hz'];idle,stabilize,act,post=60,10,1800 if hz<1 else 120,60")
i=b.index('  while clock()-b');j=b.index('  end=clock()',i)
b=b[:i]+"""  def wait(t):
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
"""+b[j:]
b=b.replace('latency_ns=np.array(times)','start_s=np.array(starts),latency_ns=np.array(times)').replace("assert not bad,","assert max(np.array(starts)-np.arange(i)/hz)<1/hz and not bad,")
b+="""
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
"""
Path('rates10.py').write_text(b)
