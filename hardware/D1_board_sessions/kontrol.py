import bench as b,sys,subprocess as sp,json,fcntl,time,hashlib
from pathlib import Path as P
state=sys.argv[1];assert state in ('attached','detached')
lock=open('job.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert hashlib.sha256(P('bench.py').read_bytes()).hexdigest()=='a321a0071def0e4a0c171d1e176f9b2bc732b5e4eca83fc0f2e81596cd0d3c9a'
for n,h in json.loads((b.p/'sha256.json').read_text()).items():assert hashlib.sha256((b.p/n).read_bytes()).hexdigest()==h
jobs={j+1:r for j,r in enumerate(b.plan['order']) if r and 'D1' in r['model'] and r['mode'] in ('torch','akida')}
assert len(jobs)==20 and len({(r['model'],r['repeat']) for r in jobs.values()})==20
def card():
 pci=sp.check_output(['lspci'],text=True)
 assert ('AKD1000' in pci)==(state=='attached') and P('/dev/akida0').exists()==(state=='attached')
 return pci
root=P('control13')/state;root.mkdir(parents=True,exist_ok=True)
b.write(root/'meta.json',dict(pci=card(),jobs=jobs,state=state,boot=P('/proc/sys/kernel/random/boot_id').read_text(),sync=b.sync()))
for j,r in jobs.items():
 d=root/('%03d'%j);d.mkdir(exist_ok=True)
 if (d/'ok').exists():continue
 for attempt in range(3):
  card();t=d/str(time.time_ns());t.mkdir();print('START',t,r,flush=True)
  rc=sp.run([sys.executable,'-u','bench.py','one',str(j-1),str(t),'main'],timeout=420).returncode
  if rc==0:
   card();(d/'ok').write_text(t.name);break
  if (t/'result.json').exists():raise RuntimeError('inspect')
  time.sleep(3)
 else:raise RuntimeError(j)
print('COMPLETE',state,20)
