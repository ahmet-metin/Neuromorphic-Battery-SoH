import subprocess,sys,json,random
from pathlib import Path as P
keys=sorted(json.loads(P('cases.json').read_text()));rng=random.Random(533)
def bad(r):return any(r[h]['raw_diff'] or r[h]['err']>1e-5 for h in ['first','second']) or r['bad'] or r['errors']
def pending(rows):
 for j in range(1,21):
  items=[k for k in keys if sum(r['k']==k for r in rows)<j and (j<=5 or any(bad(r) for r in rows if r['k']==k))]
  if items:return rng.choice(items),j
if __name__=='__main__':
 for phase in ['B','A']:
  if phase=='A':from trial import trial
  path=P(phase+'.jsonl');rows=[json.loads(v) for v in path.read_text().splitlines()] if path.exists() else []
  while job:=pending(rows):
   k,i=job;r=trial(k) if phase=='A' else json.loads(subprocess.check_output([sys.executable,'trial.py',k]))
   r.update(phase=phase,rep=i);rows.append(r)
   with path.open('a') as f:print(json.dumps(r),file=f)
   if len(rows)%20==0:print(phase,len(rows),sum(bool(bad(v)) for v in rows),flush=True)
