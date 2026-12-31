from pathlib import Path as P
import numpy as np,json,statistics as s,hashlib
base=P(__file__).resolve().parent
def read(f):return json.loads(f.read_text(encoding='utf8'))
def check():
 rows=[];summary={};keys=['idle_w','active_w','J','extra_J','total_mj','extra_mj','p50_ms','p95_ms','before_C','max_C','rate']
 for ser in ['Sokulu','Bagli']:
  by={}
  for file in sorted((base/ser).glob('*/result.json')):
   d=file.parent;r=read(file);t=read(d/'telemetry.json');power=t['power'];w=power['active']
   assert r['mode'] in ('akida','torch') and 'D1' in r['model'] and r['index']==int(d.name)
   name=r['model'].split('_')[-1 if r['mode']=='torch' else -2].upper()
   if name=='SNN':name='LIF-SNN'
   with np.load(d/'trace.npz') as z,np.load(base/'pilot'/(r['model']+'.npz')) as v:
    ref=v['expected_soh' if r['mode']=='akida' else 'expected'].ravel()
    assert np.array_equal(ref,z['ref'].ravel()) and len(ref)==11
    n=r['count'];assert len(z['latency_ns'])==n==len(z['soh'])
    assert np.max(abs(z['soh'].ravel()-np.resize(ref,n)))<=1e-5 and r['mismatch']==0
    assert np.allclose(np.percentile(z['latency_ns'],[50,95])*1e-6,[r['p50_ms'],r['p95_ms']])
   assert all(power[k]['kapsama']==1 for k in ['idle','active','post'])
   assert np.allclose(np.diff(t['bounds']),[60,10,120,60],atol=.15)
   idle=(power['idle']['ortalama_w']+power['post']['ortalama_w'])/2
   r.update(J=w['enerji_j'],extra_J=w['enerji_j']-w['sure_sn']*idle,label=name,series=ser)
   assert np.allclose([idle,w['ortalama_w'],1000*r['J']/n,1000*r['extra_J']/n,max(a['temp'] for a in t['rows'])],[r[k] for k in ['idle_w','active_w','total_mj','extra_mj','max_C']])
   rows.append(r);by.setdefault(name,[]).append(r)
  assert len(by)==4 and all(sorted(a['repeat'] for a in g)==[1,2,3,4,5] for g in by.values())
  summary[ser]={k:{'count':sum(a['count'] for a in g),'peak':max(a['max_C'] for a in g),'mean':{h:s.mean(a[h] for a in g) for h in keys},'sd':{h:s.stdev(a[h] for a in g) for h in keys}} for k,g in by.items()}
 pairs=[]
 for a,b in zip(rows[:20],rows[20:]):
  assert all(a[k]==b[k] for k in ['index','model','mode','repeat','version','precision'])
  pairs.append(dict(index=a['index'],model=a['label'],repeat=a['repeat'],detached_minus_attached={k:a[k]-b[k] for k in keys}))
 return dict(summary=summary,runs=rows,pairs=pairs)
if __name__=='__main__':
 data=check()
 if (base/'sonuclar.json').exists():assert read(base/'sonuclar.json')==data
 else:(base/'sonuclar.json').write_text(json.dumps(data,indent=1),encoding='utf8')
 for ser,items in data['summary'].items():
  print(ser,sum(x['count'] for x in items.values()))
  for k,v in items.items():print(k,*[round(v['mean'][h],4) for h in ['idle_w','active_w','total_mj','extra_mj']])
