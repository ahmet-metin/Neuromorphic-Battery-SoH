import numpy as np,akida,time,platform,sys,subprocess,json,hashlib
from pathlib import Path as P
from ic import ignecik_ic
import e33d_encoder as E
clock=time.perf_counter_ns
def status():return [subprocess.check_output(['vcgencmd',k],text=True).strip() for k in ['measure_temp','get_throttled']]
def read(f):
 with np.load(f) as a:return a['v'],a['q'],a['cy']
def trial(ds,arm):
 name=f'E33D_{ds}_v1_qml_{arm}_QAT';p=P('../pilot')/name
 z=np.load(p.with_suffix('.npz'));X=z['x'];N=len(X);ref=z['expected_soh'];mu=float(z['y_mu']);sd=float(z['y_sd'])
 enc=json.loads(P(ds+arm+'.json').read_text())
 net=akida.Model(str(p.with_suffix('.fbz')));net.map(akida.devices()[0],hw_only=True)
 net.predict(X[:1]);assert np.array_equal(np.concatenate([net.forward(u[None]).copy() for u in X]),z['expected_integer'])
 files=[f'{ds}_{i}.npz' for i in range(N)]
 args=(*E.WINDOWS[ds],dict(D1=.005,D2=.00074,D3=.0012)[ds])
 rc,rm,*_=ignecik_ic(*read(files[0])[:2],*args);rc=rc[None];rm=rm[None].astype(bool)
 def run(i):
  t0=clock();v,q,cy=read(files[i]);t1=clock()
  c,m,*_=ignecik_ic(v,q,*args);t2=clock()
  b=dict(c=c[None].astype(float),m=m[None].astype(bool),r=rc,rm=rm,cy=cy)
  spec=enc['spec'];planes,names,Xs,sn=E.feature_arrays(b,ds,spec)
  t3=clock()
  L=250;v=np.zeros((1,5,L));m=np.zeros((1,5,L),bool);pos=0
  for (a,bb),(avg,std,avail) in zip(planes,enc['plane_stats']):
   bb=bb&avail;v[:,pos]=np.where(bb,np.clip((a-avg)/std,-3,3),0);m[:,pos]=bb;pos+=1
  if Xs is not None:
   for j,sec in enumerate(E.sections(L,Xs.shape[1])):
    avg,std,avail=enc['scalar_stats'][j];ok=np.isfinite(Xs[:,j])&avail;v[:,pos,sec]=np.where(ok,np.clip((Xs[:,j]-avg)/std,-3,3),0)[:,None];m[:,pos,sec]=ok[:,None]
  t4=clock()
  if spec[0]=='fourbin_repeated':v[:]=v[:,0:1];m[:]=m[:,0:1]
  grid=np.linspace(-1,1,L)[None,None,:]*m
  x=np.stack([(v+3)*255/6,m*255,(grid+1)*127.5],axis=-1);t5=clock()
  u=np.ascontiguousarray(np.rint(x).astype(np.uint8)[:,:,E.IDX,:]);t6=clock()
  raw=net.predict(u);t7=clock();out=float((raw*sd+mu).item());t8=clock()
  assert np.array_equal(u[0],X[i]),(name,i)
  assert abs(out-ref[i])<=1e-5,(name,i,out,ref[i])
  return [i,out,float(ref[i]),t0,t1,t2,t3,t4,t5,t6,t7,t8]
 for i in range(N):run(i)
 print(name,'verified',N,flush=True)
 before=status();rows=[run(j%N) for j in range(((999//N)+1)*N)]
 obj=dict(name=name,rows=rows,before=before,after=status(),python=sys.version,os=platform.platform(),sdk=akida.__version__,numpy=np.__version__,sha={ext:hashlib.sha256(p.with_suffix(ext).read_bytes()).hexdigest() for ext in ['.fbz','.npz']})
 P(ds+arm+'.result').write_text(json.dumps(obj));print(name,len(rows),flush=True)
for ds,arm in [('D2','gap'),('D1','flat'),('D3','gap'),('D2','flat'),('D1','gap'),('D3','flat')]:trial(ds,arm)
print('COMPLETE')
