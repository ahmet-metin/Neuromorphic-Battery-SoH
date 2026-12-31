from bench_rails import *
import random,torch,akida
from e29_arch import build
lock=open('job.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
root=P('match10');root.mkdir()
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
models={}
def load(name):
 f=p/name;z=np.load(f.with_suffix('.npz'));x=z['x'];ann=name=='D1_SNN'
 net=build(x,True) if ann else akida.Model(str(f.with_suffix('.fbz')))
 if ann:
  net.load_state_dict(torch.load(f.with_suffix('.pt'),map_location='cpu',weights_only=True));net.eval()
 else:net.map(akida.devices()[0],hw_only=True)
 mu,sd=[float(z[a]) for a in (('mu','sd') if ann else ('y_mu','y_sd'))]
 ref=z['expected' if ann else 'expected_soh'].ravel()
 ins=[torch.from_numpy(q[None]) if ann else q[None] for q in x]
 def run(i):return float(((net(ins[i]) if ann else net.predict(ins[i]))*sd+mu).item())
 run(0)
 for i in range(len(ref)):assert abs(run(i)-ref[i])<=1e-5
 return run,ref
models['SNN']=load('D1_SNN');models['FLAT']=load('E33D_D1_v1_qml_flat_QAT')
write(root/'info.json',dict(torch=torch.__version__,akida=akida.__version__,os=platform.platform(),python=sys.version))
def wait(t):
 dt=t-clock()
 if dt>0:time.sleep(dt)
def phase(key,blocks,hz=0,model=None):
 print('START',key,flush=True);rng=random.Random(106+int(key[0]));sync1=sync();rows=[];pred=[];bounds=[];temps=[]
 def sample():
  for start,end,kind in bounds:
   if kind=='off':continue
   due=start
   while due<end:
    wait(due)
    if clock()>=end:break
    rows.append(pmic())
    due=clock() if kind=='fast' else max(clock(),due+rng.uniform(.16,.24))
 t0=clock()+.2;t=t0
 for sec,kind in blocks:bounds.append([t,t+sec,kind]);t+=sec
 th=threading.Thread(target=sample);th.start()
 for a,b,kind in bounds:
  wait(a);temps.append([clock(),temp(),subprocess.check_output(['vcgencmd','get_throttled'],text=True).strip()])
  if hz:
   run,ref=models[model]
   for j in range(round((b-a)*hz)):
    target=a+j/hz;wait(target);idx=j%len(ref);s=clock()
    if kind=='active':
     val=run(idx);last=clock();pred.append([s,target,last-s,idx,val,float(ref[idx])])
  wait(b)
 th.join();time.sleep(2.3);sync2=sync()
 def epoch(x):return x+sync1[1]+(x-t0)/(t-t0)*(sync2[1]-sync1[1])
 data=dict(key=key,sync=[sync1,sync2],bounds=bounds,temps=temps,rows=rows,pred=pred,hz=hz,model=model)
 write(root/(key+'.json'),data)
 for j in range(3):
  power=api(f'/seri?priz=pi5-priz&bas={epoch(t0)}&son={epoch(t)}&ornek=1')
  if power['kapsama']==1:break
  time.sleep(2)
 data['power']=power;write(root/(key+'.json'),data)
 print('DONE',key,len(rows),len(pred),power['kapsama'],power['en_buyuk_bosluk_sn'],flush=True)
 assert len(rows)>0 and all(abs(z[4]-z[5])<=1e-5 for z in pred)

seq='CAACACCA'
jobs=[('SNN',seq),('FLAT',seq.translate(str.maketrans('AC','CA'))),('FLAT',seq),('SNN',seq.translate(str.maketrans('AC','CA')))]
write(root/'protocol.json',dict(jobs=jobs,settle_s=120,window_s=30,hz=10,primary='all adjacent active minus control pairs; only planned settling excluded'))
for i,(name,order) in enumerate(jobs,1):
 phase(str(i)+'_'+name,[(120,'settle')]+[(30,'active' if k=='A' else 'sham') for k in order],10,name)
print('COMPLETE')

