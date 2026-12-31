import sys,subprocess,random,json,glob
if len(sys.argv)==1:
 files=sorted(glob.glob('pilot/E33D*.fbz'));assert len(files)==6
 rng=random.Random(761)
 with open('resources09.jsonl','x') as out:
  for j in range(5):
   rng.shuffle(files)
   for f in files:
    v=subprocess.check_output([sys.executable,__file__,f],text=True);r=json.loads(v);r['repeat']=j+1
    print(json.dumps(r),file=out,flush=True);print(j+1,f,flush=True)
 sys.exit()
import akida,numpy as np,psutil,time,hashlib,platform,io,contextlib
from pathlib import Path
f=Path(sys.argv[1]);z=np.load(f.with_suffix('.npz'));x=z['x'];ref=z['expected_soh'].ravel();mu=float(z['y_mu']);sd=float(z['y_sd'])
d=akida.devices()[0];p=psutil.Process();rss=lambda:p.memory_info().rss
t=time.perf_counter_ns
b=rss();a=t();m=akida.Model(str(f));l=t()-a;u=rss();a=t();m.map(d,hw_only=True);mp=t()-a;v=rss()
a=t();m.predict(x[:1]);prime=t()-a;w=rss()
cl=[];errs=[];ram=[]
for i,y in enumerate(ref):
 h=float((m.predict(x[i:i+1])*sd+mu).item());errs.append(abs(h-float(y)));cl.append([m.statistics.inference_clk,m.statistics.program_clk]);ram.append(rss())
assert max(errs)<=1e-5
buf=io.StringIO()
with contextlib.redirect_stdout(buf):m.summary()
layers=[dict(name=k.name,dims=k.output_dims,bits=[k.input_bits,k.parameters.weights_bits,k.parameters.act_bits],variables={n:list(k.get_variable(n).shape) for n in k.get_variable_names()},macs=k.macs) for k in m.layers]
print(json.dumps(dict(name=f.stem,sha=hashlib.sha256(f.read_bytes()).hexdigest(),size=f.stat().st_size,load_ns=l,map_ns=mp,prime_ns=prime,rss=[b,u,v,w],ram=ram,clocks=cl,errors=errs,summary=buf.getvalue(),external=m.external_memory_size,components={str(k):v for k,v in m.component_count.items()},layers=layers,macs=m.macs,sdk=akida.__version__,python=sys.version,os=platform.platform(),stats=[k for k in dir(m.statistics) if not k.startswith('_')]),allow_nan=False))
