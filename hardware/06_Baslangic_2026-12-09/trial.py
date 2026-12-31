import akida,numpy as np,sys,time,json,hashlib,os
from pathlib import Path as P
def trial(k):
 d=P('models')/k;meta=json.loads((d/'bundle.json').read_text())
 for f in ['model_akida.fbz','hardware_vectors.npz']:assert hashlib.sha256((d/f).read_bytes()).hexdigest()==meta['files'][f]
 z=np.load(d/'hardware_vectors.npz');x=z['x'];ref=z['expected_integer'].ravel();y=z['expected_soh'].ravel();sd=float(z['y_sd']);mu=float(z['y_mu'])
 dev=akida.devices()[0];assert dev.ip_version==akida.IpVersion.v1 and akida.__version__=='2.19.3'
 t=time.perf_counter_ns;uptime=float(P('/proc/uptime').read_text().split()[0]);a=t();m=akida.Model(str(d/'model_akida.fbz'));b=t();m.map(dev,hw_only=True);c=t()
 one=m.forward(x[:1]).copy();e=t();two=m.forward(x[:1]).copy();f=t()
 l=m.layers[-1];step=float(l.get_variable('act_step').item());th=int(l.get_variable('threshold').item())
 def convert(v):return ((v.astype(np.float32)-th)/step*sd+mu).ravel()
 def check(v):
  h=float(convert(v)[0]);return dict(raw=int(v.item()),soh=h,raw_diff=abs(int(v.item())-int(ref[0])),err=abs(h-float(y[0])))
 first=check(one);second=check(two);g=t()
 raw=np.concatenate([m.forward(u[None]).copy() for u in x]).ravel()
 pred=(m.predict(x)*sd+mu).ravel();delta=float(max(abs(convert(ref)-y)));assert delta<=1e-5,delta
 return dict(k=k,boot=P('/proc/sys/kernel/random/boot_id').read_text().strip(),pid=os.getpid(),uptime=uptime,cell=meta['held_cell'],sdk=akida.__version__,timing_ms=[(b-a)/1e6,(c-b)/1e6,(e-c)/1e6,(f-e)/1e6,(g-a)/1e6],first=first,second=second,reference=[int(ref[0]),float(y[0])],step=step,threshold=th,ref_conversion=delta,raw=raw.tolist(),soh=pred.tolist(),bad=int(sum(raw!=ref)),errors=int(sum(abs(pred-y)>1e-5)),max_error=float(max(abs(pred-y))),n=len(x))
if __name__=='__main__':print(json.dumps(trial(sys.argv[1]),allow_nan=False))
