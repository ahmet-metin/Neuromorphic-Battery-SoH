"""Run on host with installed AKD1000 driver and MetaTF, NOT on Colab.
Example: python akida1_hardware.py /path/to/v1_adapted_QAT --device-index 0
No power/energy claim; records real device prediction and inference-only timing.
"""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import akida

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('arm_dir',type=Path);p.add_argument('--device-index',type=int);p.add_argument('--output',type=Path,default=Path('akd1000_physical_report.json'));a=p.parse_args()
 devices=akida.devices();print('Detected devices:',devices)
 if a.device_index is None:print('Use --device-index after identifying the AKD1000. No mapping performed.');return
 assert 0<=a.device_index<len(devices),'No matching device';dev=devices[a.device_index]
 assert dev.ip_version==akida.IpVersion.v1,('Not Akida v1',dev.ip_version)
 root=a.arm_dir;r=json.loads((root/'result.json').read_text());assert r['row']['status']=='complete' and r['row']['arm'].startswith('v1_')
 for name,h in r['files'].items():assert sha(root/name)==h,('Integrity failure',name)
 with np.load(root/'hardware_vectors.npz',allow_pickle=False) as z:x=z['x'];expected=z['expected_soh'];y=z['soh_true'];mu=float(z['y_mu']);sd=float(z['y_sd'])
 assert x.dtype==np.uint8
 m=akida.Model(str(root/'model_akida.fbz'));m.map(dev,hw_only=True);m.summary()
 def run(xx):return np.asarray(m.predict(xx)).ravel()*sd+mu
 pred=run(x);single=np.array([run(x[i:i+1])[0] for i in range(len(x))]);assert pred.shape==expected.shape and np.isfinite(pred).all() and np.isfinite(single).all()
 for _ in range(10):run(x[:1])
 times=[]
 for _ in range(100):t=time.perf_counter_ns();run(x[:1]);times.append((time.perf_counter_ns()-t)/1e6)
 delta=float(max(np.max(abs(pred-expected)),np.max(abs(single-expected)),np.max(abs(pred-single))))
 report={'physical_chip_used':True,'hardware_target':'Akida v1','device':str(dev),'device_index':a.device_index,'akida_version':akida.__version__,'arm':r['row']['arm'],'dataset':r['row']['dataset'],'fold':r['row']['fold'],'seed':r['row']['seed'],'model_sha256':sha(root/'model_akida.fbz'),'n':len(y),'physical_rmse':float(np.sqrt(np.mean((pred-y)**2))),'virtual_rmse':r['row']['rmse'],'physical_virtual_parity_max':delta,'parity_pass':delta<=1e-5,'inference_only_median_ms':float(np.median(times)),'inference_only_p95_ms':float(np.percentile(times,95)),'power_energy_measured':False,'includes_encoding':False,'repetitions':100}
 if a.output.exists():raise FileExistsError(a.output)
 a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
