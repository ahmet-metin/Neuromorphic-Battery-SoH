"""Physical AKD1000 replay / encoded inference. No virtual fallback, no energy claim."""
import argparse, hashlib, json, time, sys
from pathlib import Path
import numpy as np

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_bundle(root, diagnostic=False):
    root=Path(root); m=json.loads((root/'bundle.json').read_text())
    assert m['schema']=='snnsoh-akd1000-v1' and m['target']=='Akida v1'
    assert m['status'] in ('diagnostic_training_only','strict_pilot_candidate','validated_release','evaluation_candidate','all_data_refit_candidate')
    if m['status'] in ('diagnostic_training_only','evaluation_candidate','all_data_refit_candidate') and not diagnostic: raise RuntimeError('Use --diagnostic explicitly; no held-cell validation')
    if m['status']!='validated_release' and m.get('production_ready'): raise ValueError('Invalid release claim')
    assert {'model_akida.fbz','hardware_vectors.npz','encoder.json'}<=set(m['files'])
    for n,h in m['files'].items():
        assert Path(n).name==n and sha(root/n)==h,('Integrity error',n)
    with np.load(root/'hardware_vectors.npz',allow_pickle=False) as z: v={k:z[k] for k in z.files}
    x=v['x']; assert x.dtype==np.uint8 and x.ndim==4 and list(x.shape[1:])==m['input_shape'] and len(x)>0
    assert v['expected_integer'].shape[0]==len(x) and np.issubdtype(v['expected_integer'].dtype,np.integer)
    for k in ('expected_soh','soh_true'):assert v[k].shape==(len(x),) and np.isfinite(v[k]).all()
    assert np.isfinite(v['y_mu']) and np.isfinite(v['y_sd']) and float(v['y_sd'])>0
    return m,v

def check_predictions(raw,pred,single_raw,single,expected_raw,expected_soh,tol=1e-5):
    assert raw.shape==single_raw.shape==expected_raw.shape and pred.shape==single.shape==expected_soh.shape
    assert all(np.isfinite(a).all() for a in (raw,pred,single_raw,single,expected_raw,expected_soh))
    integer_equal=bool(np.array_equal(raw,expected_raw) and np.array_equal(single_raw,expected_raw))
    delta=float(max(np.max(abs(pred-expected_soh)),np.max(abs(single-expected_soh)),np.max(abs(pred-single))))
    return dict(integer_exact=integer_equal,physical_virtual_parity_max=delta,parity_pass=integer_equal and delta<=tol)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('bundle',type=Path,nargs='?');p.add_argument('--list-devices',action='store_true');p.add_argument('--device-index',type=int);p.add_argument('--diagnostic',action='store_true');p.add_argument('--output',type=Path,default=Path('akd1000_report.json'));p.add_argument('--encoded-input',type=Path);p.add_argument('--ic-input',type=Path);p.add_argument('--experimental-inference',action='store_true');p.add_argument('--predictions-out',type=Path,default=Path('akd1000_predictions.npy'));p.add_argument('--repetitions',type=int,default=100);a=p.parse_args()
    import akida
    devices=akida.devices();print('Physical devices:',devices)
    if a.list_devices:return
    assert a.bundle is not None and a.device_index is not None and 0<=a.device_index<len(devices),'Select a physical device explicitly'
    assert a.repetitions>=20 and not a.output.exists()
    assert not (a.encoded_input and a.ic_input)
    if a.encoded_input or a.ic_input:assert not a.predictions_out.exists()
    dev=devices[a.device_index];assert dev.ip_version==akida.IpVersion.v1,('Not v1',dev.ip_version)
    meta,v=load_bundle(a.bundle,a.diagnostic);x=v['x'];mu=float(v['y_mu']);sd=float(v['y_sd']);y=v['soh_true']
    model=akida.Model(str(a.bundle/'model_akida.fbz'));model.map(dev,hw_only=True);model.summary()
    def run(xx):return np.asarray(model.predict(xx)).reshape(-1)*sd+mu
    raw=np.asarray(model.forward(x));pred=run(x);single_raw=np.concatenate([np.asarray(model.forward(z[None])) for z in x]);single=np.concatenate([run(z[None]) for z in x])
    check=check_predictions(raw,pred,single_raw,single,v['expected_integer'],v['expected_soh'])
    for _ in range(10):run(x[:1])
    times=[]
    for i in range(a.repetitions):
        z=x[i%len(x):i%len(x)+1];t=time.perf_counter_ns();run(z);times.append((time.perf_counter_ns()-t)/1e6)
    report=dict(check,bundle_status=meta['status'],dataset=meta['dataset'],arm=meta['arm'],physical_chip_used=True,device=str(dev),device_index=a.device_index,akida_version=str(getattr(akida,'__version__','unknown')),model_sha256=sha(a.bundle/'model_akida.fbz'),sample_role=meta['sample_role'],n=len(y),rmse=float(np.sqrt(np.mean((pred-y)**2))),mae=float(np.mean(abs(pred-y))),inference_only_median_ms=float(np.median(times)),inference_only_p95_ms=float(np.percentile(times,95)),includes_encoding=False,power_energy_measured=False,production_ready=False)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
    if not check['parity_pass']:raise SystemExit('Physical replay mismatch; do not deploy')
    if a.encoded_input or a.ic_input:
        assert (meta['status']=='validated_release' and meta.get('production_ready') is True) or (meta['status']=='all_data_refit_candidate' and a.experimental_inference and a.diagnostic),'New input requires validated release or explicit experimental all-data refit mode'
        if a.ic_input:
            import importlib.util
            assert 'e33d_encoder.py' in meta['files']
            spec=importlib.util.spec_from_file_location('verified_encoder',a.bundle/'e33d_encoder.py');encoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(encoder)
            cfg=json.loads((a.bundle/'encoder.json').read_text());xx=encoder.encode_npz(a.ic_input,meta['dataset'],cfg['source_encoder'])
        else:xx=np.load(a.encoded_input,allow_pickle=False)
        assert xx.dtype==np.uint8 and xx.ndim==4 and list(xx.shape[1:])==meta['input_shape'] and len(xx)>0
        yy=run(xx);assert len(yy)==len(xx) and np.isfinite(yy).all();np.save(a.predictions_out,yy)
if __name__=='__main__':main()
