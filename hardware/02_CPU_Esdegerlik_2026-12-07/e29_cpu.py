import json,torch,numpy as np,sys,io,hashlib,csv,zipfile,platform
from pathlib import Path as P
from e29_arch import build
out=P(__file__).resolve().parent;root=out.parent
inv=root/'01_Pilot_Envanter_2026-12-07';sys.path.insert(0,str(inv))
import e33d_encoder as enc
torch.set_num_threads(1)
refs=json.loads((inv/'references.json').read_bytes())
zs=[zipfile.ZipFile(f) for f in sorted(root.glob('04*.zip'))];idx={n:z for z in zs for n in z.namelist()}
result=[];pack=out/'pilot';pack.mkdir(exist_ok=True)
for ds,h in [('D1','01'),('D2','1'),('D3','51')]:
 path=root.parent/'SNN_Battery_Health_Estimation_S71/02_Veri/ara/e2'/(ds+'_medium.npz')
 d=np.load(path);ix=np.flatnonzero(d['hucre']==h);assert np.all(np.diff(d['rpt'][ix])>0)
 c=d['c'][ix].astype(float);m=d['maske'][ix].astype(bool);y=d['soh'][ix]
 b=dict(c=c,m=m,r=np.repeat(c[:1],len(c),axis=0),rm=np.repeat(m[:1],len(c),axis=0),cy=d['cevrim'][ix].astype(float))
 for arm in ('ANN','SNN'):
  pref=refs[ds][arm]['file'].rsplit('/',1)[0]+'/'
  def read(n):return idx[pref+n].read(pref+n)
  cfg=json.loads(read('protocol.json'));res=json.loads(read('result.json'))
  assert all(hashlib.sha256(read(n)).hexdigest()==v for n,v in res['files'].items())
  assert cfg['teacher']=='none' and cfg['data_sha']==hashlib.sha256(path.read_bytes()).hexdigest()
  stats=cfg['stats'];x=enc.apply_encoder(b,ds,cfg['encoder'])
  model=build(x,arm=='SNN');model.load_state_dict(torch.load(io.BytesIO(read('model.pt')),map_location='cpu',weights_only=True),strict=True);model.eval()
  t=torch.from_numpy(x)
  with torch.inference_mode():
   def run(t):return model(t).numpy()*stats['y_sd']+stats['y_mu']
   batch=run(t);single=np.concatenate([run(z[None]) for z in t])
  pred=list(csv.DictReader(io.StringIO(read('predictions.csv').decode('utf8'))))
  assert [int(r['rpt']) for r in pred]==d['rpt'][ix].tolist() and np.array_equal([float(r['soh_true']) for r in pred],y)
  target=np.array([float(r['soh_pred']) for r in pred]);delta=float(max(abs(target-single)));db=float(max(abs(target-batch)))
  print(ds,arm,x.shape,delta,db)
  torch.save(model.state_dict(),pack/(ds+"_"+arm+".pt"));np.savez_compressed(pack/(ds+"_"+arm+".npz"),x=x,y=y,expected=target,mu=stats["y_mu"],sd=stats["y_sd"],rpt=d["rpt"][ix])
  result.append(dict(ds=ds,arm=arm,cell=h,sha=res['files']['model.pt'],torch=str(torch.__version__),cpu=platform.machine(),n=len(y),max_diff=delta,batch_diff=db,rmse=float(np.sqrt(np.mean((y-single)**2))),rpt=d['rpt'][ix].tolist(),single=single.tolist(),reference=target.tolist(),xsha=hashlib.sha256(x.tobytes()).hexdigest()))
(out/'e29_cpu.json').write_text(json.dumps(result,indent=2))
