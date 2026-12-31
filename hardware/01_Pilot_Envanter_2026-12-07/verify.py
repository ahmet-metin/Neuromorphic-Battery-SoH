from pathlib import Path as P
import sys,glob,numpy as np,json,zipfile,hashlib,csv,io,torch
sys.stdout.reconfigure(encoding='utf8')
out=P(__file__).resolve().parent
root=P('../SNN_Battery_Health_Estimation_S71').resolve()
sys.path.insert(0,str(root/'03_Kod/03_Modeller'))
import veri_hazirla as vh, uconn_ref_cikar as uc
zs=[zipfile.ZipFile(f) for f in sorted(glob.glob('04*.zip'))]
idx={n:z for z in zs for n in z.namelist()}
e=zipfile.ZipFile(glob.glob('E33D*.zip')[0]);code=zipfile.ZipFile(glob.glob('03_Kod*.zip')[0])
import e33d_encoder as enc
def sha(b):return hashlib.sha256(b).hexdigest()
def csvrows(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
results={}
for ds,h in [('D1','01'),('D2','1'),('D3','51')]:
 print(ds,flush=True)
 src=root/'02_Veri/ara/e2'/(ds+'_medium.npz')
 z=np.load(src);ix=np.flatnonzero(z['hucre']==h)
 if ds=='D3':
  u=uc.hucre_cikar(zipfile.ZipFile(uc.ZIP),51)
  old=np.load(root/'02_Veri/ara/uconn_ref/cell51.npz')
  assert all(np.array_equal(old[a],v,equal_nan=True) for a,v in u.items());print('D3 intermediate',len(u),flush=True)
 samples=[x for x in (vh.vo.d1_uofm(('01',)) if ds=='D1' else vh.vo.d2_oxford() if ds=='D2' else vh.vo.d3_uconn((51,))) if x['hucre']==h]
 arr=[vh.ignecik_ic(x['v'],x['q'],*vh.PENCERE[ds]['medium'],vh.DQ_ORAN*vh.C_NOM[ds]) for x in samples]
 c=np.array([t[0] for t in arr]);m=np.array([t[1] for t in arr],bool)
 y=np.array([x['kapasite_ah']/samples[0]['kapasite_ah'] for x in samples])
 rpt=[x['rpt'] for x in samples]
 res=dict(cell=h,n=len(ix),raw_n=len(samples),ic=np.array_equal(c,z['c'][ix]),mask=np.array_equal(m,z['maske'][ix]),rpt=np.array_equal(rpt,z['rpt'][ix]),target=float(max(abs(y-z['soh'][ix]))))
 print(res,flush=True)
 b=dict(cy=np.array([x['cevrim'] for x in samples],float),c=c.astype(float),m=m,r=np.repeat(c[:1],len(c),axis=0),rm=np.repeat(m[:1],len(c),axis=0))
 n=next(n for n in idx if '/E12A_' in n and '/'+ds+'/T04/ANNV4-cn-KD/models/outer00_seed0.pt' in n)
 base=n.split('models/')[0];row,pred=[base+t for t in ['rows/outer00_seed0.json','predictions/outer00_seed0.csv']]
 r=json.loads(idx[row].read(row));t=csvrows(idx[pred].read(pred));data=idx[n].read(n)
 res.update(ann=n,part=idx[n].filename,sha=sha(data),data_match=sha(src.read_bytes())==r['data_sha256'],ann_order=[int(x['rpt']) for x in t]==rpt and all(x['test_cell']==h for x in t),ann_delta=float(max(abs(y-np.array([float(x['soh_true']) for x in t])))))
 try:
  ck=torch.load(io.BytesIO(data),map_location='cpu',weights_only=True);assert str(ck['test_cell'])==h and ck['seed']==0 and ck['config_hash']==r['config_hash'];res['load']=True
 except Exception as ex:print(str(ex)[:850]);res['load']=False
 res['other']={}
 for q in sorted(idx):
  if '/'+ds+'/' not in q or not (('/E8_' in q and q.endswith('/ANNV4-cn/models/outer00_seed0.pt')) or ('/outer00_seed0/' in q and q.endswith('__ANN/model.pt') and '/E29' in q)):continue
  t0=q.split('/')[1].split('_')[0];bb=q.rsplit('/',1)[0]+'/'
  try:
   if t0=='E8':
    bb=bb[:-7];meta0=json.loads(idx[bb+'rows/outer00_seed0.json'].read(bb+'rows/outer00_seed0.json'));pf=bb+'predictions/outer00_seed0.csv';dh=meta0['data_sha256'];spec='E8';name='E8'
   else:
    meta0=json.loads(idx[bb+'protocol.json'].read(bb+'protocol.json'));pf=bb+'predictions.csv';dh=meta0['data_sha'];spec=meta0['encoder']['spec'];name=t0+'_'+q.split('/')[-2]
   vals=csvrows(idx[pf].read(pf))
   res['other'][name]=[spec,dh==sha(src.read_bytes()),[int(row['rpt']) for row in vals]==rpt,np.array_equal(y,[float(row['soh_true']) for row in vals]),q]
   if t0=='E8':
    tmp=torch.load(io.BytesIO(idx[q].read(q)),map_location='cpu',weights_only=True);print('E8',tmp.keys(),tmp.get('test_cell'));res['other'][name].append(str(tmp.get('test_cell')))
  except Exception as ex:print(t0,str(ex)[:70])
 for arm in ['flat','gap']:
  path=next(n for n in e.namelist() if '/pilot/'+ds+'/outer00_seed0/v1_qml_'+arm+'_QAT/test/hardware_candidate/bundle.json' in n)
  p=path[:-11];meta=json.loads(e.read(path));v=np.load(io.BytesIO(e.read(p+'hardware_vectors.npz')))
  x=enc.encode_from_batch(b,ds,json.loads(e.read(p+'encoder.json'))['source_encoder'])
  tt=csvrows(e.read(p.split('hardware_candidate/')[0]+'predictions.csv'))
  res[arm]=dict(hash=all(sha(e.read(p+f))==digest for f,digest in meta['files'].items()),cell=meta['held_cell'],order=[int(q['rpt']) for q in tt]==rpt,delta=float(max(abs(v['soh_true']-y))),exact=int(np.sum(np.all(x==v['x'],axis=(1,2,3)))),shape=x.shape,valid=np.isfinite(v['expected_soh']).all().item(),integer=v['expected_integer'].dtype.name)
 print(res['flat'],res['gap'],len(res['other']),flush=True);results[ds]=res
 (out/'checks.json').write_text(json.dumps(results,indent=2))

