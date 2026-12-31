from pathlib import Path as P
import sys,numpy as np,zipfile,json,inspect,shutil
root=P('../../SNN_Battery_Health_Estimation_S71/03_Kod')
sys.path.insert(0,str(root/'03_Modeller'))
import veri_hazirla as v
shutil.copy(root/'02_Kodlayici/seviye_gecis.py','.')
shutil.copy(next(P('..').glob('01_Pilot*/e33d_encoder.py')),'.')
P('ic.py').write_text('import numpy as np\nfrom seviye_gecis import q_sayaci,v_olaylari\nDV,H=0.002,0.001\n'+inspect.getsource(v.ignecik_ic),encoding='utf8')
e=zipfile.ZipFile(next(P('..').glob('E33D*.zip')))
for ds,h in [('D1','01'),('D2','1'),('D3','51')]:
 rows=[x for x in (v.vo.d1_uofm(('01',)) if ds=='D1' else v.vo.d2_oxford() if ds=='D2' else v.vo.d3_uconn((51,))) if x['hucre']==h]
 print(ds,len(rows),flush=True)
 for i,x in enumerate(rows):np.savez(f'{ds}_{i}.npz',v=x['v'],q=x['q'],cy=np.array([x['cevrim']],float),rpt=str(x['rpt']))
 for arm in ('flat','gap'):
  path=next(n for n in e.namelist() if '/pilot/'+ds+'/outer00_seed0/v1_qml_'+arm+'_QAT/test/hardware_candidate/encoder.json' in n)
  P(ds+arm+'.json').write_text(json.dumps(json.loads(e.read(path))['source_encoder']))
