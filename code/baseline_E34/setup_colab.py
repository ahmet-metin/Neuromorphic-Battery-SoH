"""E34 V3 FIX: repeatable isolated Python 3.12 setup; never reduce model pool."""
import sys, subprocess, os, shutil, json, traceback
from pathlib import Path
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parent
ENV=ROOT/'.venv312_v3'; LOG=ROOT/'setup_log.txt'; STATUS=ROOT/'setup_status.json'
# Ignore inherited Colab/uv settings that can leak Python 3.13 packages into 3.12.
child_env=os.environ.copy()
for key in ('PYTHONPATH','PYTHONHOME','PYTHONSTARTUP','VIRTUAL_ENV','UV_SYSTEM_PYTHON','UV_VENV_CLEAR','UV_PYTHON','UV_PYTHON_PREFERENCE'):
    child_env.pop(key,None)
child_env.update(PYTHONNOUSERSITE='1',MPLBACKEND='Agg',MPLCONFIGDIR=str(ROOT/'.mplconfig_v3'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
Path(child_env['MPLCONFIGDIR']).mkdir(exist_ok=True)
LOG.write_text('E34 V3 FIX: isolated environment, full pool, explicit probes\n')
status={'state':'RUNNING','stage':'start','started_utc':datetime.now(timezone.utc).isoformat(),'python':str(ENV/'bin/python'),'preflight_returncodes':{},'akida_install_returncode':None,'akida_import_returncode':None}
def save():
    tmp=STATUS.with_suffix('.tmp');tmp.write_text(json.dumps(status,indent=2));tmp.replace(STATUS)
def stage(name):
    status['stage']=name;save()
def run(cmd,required=True):
    cmd=list(map(str,cmd));print('>', ' '.join(cmd),flush=True)
    p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,cwd=ROOT,env=child_env)
    with LOG.open('a') as f:f.write('> '+' '.join(cmd)+'\n'+p.stdout+'\nreturncode='+str(p.returncode)+'\n')
    print(p.stdout[-4000:],flush=True)
    if required:p.check_returncode()
    return p.returncode
save()
try:
    stage('uv')
    uv=shutil.which('uv')
    if not uv:
        run([sys.executable,'-m','pip','install','uv']);uv=shutil.which('uv') or str(Path(sys.executable).parent/'uv')
    stage('python312');run([uv,'python','install','3.12'])
    stage('venv')
    # --clear only targets this dedicated local environment; no Drive data or results removed.
    run([uv,'venv','--clear','--python','3.12','--python-preference','only-managed',ENV])
    PY=ENV/'bin/python';run([PY,'-c','import sys; assert sys.version_info[:2]==(3,12); print(sys.version)'])
    packages=['numpy==1.26.4','pandas==2.2.3','scipy==1.16.3','scikit-learn==1.6.1','xgboost==3.1.3','lightgbm==4.6.0','catboost==1.2.8','psutil','threadpoolctl','matplotlib==3.10.0']
    constraints=ROOT/'setup_constraints.txt';constraints.write_text('\n'.join(p for p in packages if '==' in p)+'\ntorch==2.10.0\n')
    stage('core_packages');run([uv,'pip','install','--python',PY,*packages])
    stage('torch');run([uv,'pip','install','--python',PY,'torch==2.10.0','--index-url','https://download.pytorch.org/whl/cpu'])
    stage('akida');status['akida_install_returncode']=run([uv,'pip','install','--python',PY,'--constraint',constraints,'akida==2.19.3'],required=False);save()
    status['akida_import_returncode']=run([PY,'-c','import akida; assert akida.__version__=="2.19.3"; print(akida.__version__)'],required=False);save()
    stage('dependency_check');status['dependency_check_returncode']=run([uv,'pip','check','--python',PY],required=False);save()
    run([uv,'pip','freeze','--python',PY])
    probes={'core': 'import numpy,pandas,scipy,psutil,threadpoolctl; print(numpy.__version__,pandas.__version__,scipy.__version__)', 'sklearn': 'import numpy as np; from sklearn.linear_model import Ridge; from sklearn.ensemble import ExtraTreesRegressor; from sklearn.gaussian_process import GaussianProcessRegressor; X=np.arange(12).reshape(6,2); y=np.arange(6); [m.fit(X,y).predict(X[:1]) for m in [Ridge(),ExtraTreesRegressor(n_estimators=2,n_jobs=1),GaussianProcessRegressor(optimizer=None)]]', 'xgboost': 'import numpy as np; from xgboost import XGBRegressor; X=np.arange(12).reshape(6,2); XGBRegressor(n_estimators=2,n_jobs=1).fit(X,np.arange(6)).predict(X[:1])', 'torch': 'import torch; print(torch.__version__)', 'matplotlib': 'import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; fig=plt.figure(); fig.canvas.draw(); plt.close(fig)', 'lightgbm': 'import numpy as np; from lightgbm import LGBMRegressor; X=np.arange(24).reshape(12,2); y=np.arange(12); LGBMRegressor(n_estimators=2,n_jobs=1,verbose=-1).fit(X,y).predict(X[:1])', 'catboost': 'import numpy as np; from legacy.cat_compat import CatBoostRegressor; from sklearn.pipeline import make_pipeline; from sklearn.impute import SimpleImputer; from sklearn.base import clone; X=np.arange(24).reshape(12,2); y=np.arange(12); clone(make_pipeline(SimpleImputer(),CatBoostRegressor(iterations=2,thread_count=1,verbose=False,allow_writing_files=False))).fit(X,y).predict(X[:1])', 'pool_factories': 'import importlib\nfrom sklearn.base import clone\nfor ds,count in {"D1":9,"D2":10,"D3":10}.items():\n pool=importlib.import_module("legacy."+ds).make_tabular_models()\n assert len(pool)==count and {"CatBoost","LightGBM","XGBoost"}<=set(pool)\n for name,m in pool.items():\n  clone(m)\n print(ds,list(pool))'}
    for name,code in probes.items():
        stage('preflight:'+name);status['preflight_returncodes'][name]=run([PY,'-c',code],required=False);save()
    failed=[k for k,v in status['preflight_returncodes'].items() if v!=0]
    if failed or status['dependency_check_returncode']!=0:raise RuntimeError('Required environment preflight failed: '+str(failed)+'; inspect setup_log.txt; no reduced pool')
    status['state']='READY' if status['akida_import_returncode']==0 else 'READY_CPU_ONLY';stage('complete')
except BaseException as e:
    status['state']='FAILED';status['error']=repr(e)
    with LOG.open('a') as f:f.write(traceback.format_exc())
    save();raise
finally:
    status['finished_utc']=datetime.now(timezone.utc).isoformat();save()
