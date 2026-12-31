from pathlib import Path as P
import zipfile
z=zipfile.ZipFile(next(P('..').glob('E33D*.zip')))
with zipfile.ZipFile('h509.zip','w') as out:
 for n in z.namelist():
  if '/pilot/' in n and '/outer00_seed0/v1_qml_' in n and n.endswith(('model_float.h5','model_quantized.h5')):
   out.writestr(n.split('/pilot/')[1][:2]+n.split('v1_qml_')[1].split('_')[0]+n.split('model_')[-1],z.read(n))
