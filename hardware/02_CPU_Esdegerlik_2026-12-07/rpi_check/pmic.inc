import re
def pmic():
 a=clock()
 raw=subprocess.check_output(['vcgencmd','pmic_read_adc'],text=True,timeout=1)
 b=clock()
 z={k:float(v) for k,v in re.findall(r'(\w+_[AV])\s+\w+\(\d+\)=([.\d]+)',raw)}
 w={k[:-2]:v*z[k[:-2]+'_V'] for k,v in z.items() if k.endswith('_A')}
 assert len(w)==12
 return dict(mid=(a+b)/2,seconds=b-a,adc=z,watts=w)
