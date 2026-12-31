"""Optional CPU package counter measurement; explicit idle/active/post phases."""
import time,numpy as np

def measure(dom,replay,ref,modes,rounds,seconds):
    if not dom:return [],'UNAVAILABLE: no readable package counter'
    if seconds<=0:return [],'DISABLED'
    def read():return time.monotonic(),[int(f.read_text()) for f,_,_ in dom]
    def phase(active):
        t0,old=read();t=t0;J=0.;n=0;records=[[0.,old]]
        while True:
            if active:
                q,_,mm=replay();assert np.allclose(q,ref,rtol=0,atol=1e-6) and mm==modes;n+=len(ref)
            else:time.sleep(.1)
            now,new=read();dt=now-t
            # Reject possible ambiguous wrap under conservative 1000 W/package bound.
            assert all(dt*1e9<m for _,m,_ in dom),'counter interval too long for wrap bound'
            J+=sum((v-u)%m for (_,m,_),u,v in zip(dom,old,new))*1e-6
            records.append([now-t0,new]);t=now;old=new
            if now-t0>=seconds:break
        return dict(seconds=t-t0,joules=J,count=n,counter_trace=records)
    blocks=[]
    try:
        for i in range(rounds):
            pre=phase(False);act=phase(True);post=phase(False)
            idle=(pre['joules']/pre['seconds']+post['joules']/post['seconds'])/2
            blocks.append(dict(pre=pre,active=act,post=post,idle_w=idle,active_w=act['joules']/act['seconds'],total_mJ=1000*act['joules']/act['count'],incremental_mJ=1000*(act['joules']-idle*act['seconds'])/act['count']))
    except Exception as e:return [],'FAILED: '+repr(e)
    return blocks,'PACKAGE INCLUDING BACKGROUND; not process-attributed'
