"""Exact E28C3 IC-grid encoder, extracted from the verified worker; no TensorFlow dependency."""
import numpy as np
from functools import lru_cache
WINDOWS={'D1':(3.50,4.00),'D2':(3.70,4.00),'D3':(3.20,3.426)}
def regions(c,m,k,kind='mean'):
 # Mask-aware moments on relative-index coordinates; never use invalid values.
 n,L=c.shape;out=np.zeros_like(c,dtype=float);ok=np.zeros_like(m,dtype=bool)
 for sec in np.array_split(np.arange(L),k):
  a=c[:,sec];b=m[:,sec];cnt=b.sum(1);den=np.maximum(cnt,1);avg=np.where(b,a,0).sum(1)/den
  if kind=='mean':v=avg;good=cnt>0
  elif kind=='std':v=np.sqrt(np.where(b,(a-avg[:,None])**2,0).sum(1)/den);good=cnt>=2
  elif kind=='min':v=np.min(np.where(b,a,np.inf),axis=1);good=cnt>0
  elif kind=='max':v=np.max(np.where(b,a,-np.inf),axis=1);good=cnt>0
  elif kind in ('slope','delta','area'):
   x=sec.astype(float)/max(L-1,1);xm=(b*x[None,:]).sum(1)/den
   if kind=='slope':
    cov=np.where(b,(x[None,:]-xm[:,None])*(a-avg[:,None]),0).sum(1)
    var=np.where(b,(x[None,:]-xm[:,None])**2,0).sum(1);v=cov/np.maximum(var,1e-12);good=(cnt>=2)&(var>0)
   elif kind=='delta':
    first=np.argmax(b,axis=1);last=b.shape[1]-1-np.argmax(b[:,::-1],axis=1);v=a[np.arange(n),last]-a[np.arange(n),first];good=cnt>=2
   else:
    # Observed adjacent-pair trapezoids; no interpolation over missing gaps.
    pair=b[:,:-1]&b[:,1:];v=np.where(pair,(a[:,:-1]+a[:,1:])*.5/max(L-1,1),0).sum(1);good=pair.any(1)
  else:raise ValueError(kind)
  out[:,sec]=np.where(good,v,0)[:,None];ok[:,sec]=b&good[:,None]
 return out,ok

def sections(L,k):return tuple(np.array_split(np.arange(L),k))

def native_resample(a,m):
 # Interpolate within adjacent observed runs only; retain isolated samples at nearest target point.
 if a.shape[1]==250:return np.where(m,a,0),m.copy()
 n,L=a.shape;out=np.zeros((n,250));ok=np.zeros((n,250),bool);u=np.linspace(0,1,L);v=np.linspace(0,1,250)
 for j in range(n):
  ix=np.flatnonzero(m[j]);
  for run in np.split(ix,np.where(np.diff(ix)>1)[0]+1):
   if len(run)==0:continue
   if len(run)==1:
    k=int(np.argmin(abs(v-u[run[0]])));out[j,k]=a[j,run[0]];ok[j,k]=True
   else:
    good=(v>=u[run[0]])&(v<=u[run[-1]]);out[j,good]=np.interp(v[good],u[run],a[j,run]);ok[j,good]=True
 return out,ok

def phys_features(ds,d):
 c=d['c'].astype(float);m=d['maske'].astype(bool);v0,v1=WINDOWS[ds];dv=.002;v=v0+(np.arange(c.shape[1])+.5)*dv;assert abs((v1-v0)/dv-c.shape[1])<1e-6
 names=['ic_peak_Ah_per_V','ic_peak_voltage_V','ic_area_observed_Ah','ic_mean','ic_std','ic_peak_width_observed_V','dva_mean_positive','dva_std_positive','coverage','ic_low_half_area','ic_high_half_area'];rows=[]
 for a,b in zip(c,m):
  w=a[b];loc=np.flatnonzero(b);pos=w[w>1e-8]
  if len(w)==0:rows.append([np.nan]*len(names));continue
  peak=float(w.max());q=np.where(b,a,0)*dv;inv=1/pos if len(pos) else np.array([])
  rows.append([peak,v[loc[np.argmax(w)]],q.sum(),w.mean(),w.std(),float(np.sum(b&(a>=peak/2))*dv) if peak>0 else np.nan,inv.mean() if len(inv) else np.nan,inv.std() if len(inv) else np.nan,b.mean(),q[:len(q)//2].sum(),q[len(q)//2:].sum()])
 return np.asarray(rows,float),names

def feature_arrays(b,ds,spec):
 arm,g,bins,refbins=spec;c,m=b['c'],b['m'];r,rm=b['r'],b['rm'];ca,ma=native_resample(c,m)
 if bins:ca,ma=regions(ca,ma,bins)
 planes=[(ca,ma)];names=['IC'];scalar=[];sn=[]
 if 'A' in g:
  if refbins:
   # Store bin mean + one validity bit per bin, broadcast only over its bin. Original per-point reference mask no longer required.
   rr=np.zeros_like(r);rrm=np.zeros_like(rm)
   for sec in np.array_split(np.arange(r.shape[1]),refbins):
    cnt=rm[:,sec].sum(1);rr[:,sec]=(np.where(rm[:,sec],r[:,sec],0).sum(1)/np.maximum(cnt,1))[:,None];rrm[:,sec]=(cnt>0)[:,None]
   r,rm=rr,rrm
  good=m&rm;delta=np.where(good,c-r,0);relgood=good&(np.abs(r)>1e-8);rel=np.divide(c-r,np.maximum(abs(r),1e-8),out=np.zeros_like(c),where=relgood)
  for a,bm,nm in [(delta,good,'delta'),(rel,relgood,'relative')]:
   if arm=='reference_delta' and nm=='relative':continue
   aa,bb=native_resample(a,bm)
   if bins:aa,bb=regions(aa,bb,bins)
   planes.append((aa,bb));names.append(nm)
 if 'B' in g:
  a,n=phys_features(ds,{'c':c,'maske':m});scalar.append(a);sn.extend(n)
 if 'C' in g:
  assert b['raw'] is not None;scalar.append(b['raw']);sn.extend(['time_s','charge_Ah','current_A'])
 if 'D' in g:scalar.append(b['cy'][:,None]);sn.append('cycle')
 return planes,names,np.concatenate(scalar,axis=1) if scalar else None,sn

def apply_encoder(b,ds,enc,float_input=False):
 spec=enc['spec'];planes,names,X,sn=feature_arrays(b,ds,spec);assert names==enc['plane_names'] and sn==enc['scalar_names'];n=len(b['c']);L=250;v=np.zeros((n,5,L));m=np.zeros((n,5,L),bool);pos=0
 for (a,bb),(mu,sd,avail) in zip(planes,enc['plane_stats']):
  bb=bb&avail;v[:,pos]=np.where(bb,np.clip((a-mu)/sd,-3,3),0);m[:,pos]=bb;pos+=1
 # For matched A2 arm, reserve both reference planes; otherwise same fixed input dimensions.
 if X is not None:
  for j,sec in enumerate(sections(L,X.shape[1])):
   mu,sd,avail=enc['scalar_stats'][j];ok=np.isfinite(X[:,j])&avail;v[:,pos,sec]=np.where(ok,np.clip((X[:,j]-mu)/sd,-3,3),0)[:,None];m[:,pos,sec]=ok[:,None]
  pos+=1
 if spec[0]=='fourbin_repeated':v[:]=v[:,0:1];m[:]=m[:,0:1]
 posgrid=np.linspace(-1,1,L)[None,None,:]*m
 x=np.stack([(v+3)*255/6,m*255,(posgrid+1)*127.5],axis=-1)
 if float_input:
  # E29A2: original three-channel stem vs matched nine-channel reference extension, without uint8 rounding.
  x=x[:,:1 if spec[0]=='original_IC' else 3];return np.ascontiguousarray(x.astype(np.float32))
 return np.ascontiguousarray(np.rint(x).astype(np.uint8))

def compact_ref(b,k,dtype=np.float32):
    r=np.asarray(b['r'],float);m=np.asarray(b['rm'],bool)
    assert 1<=k<=r.shape[1] and r.shape==m.shape
    means=[];valid=[]
    for sec in sections(r.shape[1],k):
        cnt=m[:,sec].sum(1);means.append(np.where(m[:,sec],r[:,sec],0).sum(1)/np.maximum(cnt,1));valid.append(cnt>0)
    return np.ascontiguousarray(np.stack(means,1).astype(dtype)),np.ascontiguousarray(np.stack(valid,1))

def compact_index(L,k):
    ix=np.empty(L,dtype=np.int64)
    for j,sec in enumerate(sections(L,k)):ix[sec]=j
    return ix

def stored_reference(b,k,dtype=np.float32):
    # Values plus actual packed bits; only these arrays need to persist per cell.
    v,m=compact_ref(b,k,dtype)
    return v,np.packbits(m,axis=1,bitorder='little')

def expand_stored(b,stored,k):
    v,packed=stored; m=np.unpackbits(packed,axis=1,count=k,bitorder='little').astype(bool)
    L=b['c'].shape[1];ix=compact_index(L,k)
    return {**b,'r':v[:,ix].astype(float),'rm':m[:,ix]}
_legacy_features=feature_arrays
def feature_arrays(b,ds,spec):
    if spec[3] and 'A' in spec[1]:
        b=expand_stored(b,stored_reference(b,spec[3]),spec[3]);spec=(*spec[:3],0)
    return _legacy_features(b,ds,spec)
IDX=np.rint(np.linspace(0,249,32)).astype(int)
def encode_from_batch(b,ds,enc):
    x=apply_encoder(b,ds,enc)
    assert x.dtype==np.uint8 and x.shape[1:]==(5,250,3)
    return np.ascontiguousarray(x[:,:,IDX,:])

def encode_npz(path,ds,enc):
    """Native IC grid (Ah/V), explicit masks and causal first reference, not raw voltage/time."""
    with np.load(path,allow_pickle=False) as z:
        c=z['c'];m=z['m'];assert c.ndim==2 and c.shape==m.shape and len(c)>0 and c.shape[1]=={'D1':250,'D2':150,'D3':113}[ds]
        assert np.isin(m,[0,1]).all() and np.isfinite(c).all() and m.astype(bool).any(1).all()
        g=enc['spec'][1];r=z['r'] if 'A' in g else np.zeros_like(c);rm=z['rm'] if 'A' in g else np.zeros_like(m)
        assert r.shape==rm.shape==c.shape and np.isfinite(r).all() and np.isin(rm,[0,1]).all()
        cy=z['cy'] if 'D' in g else np.full(len(c),np.nan);assert cy.shape==(len(c),) and not np.isinf(cy).any() and (cy[np.isfinite(cy)]>=0).all()
        raw=z['raw'] if 'C' in g else None
        if raw is not None:assert raw.shape==(len(c),3) and not np.isinf(raw).any()
        b=dict(c=c.astype(float),m=m.astype(bool),r=r.astype(float),rm=rm.astype(bool),cy=cy.astype(float),raw=raw)
    return encode_from_batch(b,ds,enc)
