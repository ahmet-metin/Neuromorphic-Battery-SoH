import numpy as np

def compile_linear(experts, te, L, single):
    entries=[]; payload={}
    for i,e in enumerate(experts):
        pipe=e['model']; imp=pipe.named_steps['imputer']; sc=pipe.named_steps['scaler']; est=pipe.named_steps['model']
        assert type(est).__name__ in ('Ridge','ElasticNet') and not imp.add_indicator and np.isnan(imp.missing_values)
        stats=np.asarray(imp.statistics_,dtype=np.float64); keep=np.isfinite(stats)
        assert keep.sum()==len(sc.mean_)==np.asarray(est.coef_).size
        w=np.asarray(est.coef_,dtype=np.float64).ravel()/sc.scale_
        bias=float(est.intercept_-np.dot(w,sc.mean_)); med=stats[keep]; base=1. if single else float(e['base_weight_norm'])
        X=te[e['feature_cols']].to_numpy(dtype=np.float64,copy=True);assert not np.isinf(X).any()
        entries.append((X,keep,med,w,bias,base))
        for name,val in [('keep',keep),('median',med),('weight',w),('bias',np.array(bias)),('base',np.array(base))]:payload[f'e{i}_{name}']=val
    payload.update(availability_min=np.array(L.BMS_MIN_AVAILABILITY),gamma=np.array(L.BMS_AVAILABILITY_GAMMA),clip=np.array([.5,1.05]),initial=np.array(1.))
    def one(i,last):
        total=0.;weight=0.
        for X,keep,med,w,bias,base in entries:
            row=X[i]; avail=float(np.isfinite(row).mean())
            if avail<L.BMS_MIN_AVAILABILITY:continue
            z=row[keep];z=np.where(np.isnan(z),med,z)
            p=float(np.clip(np.dot(z,w)+bias,.5,1.05));a=base*avail**L.BMS_AVAILABILITY_GAMMA if not single else 1.
            total+=a*p;weight+=a
        return (float(np.clip(total/weight,.5,1.05)),'measurement_update') if weight>0 else (last,'prediction_only')
    return one,payload
