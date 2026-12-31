"""Audit saved records (not model retraining) against the current Measurement manuscript."""
from pathlib import Path
from collections import defaultdict
from statistics import mean, stdev
import csv, json, re, math
ROOT=Path(__file__).resolve().parents[1]
checks=[]
def rows(p):
    with (ROOT/p).open(newline='') as f:return list(csv.DictReader(f))
def obj(p):
    return json.loads((ROOT/p).read_text())
def check(label,value,expected,tol=0):
    ok=abs(value-expected)<=tol+1e-10
    checks.append((label,value,expected,tol,'PASS' if ok else 'MISMATCH'))
def group(rows,key,field):
    g=defaultdict(list)
    for x in rows:g[key(x)].append(float(x[field]))
    return {k:mean(v) for k,v in g.items()}
def balanced(rs,field='rmse'):
    return mean(group(rs,lambda x:x['held_cell'],field).values())
d='results/E29E2_Followup/'
e=rows(d+'metrics_all.csv');s=rows(d+'selected_metrics.csv')
check('E29E2 metric rows',len(e),1800)
check('E29E2 virtual quantized rows',sum(x['backend'] in ('PTQ','QAT') for x in e),900)
for ds,nc,sel,ics,refs,cycle,combined,regional,red in zip(('D1','D2','D3'),(5,8,5),[(.644,.743,1.397,1.487),(.578,.594,1.049,.920),(.308,.330,.416,.370)],[(1.047,1.229),(.797,.846),(.919,.892)],[(.590,.632),(.541,.589),(.427,.440)],[(1.355,1.487),(.783,.836),(.262,.251)],[(.753,1.060),(.580,.591),(.325,.340)],[(.903,.932),(.506,.589),(.295,.302)],[(43.7,48.5),(32.1,30.4),(53.5,50.7)]):
    for backend,target in zip(('ANN','SNN','PTQ','QAT'),sel):
        rs=[x for x in s if x['dataset']==ds and x['backend']==backend]
        check(f'Table 3A {ds} {backend} selected RMSE (pp)',100*balanced(rs),target,.00051)
        check(f'{ds} {backend} selected cells',len({x['held_cell'] for x in rs}),nc)
    for i,b in enumerate(('ANN','SNN')):
        groups={arm:[x for x in e if x['dataset']==ds and x['backend']==b and x['arm']==arm] for arm in ('IC','A','D','AD','fourbin_AD')}
        for arm,target in zip(groups,(ics[i],refs[i],cycle[i],combined[i],regional[i])):
            check(f'Table 3B {ds} {b} {arm} RMSE (pp)',100*balanced(groups[arm]),target,.00051)
        a=group(groups['IC'],lambda x:x['held_cell'],'rmse');c=group(groups['A'],lambda x:x['held_cell'],'rmse')
        check(f'{ds} {b} cells improved with reference',sum(c[k]<a[k] for k in a),nc)
        check(f'Table 3B {ds} {b} reference gain (%)',100*(1-mean(c.values())/mean(a.values())),red[i],.051)
e2=rows('results/E29D2_Followup/metrics_all.csv')
check('E29D2 control metric rows',len(e2),450)
for ds,targets in zip(('D1','D2','D3'),[(8.907,3.615,4.063,3.718,6.208),(6.741,2.395,4.258,2.009,3.279),(5.347,1.701,3.983,.356,5.010)]):
    for arm,target in zip(('train_mean','ridge_cycle','ridge_log_cycle','xgb_cycle','mlp_cycle'),targets):
        check(f'Table 3C {ds} {arm} RMSE (pp)',100*balanced([x for x in e2 if x['dataset']==ds and x['arm']==arm]),target,.00051)
r=rows('results/E33D_Akida1_Native_Validation_v1_cpu_full/held_cell_results.csv')
check('E33D virtual model rows',len(r),180)
check('E33D strict cross-backend passes',sum(x['strict_cross_backend_pass']=='True' for x in r),20)
check('E33D native integrity passes',sum(x['native_integrity_pass']=='True' for x in r),180)
check('E33D max conversion difference (pp)',100*max(float(x['conversion_max']) for x in r),2.207,.00051)
for ds,targets in zip(('D1','D2','D3'),[(1.052,1.199,1.193,1.039,1.351,1.374),(.534,.911,.911,.850,1.218,1.230),(.325,.445,.443,.822,.909,.908)]):
    for i,arm in enumerate(('flat','gap')):
        subset=[x for x in r if x['dataset']==ds and x['arm']==f'v1_qml_{arm}_QAT']
        for j,field in enumerate(('float_rmse','quant_rmse','rmse')):
            check(f'Table 3A {ds} {arm} {field} (pp)',100*balanced(subset,field),targets[3*i+j],.00051)
        check(f'Table 5A {ds} {arm} FBZ bytes',balanced(subset,'fbz_bytes'),(80718,9491)[i])
b=rows('results/E34_V3_results/cell_balanced_summary.csv')
for ds,maw,gpr,gprt,size,ms in zip(('D1','D2','D3'),(1.040,.444,.264),(1.933,2.541,7.807),(2.376,1.340,1.743),(5019.98,5.60,39315.55),(41.74,3212.51,837.51)):
    for model,target in [('TopK5' if ds!='D2' else 'TopK3',maw),('GPR-EKF',gpr),('GPR-EKF-tuned',gprt)]:
        x=next(x for x in b if x['dataset']==ds and x['model']==model)
        check(f'Table 10 {ds} {model} RMSE (pp)',float(x['rmse_pp_mean']),target,.00051)
        if model.startswith('TopK'):check(f'Table 5B {ds} {model} KiB',float(x['model_KiB_mean']),size,.0051)
        if model=='GPR-EKF':check(f'Table 5B {ds} fixed GPR KiB',float(x['model_KiB_mean']),ms,.0051)
def load_runs(folder):
    return [json.loads(f.read_text()) for f in (ROOT/folder).rglob('result.json')]
p='hardware/02_CPU_Esdegerlik_2026-12-07/rpi_check/'
main=load_runs(p+'main');rails=load_runs(p+'rails')
for label,rs,n,count in [('main',main,90,19623417),('PMIC',rails,18,3938054)]:
    check(f'Saturation {label} runs',len(rs),n)
    check(f'Saturation {label} predictions',sum(x['count'] for x in rs),count)
    check(f'Saturation {label} mismatches',sum(x['mismatch'] for x in rs),0)
groups=defaultdict(list)
for x in main:
    ds=re.search(r'D[123]',x['model']).group()
    model=('ANN' if 'ANN' in x['model'] else 'LIF' if 'SNN' in x['model'] else ('FLAT' if 'flat' in x['model'] else 'GAP')+(' AKD' if x['mode']=='chip' else ' SDK'))
    groups[ds,model].append(x)
targets={
'D1':[(.323,1.479,8.416,12.522,2.825),(.456,1.690,8.422,14.316,3.225),(1.196,.501,8.428,4.199,.954),(1.196,.653,7.709,5.075,.823),(1.194,.282,8.488,2.410,.563),(1.194,.580,7.745,4.503,.746)],
'D2':[(.863,1.491,8.396,12.600,2.848),(1.041,1.719,8.386,14.497,3.233),(.828,.385,8.424,3.268,.742),(.828,.648,7.744,4.998,.824),(1.528,.215,8.444,1.830,.417),(1.528,.562,7.736,4.349,.716)],
'D3':[(.496,1.478,8.430,12.533,2.838),(.586,1.722,8.390,14.524,3.252),(.612,.412,8.398,3.463,.793),(.612,.650,7.748,5.015,.820),(.960,.251,8.494,2.150,.504),(.960,.579,7.739,4.473,.736)]}
changes=[]
for ds,expected in targets.items():
    for model,t in zip(('ANN','LIF','FLAT SDK','FLAT AKD','GAP SDK','GAP AKD'),expected):
        rs=groups[ds,model]
        check(f'Table 6A {ds} {model} repetitions',len(rs),5)
        for field,target in zip(('rmse','p50_ms','active_w','total_mj','extra_mj'),t):
            check(f'Table 6A {ds} {model} {field}',mean(x[field] for x in rs)*(100 if field=='rmse' else 1),target,.00051)
    for arm in ('FLAT','GAP'):
        cpu=groups[ds,arm+' SDK'];akd=groups[ds,arm+' AKD']
        changes.append((ds,arm,*[100*(mean(x[field] for x in akd)/mean(x[field] for x in cpu)-1) for field in ('active_w','rate','total_mj','extra_mj')]))
with (ROOT/'validation/energy_changes.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['dataset','architecture','active_power_change_pct','throughput_change_pct','total_energy_change_pct','incremental_energy_change_pct']);w.writerows(changes)
for config,targets in [('Bagli',[(6.581,8.435,13.253),(6.586,8.438,14.654),(6.577,8.471,4.068),(6.571,8.538,2.404)]),('Sokulu',[(3.414,5.247,7.827),(3.446,5.265,9.154),(3.410,5.254,2.523),(3.433,5.358,1.510)])]:
    rs=load_runs('hardware/D1_board_sessions/'+config)
    check(f'Table 6B {config} runs',len(rs),20)
    for model,tar in zip(('ANN','SNN','flat','gap'),targets):
        zz=[x for x in rs if model in x['model']]
        for fld,t in zip(('idle_w','active_w','total_mj'),tar):check(f'Table 6B {config} {model} {fld}',mean(x[fld] for x in zz),t,.00051)
p='hardware/10_D1_10Hz_2026-12-11/'
windows=obj(p+'windows.json')
for model,expected in zip(('ANN','SNN','FLAT','GAP'),[(35.74,21.97),(51.78,32.58),(6.76,2.38),(-.64,2.90)]):
    for source,t in zip(('AC','PMIC'),expected):
        ds=[v for k,x in windows.items() if k.endswith('_'+model) for v in x[source]['delta']]
        check(f'Table 7 {model} {source} pairs',len(ds),8)
        check(f'Table 7 {model} {source} mean increment (mW)',mean(ds),t,.0051)
p='hardware/04_E2E_2026-12-09/'
j=obj(p+'summary.json')['models']
check('Table 8 E2E calls',sum(x['n'] for x in j.values()),6082)
check('Table 8 E2E maximum error',max(x['max_error'] for x in j.values()),0)
for k,t in zip(('D1FLAT','D1GAP','D2FLAT','D2GAP','D3FLAT','D3GAP'),(6.913,6.830,5.282,5.202,3.996,3.915)):
    check(f'Table 8 {k} E2E mean latency',j[k]['stages']['Uçtan uca'][0],t,.00051)
j=obj('hardware/06_Baslangic_2026-12-09/sonuclar.json')
bad=[x for x in j if x['first']['raw_diff']!=0 or abs(x['first']['err'])>1e-5]
check('Table 9 startup trials',len(j),246)
check('Table 9 first-prediction mismatches',len(bad),22)
check('Table 9 FLAT first-prediction mismatches',sum('flat' in x['k'] for x in bad),22)
check('Table 9 system reboot mismatches',sum(x['phase']=='C' for x in bad),19)
check('Table 9 max first error (pp)',100*max(abs(x['first']['err']) for x in j),6.03,.0051)
check('Table 9 second-prediction disagreements',sum(x['second']['raw_diff']!=0 or abs(x['second']['err'])>1e-5 for x in j),0)
check('Table 9 subsequent predictions',sum(x['n'] for x in j),12816)
check('Table 9 subsequent disagreements',sum(x['bad']+x['errors'] for x in j),0)
with (ROOT/'validation/checks.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['check','calculated','manuscript_target','rounding_tolerance','status']);w.writerows(checks)
fails=[x for x in checks if x[-1]!='PASS']
print(f'{len(checks)-len(fails)}/{len(checks)} checks passed.')
for x in fails:print('MISMATCH:',x)
raise SystemExit(bool(fails))
