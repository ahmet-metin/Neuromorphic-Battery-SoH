from pathlib import Path as P
import numpy as np,json,statistics as s
def read(p):return json.loads(p.read_text())
G={};R={};A=[]
for root,n in [('main',90),('rails',18)]:
 for i in range(1,n+1):
  d=P(root)/f'{i:03}';d=d/(d/'ok').read_text().strip()
  r=read(d/'result.json');t=read(d/'telemetry.json');z=np.load(d/'trace.npz');k=r['mode'],r['model']
  assert r['index']==i and not r['mismatch'] and len(z['soh'])==len(z['latency_ns'])==r['count'] and max(abs(z['soh']-np.resize(z['ref'],r['count'])))<=1e-5
  assert abs(np.median(z['latency_ns'])*1e-6-r['p50_ms'])<1e-7
  assert all(t['power'][u]['kapsama']==1 for u in ('idle','active','post'))
  r['series']=root;A.append(r)
  if root=='main':G.setdefault(k,[]).append(r);continue
  a,b,c,e,f=t['bounds'];q=[x['pmic'] for x in t['rows']];x=np.array([v['mid'] for v in q])
  assert np.all(np.diff(x)>0)
  r['gap']=float(max(np.diff(x)));r['lines']={}
  for h in q[0]['watts']:
   y=[v['watts'][h] for v in q]
   def power(l,u):
    w=np.r_[l,x[(x>l)&(x<u)],u];return float(np.trapezoid(np.interp(w,x,y),w)/(u-l))
   r['lines'][h]=[(power(a,b)+power(e,f))/2,power(c,e)]
  v,w=map(sum,zip(*r['lines'].values()));r.update(base=v,load=w,delta=w-v,mj=w*1000/r['rate'],inc=(w-v)*1000/r['rate'],rest=r['active_w']-r['idle_w']-w+v,ids=[j['index'] for j in G[k]])
  R[k]=r
assert len(G)==len(R)==18 and all(len(g)==5 for g in G.values())
P('verified.json').write_text(json.dumps(A,indent=1))
def label(k):
 m,h=k;return h[:2]+' '+h[3:] if m=='torch' else h[5:7]+' '+h.split('_')[-2].upper()+(' · SDK' if m=='akida' else ' · AKD')
def table(cols,rows):
 def fmt(v):return f'{v:.3f}'.replace('.',',') if isinstance(v,float) else str(v)
 return '<table><tr>'+''.join('<th>'+v+'</th>' for v in cols.split('|'))+'</tr>'+''.join('<tr>'+''.join('<td>'+fmt(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'
def avg(k,h):return s.mean(v[h] for v in G[k])
def spread(k,h):return ('%.3f ± %.3f'%(avg(k,h),s.stdev(v[h] for v in G[k]))).replace('.',',')
K=sorted(G,key=label);N=sum(r['count'] for g in G.values() for r in g);M=sum(r['count'] for r in R.values())
print(N,M,max(r['gap'] for r in R.values()),set(str(r['throttling']) for r in A))
H="""<!doctype html><html lang=tr><meta charset=utf-8><title>SoH | RPi5 ve AKD1000</title><style>body{font:15px/1.5 Segoe UI,Arial;margin:4% auto;width:94%;max-width:1180px;color:#16304a}h2{color:#09695f;margin-top:2em}table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:right;padding:5px}th{background:#173955;color:white}tr:nth-child(odd){background:#edf5f6}td:first-child,th:first-child{text-align:left}section{break-before:page}@media print{body{font-size:11px}table{font-size:9px}td,th{padding:3px}@page{size:A4 landscape;margin:12mm}}</style><small>09 ARALIK 2026 · BATARYA SAĞLIK DURUMU (SoH) · PİLOT</small><h1>RPi5 ve AKD1000 üzerinde çıkarım maliyeti</h1>"""
H+=f'<p>90 ana koşuda {N:,}, 18 ek ölçümde {M:,} çıkarım doğrulandı. Her model kendi referansıyla karşılaştırıldı. 10⁻⁵ mutlak toleransını aşan sonuç yok. Sayılar tekrarlanan çıkarımları gösterir. D1, D2 ve D3 test kümelerinde sırasıyla 11, 78 ve 57 gözlem bulunur.</p>'
H+='<p>E29E2 ANN ve LIF SNN, RPi5 CPU üzerinde tek iş parçacığında FP32 ile çalıştı (5×250×3). E33D için aynı nicemlenmiş FBZ modeli Akida SDK yazılımında ve fiziksel AKD1000 üzerinde çalıştı (5×32×3). CPU’daki LIF modeli karta aktarılmadı. Ölçüm hazır girdiden SoH çıktısına kadardır. Ham veri hazırlama ve model yükleme kapsam dışıdır.</p>'
H+='<h2>1 · Ana seri — beş koşunun ortalaması ± örnek standart sapması</h2><p>Tek örnekli çıkarım. P50 ve P95 koşu içi yüzdeliklerdir. Tapo P115, adaptör dahil sistemi ölçer. Kart tüm koşularda bağlıdır. Ek enerji, aktif enerjiden boşta harcanması beklenen enerji çıkarılıp tahmin sayısına bölünerek hesaplandı.</p>'
H+=table('Model|P50 ms|P95 ms|Tahmin/sn|Boşta W|Aktif W|Toplam mJ/tahmin|Ek mJ/tahmin',[[label(k),spread(k,'p50_ms'),avg(k,'p95_ms'),avg(k,'rate'),avg(k,'idle_w'),avg(k,'active_w'),spread(k,'total_mj'),spread(k,'extra_mj')] for k in K])
H+='<section><h2>2 · Aynı test kümesinde eşleşen modeller</h2><p>Yüzdeler 100 × (B / A − 1) ile beş koşu ortalamalarından hesaplandı. Eksi değer B’de azalma gösterir. Her veri kümesinde tek dış kat ve tek tohum kullanıldı.</p>'
pairs=[]
for k in K:
 if k[0]=='akida' or k[1].endswith('_ANN'):
  j=('chip',k[1]) if k[0]=='akida' else ('torch',k[1].replace('ANN','SNN'))
  pairs.append([label(k),label(j)]+[100*(avg(j,h)/avg(k,h)-1) for h in ('p50_ms','active_w','total_mj','extra_mj')])
print(np.round(np.array([p[2:] for p in pairs]),1))
H+=table('A|B|P50 %|Aktif W değişimi %|Toplam mJ değişimi %|Ek mJ değişimi %',pairs)
H+='<h2>Ölçüm düzeni ve kalite kontrolü</h2><p>Her blokta 18 koşul rastgele sırayla çalıştırıldı (tohum 761). Her koşuda 60 sn boşta, 10 sn ısınma, 120 sn aktif ve 60 sn son boşta ölçüldü. Taban güç iki boşta ortalamasının aritmetik ortalamasıdır. İlk 66 koşudan sonra cihaz kapatıldı. 67. koşu yeniden başlatıldı. Ana seride bir, ek seride iki Tapo kaydı kalite eşiğini geçemedi ve tekrarlandı. Yalnızca kabul edilen kayıtlar kullanıldı.</p></section>'
H+='<section><h2>3 · RPi5 iç hatları ve eşzamanlı priz ölçümü</h2><p>Her satır ayrı bir ek koşudur. Ana seri numaraları aynı modelin beş tekrarına işaret eder. 12 PMIC hattının anlık V × I değerleri yaklaşık 1 Hz hızında örneklendi. Faz sınırlarında doğrusal ara değer ve uçlarda en yakın değer kullanılarak trapez integrali alındı. İç enerji sütunları tahmin başınadır.</p>'
H+=table('Model|Ana koşular|AC aktif W|AC ΔW|İç boşta W|İç aktif W|İç ΔW|İç mJ|İç ek mJ|Kalan ΔW',[[label(k),', '.join(map(str,r['ids'])),r['active_w'],r['active_w']-r['idle_w'],r['base'],r['load'],r['delta'],r['mj'],r['inc'],r['rest']] for k in K for r in [R[k]]])
H+='<p>Kalan ΔW = prizdeki yük farkı − izlenen hatlardaki yük farkı. Adaptör ve dönüştürme kayıpları, izlenmeyen yükler ve zamanlama farkları bu değere dahildir. AKD1000’in bağımsız gücü veya enerjisi bu ölçümden belirlenemez. Tek örnekler ana seriye eklenmedi.</p></section>'
for k in K:
 r=R[k];H+='<section><h2>'+label(k)+' · Koşu ayrıntıları</h2><p>'+k[1]+' · '+k[0]+' · RMSE %.6f · MAE %.6f</p>'%(avg(k,'rmse'),avg(k,'mae'))
 H+=table('Seri|No|Tahmin|P50 ms|P95 ms|P99 ms|CPU %|RSS MB|En sıcak °C|Boşta W|Aktif W|mJ/tahmin|Ek mJ',[[v[h] for h in 'series index count p50_ms p95_ms p99_ms cpu_pct rss_mb max_C idle_w active_w total_mj extra_mj'.split()] for v in G[k]+[r]])
 H+='<h3>Ek ölçüm · Hat başına güç ve enerji</h3>'+table('Hat|Boşta W|Aktif W|Fark W|Aktif J|Ek mJ/tahmin',[[h,v,w,w-v,w*r['elapsed'],(w-v)*1000/r['rate']] for h,(v,w) in r['lines'].items()])+'</section>'
P('../../03_CPU_Akida_Ic_Hatlar_2026-12-09.html').write_text(H+'</html>',encoding='utf8')
