import numpy as np,json
from pathlib import Path as P
D={};Q=[];L=[];Z=[]
for f in sorted(P('match10').glob('[1234]*.json'))+sorted(P('confirm10').glob('[1234]*.json')):
 d=json.loads(f.read_text());k=f.stem;old=k.startswith('P');b=d['bounds'];a=b[0][0];e=b[-1][1];u,v=d['sync'];w=d['power'];q=d['rows']
 t=np.array([o['mid'] for o in q]);h=list(q[0]['watts']);Y=np.array([[o['watts'][j] for j in h] for o in q])
 z=np.array(w['ornekler'],float);x=a+(z[:,0]-a-u[1])/(1+(v[1]-u[1])/(e-a))
 def avg(t,y,l,r):
  X=np.r_[l,t[(t>l)&(t<r)],r];return float(np.trapezoid(np.interp(X,t,y),X)/(r-l))
 pred=np.array(d['pred']);assert len(pred)==1200 and max(abs(pred[:,4]-pred[:,5]))<=1e-5 and w['kapsama']==1
 if not old:
  assert b[0][2]=='settle' and b[0][1]-a==120
  b=b[1:]
 order=''.join('A' if c=='active' else 'K' for l,r,c in b);on=np.array(list(order))=='A'
 assert all(sum(on[j:j+2])==1 for j in range(0,8,2))
 Q.append([k,len(q),w['n'],w['en_buyuk_bosluk_sn'],np.max(np.diff(t)),max((pred[:,0]-pred[:,1])*1000),*np.percentile(pred[:,2]*1000,[50,95,99]),max(abs(pred[:,4]-pred[:,5]))])
 D[k]=dict(order=order)
 for name,T,V in [('AC',x,z[:,1]),('PMIC',t,Y.sum(1))]+[(j,t,Y[:,i]) for i,j in enumerate(h)]:
  m=np.array([avg(T,V,l,r) for l,r,_ in b]);diff=(m[on]-m[~on])*1000
  D[k][name]=dict(windows=m.tolist(),delta=diff.tolist(),active=m[on].mean(),idle=m[~on].mean())
  if name in ('AC','PMIC'):
   L.append([k,order,name,*diff,diff.mean()])
   if not old:Z.append([k,name,avg(T,V,a,a+30),avg(T,V,a+90,a+120),m[~on].mean(),m[on].mean(),m[on].mean()*120,m[on].mean()*100,diff.mean()/10])
 assert all(r[2]=='throttled=0x0' for r in d['temps'])
 assert all(r-l==30 for l,r,_ in b) and d['hz']==10
 D[k]['pred']=pred.tolist()
 assert all(abs(o['watts'][j]-o['adc'][j+'_A']*o['adc'][j+'_V'])<1e-8 for o in q for j in h)
M=['ANN','SNN','FLAT','GAP'];R=[];Y=[];W=[]
for m in M:
 g=[r for k,r in D.items() if k.endswith('_'+m)]
 assert sorted(r['order'] for r in g)==['AKKAKA AK'.replace(' ',''),'KAAKAKKA']
 p=np.concatenate([r['pred'] for r in g]);lag=(p[:,0]-p[:,1]+p[:,2])*1000
 Y.append([m,len(p),p[:,2].mean()*1000,*np.percentile(p[:,2]*1000,[50,95,99]),max(lag),int(sum(lag>100))])
 for n in ['AC','PMIC']+h:
  z=np.concatenate([r[n]['delta'] for r in g]);act=np.mean([r[n]['active'] for r in g]);idle=np.mean([r[n]['idle'] for r in g])
  if n in ['AC','PMIC']:R.append([m,n,idle,act,z.mean(),z.std(ddof=1),int(sum(z>0)),act*240,act*100,z.mean()/10])
  else:W.append([m,n,idle,act,z.mean(),z.std(ddof=1),int(sum(z>0))])
print(np.round([r[2:] for r in R],4));print(np.round([r[2:] for r in Y],4))
tables=[]
def fmt(x):return f'{x:.4f}'.replace('.',',') if isinstance(x,float) else str(x)
def table(hd,rr):
 tables.append(dict(columns=hd.split('|'),rows=rr))
 return '<table><tr>'+''.join('<th>'+a+'</th>' for a in hd.split('|'))+'</tr>'+''.join('<tr>'+''.join('<td>'+fmt(a)+'</td>' for a in row)+'</tr>' for row in rr)+'</table>'
H="""<!doctype html><html lang=tr><meta charset=utf-8><title>D1 · Dört modelin 10 Hz enerji ve gecikme karşılaştırması</title><style>body{font:15px/1.5 Segoe UI,Arial;color:#153450;max-width:1160px;margin:4% auto;padding:0 3%}h2,small{color:#08685f}table{width:100%;font-size:13px;border-collapse:collapse;margin:16px 0}th,td{text-align:right;padding:6px}th{background:#173953;color:white}td:first-child,th:first-child{text-align:left}aside,tr:nth-child(even){background:#eef6f5}aside{padding:14px}section{break-before:page}@media print{@page{size:A4 landscape;margin:13mm}body{font-size:12px;margin:0}table{font-size:11px}td,th{padding:4px}}</style><small>11 ARALIK 2026 · D1 / HÜCRE 01 / OUTER00 / SEED 0 · RPi5 + AKD1000</small><h1>10 Hz SoH tahmini · Dört uygulamanın enerji ve gecikme karşılaştırması</h1><aside>Her model 2.400 tahmini zamanında tamamladı. En düşük medyan gecikme GAP’te (0,725 ms), en yüksek değer SNN’de (3,260 ms) ölçüldü. Prizdeki aktif güç 6,386–6,448 W aralığında kaldı. İzlenen RPi5 hatlarında CPU modelleri daha yüksek ek güç gösterdi. Bu deneyden FLAT ve GAP arasında güvenilir bir enerji sıralaması çıkarılamaz.</aside><h2>1 · Sistem ve iç hat maliyeti</h2><p>AC, Tapo P115 üzerinden adaptör dahil tüm sistemi kapsar. PMIC, RPi5’in akım ve gerilimi birlikte okunan 12 hattının toplamıdır. Δ, aktif güçten eşleşen kontrol gücünün çıkarılmasıdır. SS, sekiz çift farkının örnek standart sapmasıdır. Pozitif sütununda pozitif çift sayısı verilmiştir.</p>"""
H+=table('Model|Kaynak|Kontrol W|Aktif W|Δ mW|SS mW|Pozitif / 8|Aktif J|Toplam mJ/tahmin|Ek mJ/tahmin',R)
H+='<p>CPU SNN’de PMIC ek güç ortalaması ANN’den 10,61 mW yüksek. Her ikisinde de sekiz çift pozitif olmakla birlikte çiftler arası değişkenlik büyüktür. FLAT ile GAP arasındaki PMIC farkı yalnızca 0,52 mW düzeyindedir. FLAT’in üç çiftinde fark sıfırın altındadır. GAP için AC farkı −0,64 mW olup enerji üretimi veya tasarrufu göstermez.</p><h2>2 · Gecikme ve zamanlama</h2>'
H+=table('Model|Tahmin|Ort. ms|P50 ms|P95 ms|P99 ms|Planlanan andan bitişe maks. ms|100 ms aşımı',Y)
H+='<p>Hazır girdiden SoH değerine süre ölçüldü. Zamanlama gecikmesi son iki sütuna dahildir. Tüm referans kontrolleri modelin kendi beklenen çıktısıyla 10⁻⁵ toleransında geçti. Bu kontrol modellerin tahmin doğruluğunu karşılaştırmaz. GAP medyanı FLAT’ten yaklaşık %9 düşük, SNN medyanı ANN’den yaklaşık %10,5 yüksekti.</p><section><h2>3 · Aynı protokolde iki oturum</h2><p>Önceki doğrulamada ANN → GAP → GAP → ANN, yeni oturumda SNN → FLAT → FLAT → SNN. Model başına iki blok, blok başına 120 sn tahminsiz kararlılık ve sekiz 30 sn pencere kullanıldı. İlk pencere dahil dört komşu çiftin tamamı hesaba katıldı. K aynı uyku ve zamanlama döngüsünde tahminsiz kontrol, A saniyede 10 tahmindir. Sıra ters çevrilse de işaret her zaman A − K olarak hesaplandı.</p>'
H+=table('Blok|Pencere sırası|Kaynak|Çift 1 mW|Çift 2 mW|Çift 3 mW|Çift 4 mW|Ort. mW',L)
H+='<p>Her aktif pencerede aynı 11 test girdisi sırayla döndürüldü. Batch 1. E29E2 ANN ve LIF-SNN CPU’da PyTorch 2.10.0+cpu, FP32 ve tek iş parçacığıyla çalıştı. E33D FLAT ve GAP, Akida SDK 2.19.3 ile fiziksel karta eşlendi. Her oturumun iki modeli de önceden belleğe alındı ve kontrol edildi. Oturumlar farklı zamanlarda yapıldı. CPU ile kart karşılaştırması farklı modelleri ve girdi boyutlarını da içerir. Yalnızca donanım değişiminin etkisi ayrılamaz.</p></section><section><h2>4 · Kararlılık pencereleri ve kalite denetimi</h2>'
H+=table('Blok|Kaynak|Başlangıç 30 sn W|Son 30 sn W|Kontrol W|Aktif W|Aktif J|Toplam mJ/tahmin|Ek mJ/tahmin',Z)
H+=table('Blok|PMIC n|AC n|AC maks. ara sn|PMIC maks. ara sn|Geç başlangıç ms|P50 ms|P95 ms|P99 ms|Maks. SoH farkı',Q)
H+='<p>Tapo zaman kapsamı sekiz blokta %100. Kısıtlama kontrol noktalarında bayrak görülmedi. Başlangıç ve son 30 sn sütunları kararlılık dönemine aittir. Etkin süre blok başına 120 sn ve model başına 240 sn. Zaman damgaları başlangıç ve bitiş saat farklarına göre doğrusal düzeltildi. PMIC yaklaşık 5 Hz, Tapo yaklaşık 1 Hz. Hat gücü V × I ile bulundu. Pencere sınırlarında doğrusal ara değer kullanılarak trapez integrali alındı. Aktif joule tahmin sayısına bölündü. Ek mJ/tahmin = Δ mW / 10 Hz.</p></section>'
for m in M:
 H+='<section><h2>'+m+' · İç hatların katkısı</h2>'+table('Model|Hat|Kontrol W|Aktif W|Δ mW|SS mW|Pozitif / 8',[r for r in W if r[0]==m])+'<p>Hatlar farklı bileşenlerce paylaşılabilir. Negatif değerler olduğu gibi korundu. PMIC toplamı bağımsız AKD1000 tüketimini ölçmez. Tek D1 hücresi ve iki bloktan gelen sekiz çift bağımsız cihaz oturumları değildir. Bu sonuçlar başka tahmin sıklıklarına genellenemez.</p></section>'
assert len(Z)==16 and len(W)==48
P('00_Dort_Model_10Hz.html').write_text(H+'</html>',encoding='utf8')
P('tables.json').write_text(json.dumps(tables,ensure_ascii=False,indent=1),encoding='utf8')
P('windows.json').write_text(json.dumps({k:{n:v for n,v in r.items() if n!='pred'} for k,r in D.items()},indent=1))
