import numpy as np,json
from pathlib import Path as P
A={};pairs=[];info=[];rates=[];rails=[];checks=[]
for f in sorted(P('sensitivity10').glob('P*.json')):
 d=json.loads(f.read_text());k=d['key'];q=d['rows'];b=d['bounds'];a=b[0][0];e=b[-1][1];u,v=d['sync'];w=d['power']
 x=np.array([r['mid'] for r in q]);h=list(q[0]['watts']);Y=np.array([list(r['watts'].values()) for r in q]);adc=np.array([list(r['adc'].values()) for r in q])
 assert all(list(r['watts'])==h and len(h)==12 for r in q) and w['kapsama']==1
 y=Y.sum(1);z=np.array(w['ornekler'],float);t=a+(z[:,0]-a-u[1])/(1+(v[1]-u[1])/(e-a))
 def avg(xx,yy,l,r):
  X=np.r_[l,xx[(xx>l)&(xx<r)],r];return float(np.trapezoid(np.interp(X,xx,yy),X)/(r-l))
 def means(xx,yy):return np.array([avg(xx,yy,l,r) for l,r,_ in b])
 tap=means(t,z[:,1]);on=np.array([o in ['active','on'] for _,_,o in b])
 info.append([k,len(q),len(q)/sum(r-l for l,r,o in b if o!='off'),np.median([r['seconds'] for r in q])*1000,w['n'],w['ortalama_w'],w['en_buyuk_bosluk_sn'],abs(u[1]-v[1])*1e3])
 rec=dict(info=info[-1],tapo=tap.tolist(),bounds=b)
 if k=='P1':
  print('same',np.mean(np.all(np.diff(adc,axis=0)==0,axis=1)),np.mean(np.diff(Y[:,h.index('VDD_CORE')])==0),np.median(np.diff(x))*1000)
 if k=='P2':
  for key,xx,yy in [('AC',t,z[:,1]),('PMIC',x,y)]+[(j,x,Y[:,i]) for i,j in enumerate(h)]:
   m=np.array([avg(xx,yy,l,l+30) for l in np.arange(a,e,30)])
   checks.append([key,m.mean(),np.std(yy,ddof=1)*1000,m.std(ddof=1)*1000,np.abs(np.diff(m)).mean()*1000])
  print(checks[:2])
 if k>='P3':
  def diff(m):
   z=(m[on]-m[~on])*1000
   return [m[~on].mean(),m[on].mean(),z.mean(),z.std(ddof=1),int(sum(z>0)),*z]
  vals={'AC':tap}
  if k!='P3':
   vals['PMIC']=means(x,y);pred=np.array(d['pred']);hz=d['hz']
   assert len(pred)==120*hz and max(abs(pred[:,4]-pred[:,5]))<=1e-5
   rates.append([k,len(pred),len(pred)/120,*np.percentile(pred[:,2]*1000,[50,95,99]),max((pred[:,0]-pred[:,1])*1000),max(abs(pred[:,4]-pred[:,5]))])
   for i,j in enumerate(h):rails.append([k,j,*diff(means(x,Y[:,i]))[:5]])
  for key,m in vals.items():
   g=diff(m);pairs.append([k,key,*g]);print(k,key,np.round(g,3))
   rec[key]=dict(windows=m.tolist(),delta_mW=g[5:],mean_mW=g[2],active_j=g[1]*on.sum()*30,total_mj=g[1]*1000/hz if k!='P3' else None,extra_mj=g[2]/hz if k!='P3' else None)
 A[k]=rec
print('rates',np.round([r[3:6] for r in rates],3))
P('summary.json').write_text(json.dumps(dict(phases=A,noise=checks,rails=rails,rates=rates),indent=1))
def fmt(x):return f'{x:.4f}'.replace('.',',') if isinstance(x,float) else str(x)
def table(cols,rows):
 return '<table><tr>'+''.join('<th>'+v+'</th>' for v in cols.split('|'))+'</tr>'+''.join('<tr>'+''.join('<td>'+fmt(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'
H="""<!doctype html><html lang=tr><meta charset=utf-8><title>D1 · Tapo ve PMIC hassasiyeti</title><style>body{font:15px/1.5 Segoe UI,Arial;color:#15314b;margin:4% auto;max-width:1120px;padding:0 3%}h2,small{color:#086859}table{width:100%;border-collapse:collapse;font-size:13px;margin:15px 0}td,th{text-align:right;padding:6px}th{background:#183853;color:white}td:first-child,th:first-child{text-align:left}aside,tr:nth-child(even){background:#eef6f6}aside{padding:13px}section{break-before:page}@media print{@page{size:A4 landscape;margin:13mm}body{font-size:12px;margin:0}table{font-size:11px}td,th{padding:4px}}</style><small>10 ARALIK 2026 · D1 / HÜCRE 01 / SEED 0 · DUYARLILIK PİLOTU</small><h1>Seyrek SoH tahminlerinin ek enerji maliyeti</h1><aside>28 dakika net ölçüm, 2.640 tahmin, sıfır referans sapması. 30 saniyelik boşta ortalamaların standart sapması prizde 50,49 mW, 12 iç hat toplamında 15,33 mW oldu. İç hatlar daha az dalgalandı. Ancak 10 Hz ve 1 Hz’de ek enerjinin büyüklüğü ve işareti güvenilir biçimde belirlenemedi.</aside>
<h2>1 · Tahminli ve tahminsiz pencereler</h2><p>P4 saniyede 10, P5 saniyede 1 tahmindir. Her satır dört çiftin sonucudur. Δ = aktif − kontrol. SS çift farklarının örnek standart sapmasıdır. Son sütun pozitif çift sayısını gösterir.</p>"""
H+=table('Koşul|Kaynak|Kontrol W|Aktif W|Δ mW|SS mW|Pozitif / 4',[r[:7] for r in pairs[1:]])
H+='<p>AC, adaptör dahil sistemin prizden çektiği gücü gösterir. PMIC, Pi5 üzerinde akım ve gerilimi birlikte okunabilen 12 hattın toplamıdır. Bu sınırlar farklıdır. Daha küçük standart sapma, cihazın mutlak doğruluğunu veya AKD1000’in bağımsız gücünü göstermez.</p><h2>2 · Pencere sırasına duyarlılık</h2>'
H+=table('Koşul|Kaynak|Çift 1 mW|Çift 2 mW|Çift 3 mW|Çift 4 mW|Son üç ort. mW',[[*r[:2],*r[7:],np.mean(r[8:])] for r in pairs[1:]])
H+='<p>Her model ve hızda ilk çiftin farkı iki ölçüm kaynağında da negatif. İlk kontrol penceresinin yüksek oluşu ortalamayı etkiliyor. İlk çifti dışarıda bırakan sütun yalnızca duyarlılık kontrolüdür. Ana sonuç tüm çiftleri içerir. Isınma, blok sırası veya zamanla değişen arka plan yükü bu tasarımla birbirinden ayrılamaz.</p><section><h2>3 · Örnekleme ve boşta dalgalanma</h2>'
H+=table('Faz|PMIC n|Okuma/sn¹|P50 okuma ms|Tapo n|Tapo W|Maks. boşluk sn|Saat farkı değişimi ms',info)
H+='<p>¹ Okuyucunun açık olduğu süre esas alındı. P1’de 120 saniyede 5.037 komut yanıtı alındı. Ardışık 12 hat okumalarında tüm ADC alanları birlikte aynı kalmadı. VDD_CORE güç değeri geçişlerin %8,8’inde değişmedi. Bu gözlemler ADC donanımının bağımsız yenileme hızını belirlemez. P2–P5’te 160–240 ms aralığında değişken örnekleme kullanıldı. Her PMIC okumasına çağrının orta noktası atandı. Tapo saatine geçişte başlangıç ve bitiş ofsetleri arasında doğrusal düzeltme yapıldı. Tapo zaman kapsamı tüm fazlarda %100.</p>'
H+=table('P2 · Hat|Ort. W|Tekil SS mW|30 sn ort. SS mW|Komşu ort. mutlak fark mW',checks)
H+='<p>P2 beş dakika boşta ve okuyucu açıkken ölçüldü. On ayrı 30 saniyelik pencere kullanıldı. Tüm güç serilerinde pencere sınırları doğrusal ara değerlerle, dış uçlar en yakın örnekle tamamlandı ve trapez yöntemiyle integral alındı.</p></section><section><h2>4 · Okuyucunun yükü ve tahmin zamanlaması</h2>'
H+=table('Faz|Kaynak|Kapalı W|Açık W|Δ mW|SS mW|Pozitif / 5',[pairs[0][:7]])
H+='<p>P3’te çıkarım yapılmadı. Beş adet 30 sn kapalı ve beş adet 30 sn açık pencere çiftler halinde karşılaştırıldı. PMIC kapalı iken öz tüketimini iç hatlardan ölçmek mümkün olmadığından Tapo kullanıldı. −20,56 mW ortalama fark ve 40,20 mW standart sapma ile okuyucunun net yükü belirlenemedi. Herhangi bir düzeltme çıkarılmadı.</p>'
H+=table('Koşul|n|Gerçek Hz|P50 ms|P95 ms|P99 ms|Maks. geç başlama ms|Maks. SoH farkı',rates)
H+='<p>RPi5 üzerinde tek iş parçacıklı PyTorch ANN ve fiziksel AKD1000 üzerinde E33D GAP, batch 1. İki model de bellekte tutuldu. Ön çıkarım ve 11 gözlemin kontrolü ölçüm öncesinde yapıldı. Sıra kontrol, aktif, aktif, kontrol, aktif, kontrol, kontrol, aktif. Her pencere 30 sn. Kontrol aynı zamanlama döngüsünü çıkarım yapmadan yürüttü. PMIC her iki koşulda açıktı. P50–P99 hazır girdiden SoH değerine kadardır. Referans toleransı 10⁻⁵.</p><h2>5 · Aktif pencere enerjisi</h2>'
H+=table('Koşul|Kaynak|Aktif J|Toplam mJ/tahmin|Gözlenen ek mJ/tahmin',[[k,j,r[j]['active_j'],r[j]['total_mj'],r[j]['extra_mj']] for k,r in A.items() if k.startswith(('P4','P5')) for j in ['AC','PMIC']])
H+='<p>Aktif süre 120 sn. Ek enerji = ortalama güç farkı / gerçekleşen sıklık. Negatif değerler ölçüm kontrastıdır. Fiziksel enerji kazancı anlamı taşımaz. Dört çift bağımsız cihaz oturumları değildir. Bu pilotla enerji üstünlüğü veya algılama eşiği ilan edilemez. Dakikada bir senaryo test edilmedi.</p></section>'
for i in range(0,len(rails),12):
 H+='<section><h2>'+rails[i][0]+' · İç hat ayrıntıları</h2>'+table('Hat|Kontrol W|Aktif W|Δ mW|SS mW|Pozitif / 4',[r[1:] for r in rails[i:i+12]])+'<p>Hat başına güç akım ile gerilimin çarpımıdır. Ortak besleme hatları belirli bir bileşene tahsis edilmedi. Ayrı hat sonuçları keşif amaçlıdır.</p></section>'
P('00_Hassasiyet.html').write_text(H+'</html>',encoding='utf8')
print(info[0],len(rails),max(r[6] for r in rates))
