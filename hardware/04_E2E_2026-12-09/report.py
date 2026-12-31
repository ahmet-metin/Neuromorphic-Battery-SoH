import json,numpy as np,hashlib
from pathlib import Path as P
names=['V–Q kaydını okuma','IC ve maske çıkarımı','Özellik hazırlama','Normalizasyon','Giriş kodlama','Kuantizasyon ve 32 nokta seçimi','Aktarım + AKD1000 çıkarımı','SoH dönüşümü','Uçtan uca']
S={};raw={};T=[]
def stats(x):return [x.mean(),x.std(ddof=1),*np.percentile(x,[50,95,99]),x.max()]
for f in sorted(P('.').glob('*.result')):
 o=json.loads(f.read_text());p=next(P('..').glob('02_CPU*/pilot'))/o['name']
 for ext,h in o['sha'].items():assert hashlib.sha256(p.with_suffix(ext).read_bytes()).hexdigest()==h
 z=np.load(p.with_suffix('.npz'));ref=z['expected_soh'].ravel();a=np.array(o.pop('rows'));i=a[:,0].astype(int);n=len(i)
 assert n>=1000 and n%len(ref)==0 and np.array_equal(i,np.arange(n)%len(ref))
 err=abs(a[:,1]-ref[i]);assert err.max()<=1e-5
 d=np.diff(a[:,3:],axis=1);assert (d>0).all() and np.array_equal(d.sum(1),a[:,-1]-a[:,3])
 D=np.c_[d,d.sum(1)]/1e6;k=f.stem.upper();r=np.array([stats(u) for u in D.T])
 raw[k]=dict(meta=o,columns=['index','soh','reference']+names,unit='ms for timing columns',rows=np.c_[a[:,:3],D].tolist())
 S[k]=dict(n=n,unique=len(ref),max_error=float(err.max()),stages=dict(zip(names,r.tolist())))
 T.append([k,n,*r[-1],r[6,0],100*r[1,0]/r[-1,0]])
 print(k,np.round(r[:,0],5),round(r[-1,4],3),err.max())
assert len(S)==6
P('timings.json').write_text(json.dumps(raw,ensure_ascii=False),encoding='utf8')
P('summary.json').write_text(json.dumps(dict(columns=['mean_ms','sample_sd_ms','p50_ms','p95_ms','p99_ms','max_ms'],models=S),ensure_ascii=False,indent=2),encoding='utf8')
def fmt(x):return f'{x:.4f}'.replace('.',',') if isinstance(x,float) else str(x)
def table(cols,rows):
 return '<table><thead><tr>'+''.join('<th>'+h+'</th>' for h in cols.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+fmt(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table>'
H="""<!doctype html><html lang=tr><meta charset=utf-8><title>SoH tahmininde uçtan uca gecikme · E33D</title><style>body{max-width:1100px;margin:4% auto;padding:0 3%;font:16px/1.55 Segoe UI,Arial;color:#15334b}small,h2{color:#08685f}h1{line-height:1.2}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:7px}th{background:#163a54;color:white}tr:nth-child(even){background:#eff5f7}td:first-child,th:first-child{text-align:left}aside{border-left:4px solid #178477;padding:12px;background:#edf8f4}section{break-before:page}footer{overflow-wrap:anywhere;font-size:13px}@media print{@page{size:A4 landscape;margin:14mm}body{font-size:12px;margin:0}table{font-size:11px}h1{font-size:23px}}</style><small>09 ARALIK 2026 · E33D / PİLOT 04 · RPi5 + AKD1000</small><h1>Gerilim–kapasite eğrisinden SoH tahminine gecikme</h1><aside><b>6.082 ölçüm · 146 farklı kayıt · 6 model · 0 referans sapması</b><br>Ortalama toplam süre 3,915–6,913 ms. En uzun aşama her modelde artımlı kapasite (IC) ve geçerlilik maskesinin hesaplanmasıdır. Bu adım ortalama sürenin %50–68’ini oluşturdu.</aside><h2>Model bazında uçtan uca süreler</h2><p>Tüm süreler milisaniyedir. SDK sütunu aktarım ve fiziksel çıkarımın birlikte ölçülen ortalamasıdır. IC payı, aşama ortalamasının toplam ortalamaya oranıdır.</p>"""
H+=table('Model|Ölçüm|Ort.|Std. sapma|P50|P95|P99|Maks.|SDK|IC %',T)
H+="""<p>GAP ortalamaları eşleşen FLAT modellerinden yaklaşık 0,08 ms düşüktür. Her model tek oturumda ölçüldüğü için küçük farkların bağımsız oturumlarda tekrarlanabilirliği henüz sınanmadı. Üç hücre arasındaki farklar veri özelliklerini ve ön işleme maliyetini de yansıtır.</p>
<h2>Ölçüm sınırı</h2><p>Başlangıç, cihazdaki tek gözlemin NPZ dosyasını açmadan hemen öncedir. Bitiş, fiziksel kartın çıktısının Python sayısal SoH değerine dönüştürüldüğü andır. Tekrarlanan dosya erişiminde işletim sistemi önbelleği açıktır. Sonuçlar hazır gerilim ve kapasite eğrisinin uygulamaya ulaşmasından sonraki işlem süresini temsil eder.</p>
<p>Bataryanın fiziksel şarj süresi, özgün CSV/MAT/arşivlerin ayrıştırılması, eğrilerin dosyalara bölünmesi, ilk referansın hazırlanması, model yükleme, eşleme ve ön çıkarım süreleri kapsam dışıdır. D1 ve D2 için ilk eğrinin IC referansı bellekte tutuldu. D2 ve D3 çevrim bilgisini kullandı. Önceki hazır tensör ölçümüyle başlangıç noktaları farklıdır.</p>
<section><h2>Yöntem ve doğrulama</h2><p>Önceden seçilmiş outer00, seed 0, FLAT ve GAP modelleri kullanıldı. S71 okuyucuları ile UofM hücre 01, Oxford hücre 1 ve UConn hücre 51 kayıtları çıkarıldı. UConn için daha önce ham veriye karşı doğrulanan ara kayıt kullanıldı. Her dosyada gerilim, kapasite, çevrim ve RPT kimliği bulunur. Batch boyutu 1’dir.</p>
<p>Sıra D2 GAP, D1 FLAT, D3 GAP, D2 FLAT, D1 GAP, D3 FLAT. Model kartta hw_only ile eşlendi. Ön çıkarımdan sonra tam sayı çıktılarının arşivle eşitliği tüm test kümesinde doğrulandı. Zamanlama öncesinde tüm eğriler bir tur işlendi. Her ölçümde yeniden üretilen uint8 [5,32,3] tensörü ve SoH değeri son zaman damgasından sonra denetlendi. Kabul toleransı 10⁻⁵. Hiçbir uç değer çıkarılmadı.</p>
<p>perf_counter_ns ile aynı çağrı içinde dokuz zaman damgası alındı. Aşama farklarının toplamı her satırda doğrudan ölçülen toplamla aynıdır. SDK predict çağrısının içinde aktarım ile çıkarım ayrıştırılmadı. Yüzdelikler tekil gözlemler üzerinden hesaplandı. Standart sapmada n−1 kullanıldı. Tekrar sayısı bağımsız batarya sayısını artırmaz.</p>"""
H+=table('Veri|Hücre|Kayıt|Tur/model|Ölçüm/model|IC penceresi',['D1 01 11 91 1001 3,50–4,00V'.split(),'D2 1 78 13 1014 3,70–4,00V'.split(),'D3 51 57 18 1026 3,20–3,426V'.split()])
H+='<p>IC hesabında gerilim adımı 2 mV, histerezis 1 mV ve kapasite adımı nominal kapasitenin binde biridir. Özellik hazırlama yeniden örnekleme, referans ve çevrim özelliklerini kapsar. Normalizasyonda arşivdeki eğitim istatistikleri ve ±3 kırpma kullanıldı. Kodlama değer, maske ve konum kanallarını oluşturur. Kuantizasyon aşaması yuvarlama, uint8 dönüşümü ve 32 konumun seçimini içerir.</p></section>'
for k,r in S.items():
 o=raw[k]['meta'];st=r['stages'];H+=f'<section><small>{o["name"]} · {r["n"]} ölçüm</small><h2>{k} · Aşama dağılımları (ms)</h2>'
 H+=table('Aşama|Ortalama|Std. sapma|P50|P95|P99|Maksimum|Pay %',[[h,*v,100*v[0]/st[names[-1]][0]] for h,v in st.items()])
 H+=f'<p>En büyük mutlak SoH sapması {r["max_error"]}. Başlangıç ve bitiş okumaları {o["before"][0]} / {o["after"][0]}. Kısıtlama bayrakları {o["before"][1]} / {o["after"][1]}.</p><footer>Akida {o["sdk"]} · NumPy {o["numpy"]} · Python {o["python"].split()[0]} · {o["os"]}<br>FBZ SHA-256 {o["sha"][".fbz"]}<br>Test NPZ SHA-256 {o["sha"][".npz"]}</footer></section>'
P('00_Uctan_Uca_Gecikme.html').write_text(H+'</html>',encoding='utf8')
