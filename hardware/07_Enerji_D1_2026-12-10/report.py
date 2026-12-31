import json,numpy as np,statistics as s
from pathlib import Path as P
def read(p):return json.loads(p.read_text())
A=[];B=read(next(P('..').glob('02_CPU*/rpi_check/verified.json')))
for i in range(1,13):
 d=P('rates10')/f'{i:02}';d=d/(d/'ok').read_text().strip()
 r=read(d/'result.json');t=read(d/'telemetry.json');z=np.load(d/'trace.npz');p=t['power'];w=p['active'];n=r['count'];hz=r['hz']
 assert n==[1200,120,30][(i-1)//4]==len(z['soh']) and np.max(abs(z['soh']-np.resize(z['ref'],n)))<=1e-5
 assert all(p[u]['kapsama']==1 for u in ('idle','active','post'))
 lag=z['start_s']-np.arange(n)/hz;assert max(lag)<1/hz and len(lag)==n
 assert abs(w['enerji_j']*1000/n-r['total_mj'])<1e-6
 r.update(j=w['enerji_j'],samples=w['n'],gap=w['en_buyuk_bosluk_sn'],pre=p['idle']['ortalama_w'],post=p['post']['ortalama_w'],lag_ms=float(max(lag)*1000),diff_mw=1000*(r['active_w']-r['idle_w']),sd_w=float(np.std([v[1] for v in w['ornekler']],ddof=1)),duration=w['sure_sn'])
 A.append(r)
assert len(set((r['model'],r['hz']) for r in A))==12
def name(r):return r['model'].split('_')[-2].upper()+' · AKD' if r['mode']=='chip' else r['model'][3:]+' · CPU'
def fmt(v):return f'{v:.4f}'.replace('.',',') if isinstance(v,float) else str(v)
def tab(h,rows):return '<table><tr>'+''.join('<th>'+v+'</th>' for v in h.split('|'))+'</tr>'+''.join('<tr>'+''.join('<td>'+fmt(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'
def rows(fields):return [[r['index'],name(r)]+[r[h] for h in fields.split()] for r in A]
print(sum(r['count'] for r in A),max(r['lag_ms'] for r in A),set(str(r['throttling']) for r in A))
H="""<!doctype html><html lang=tr><meta charset=utf-8><title>D1 · Zamanlanmış SoH tahminleri</title><style>body{font:15px/1.5 Segoe UI,Arial;color:#173850;max-width:1160px;margin:4% auto;padding:0 2%}h2,small{color:#08685f}table{width:100%;font-size:13px;border-collapse:collapse;margin:16px 0}th,td{text-align:right;padding:6px}th{background:#173953;color:white}td:nth-child(2){text-align:left}tr:nth-child(even),aside{background:#edf6f5}aside{padding:14px}section{break-before:page}@media print{@page{size:A4 landscape;margin:13mm}body{margin:0;font-size:12px}table{font-size:10px}}</style><small>10 ARALIK 2026 · GERÇEKÇİ KULLANIM · D1 / HÜCRE 01 / SEED 0</small><h1>Tahmin sıklığına göre sistem enerjisi</h1><aside>12 koşu ve 5.400 tahminde referans sapması görülmedi. Sistem yaklaşık 6,35–6,40 W tüketti. 12 koşunun 11’inde aktif ortalama, iki boşta pencerenin ortalamasından düşük çıktı. Bu ölçümle tek tahminin ek enerjisi güvenilir biçimde ayrıştırılamadı.</aside><h2>1 · Prizden ölçülen güç ve enerji</h2>"""
H+=tab('No|Model|Hz hedef|Boşta W|Aktif W|Fark mW|Aktif J|Toplam mJ/tahmin|Ek mJ/tahmin',rows('hz idle_w active_w diff_mw j total_mj extra_mj'))
H+='<p>RPi5, AKD1000 ve adaptör birlikte Tapo P115 ile ölçüldü. Kart CPU deneylerinde de takılıydı. Aktif pencere enerjisi, zaman damgalı güç serisinin trapez integraliyle hesaplandı. Toplam enerji tahmin sayısına bölündü. Ek enerji hesabında ön ve son boşta güç ortalaması ile aktif sürenin çarpımı çıkarıldı. Negatif farklar olduğu gibi gösterildi. Bunlar enerji üretimi ya da tasarruf kanıtı değildir.</p><p>Dakikada bir tahminde, yaklaşık 6,4 W × 60 s = 384 J/tahmin değerinin büyük kısmı sistemin bekleme tüketimidir. Bir saniye civarında örnek alan priz milisaniyelik kısa yükleri kaçırabilir. Her koşul bir kez ölçüldü. Taban kayması, ölçüm sıklığı ve tekrar eksikliği nedeniyle modeller arasında kesin enerji sıralaması yapılamaz.</p><section><h2>2 · Sıklık ve gecikme doğrulaması</h2>'
H+=tab('No|Model|Hedef Hz|Gerçek Hz|Tahmin|Süre sn|Ort. ms|P50 ms|P95 ms|P99 ms|En geç başlama ms',rows('hz rate count elapsed mean_ms p50_ms p95_ms p99_ms lag_ms'))
H+='<p>Gerçek sıklık tahmin sayısı / aktif süre olarak hesaplandı. Son sütun planlanan zaman ile çağrı öncesi kaydedilen başlangıç arasındaki en büyük farktır. Süreler hazır girdiden SoH dönüşümüne kadardır. Uyku süresi gecikmeye dahil edilmedi. Girdiler 11 test gözleminden döngüsel seçildi. Doğruluk kontrolü her modelin kendi referansına karşı 10⁻⁵ mutlak toleransla yapıldı.</p><p>CPU tarafında E29E2 ANN ve LIF-SNN, kartta E33D FLAT ve GAP kullanıldı. Farklı model aileleri ve girdi boyutları nedeniyle sonuçlar yalnızca bu dört uygulamayı temsil eder. Her model bellekte tutuldu. Ön çıkarım ve referans kontrolü sonrasında 60 sn boşta, 10 sn ısınma, 120 veya 1.800 sn aktif ve 60 sn boşta ölçüldü. Bekleme, monoton saat ve uyku çağrılarıyla sağlandı. Her hız grubunda model sırası karıştırıldı.</p></section><section><h2>3 · Ölçüm kalitesi ve sistem yükü</h2>'
H+=tab('No|Model|Ön W|Son W|Aktif SS W|Örnek|En uzun boşluk sn|CPU %|RSS MB|En yüksek °C',rows('pre post sd_w samples gap cpu_pct rss_mb max_C'))
H+='<p>Ön, aktif ve son pencerelerde zaman kapsamı %100. SS aktif güç örneklerinin standart sapmasıdır, cihazın doğruluk sınırını göstermez. Ayrıntılı zaman serileri, süreç bilgileri ve sıcaklıklar ham arşivdeki telemetry.json dosyalarındadır.</p><h2>4 · Sürekli maksimum hız referansı</h2>'
C=[]
for r in A[:4]:
 g=[u for u in B if u['series']=='main' and u['mode']==r['mode'] and u['model']==r['model']];assert len(g)==5
 C.append([','.join(str(u['index']) for u in g),name(r),*[s.mean(u[k] for u in g) for k in ['rate','active_w','total_mj','extra_mj','p50_ms']]])
H+=tab('Önceki koşular|Model|Tahmin/sn|Aktif W|Toplam mJ/tahmin|Ek mJ/tahmin|P50 ms',C)+'<p>Önceki 90 koşuluk ana seriden eşleşen beşer koşunun ortalaması alındı. Bu koşular yeni pilotun 12 ölçümüne dahil değildir. Sürekli yükte bekleme süresi olmadığı için tahmin başına sistem enerjisi seyrek çalışmaya doğrudan taşınamaz.</p></section>'
P('00_D1_Enerji.html').write_text(H+'</html>',encoding='utf8')
P('summary.json').write_text(json.dumps(dict(pilot=A,continuous=C),indent=1))
for i in range(0,12,4):print([(min(r[k] for r in A[i:i+4]),max(r[k] for r in A[i:i+4])) for k in ['active_w','total_mj']])
