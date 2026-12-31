import json,math,re,statistics as s,hashlib
from pathlib import Path as P
V=[json.loads(l) for l in open('resources09.jsonl')]
A=json.loads(P('shapes.json').read_text(encoding='utf-8-sig'))
base=next(P('..').glob('02_CPU*'));B=json.loads((base/'rpi_check/verified.json').read_text())
def fmt(v):return f'{v:.3f}'.replace('.',',') if isinstance(v,float) else str(v)
def tab(h,rows):
 return '<table><tr>'+''.join('<th>'+x+'</th>' for x in h.split('|'))+'</tr>'+''.join('<tr>'+''.join('<td>'+fmt(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'
def cnt(o):return sum(math.prod(x) for x in o['vars'].values())
S={};files=[];hw=[];ram=[];tim=[];per=[];perf=[]
assert len(V)==30
for k in sorted(set(o['name'] for o in V)):
 g=[v for v in V if v['name']==k];r=g[0];ds=k[5:7];arm=k.split('_')[-2];n=ds+' '+arm.upper()
 assert len(g)==5 and all(o['sha']==hashlib.sha256((base/'pilot'/(k+'.fbz')).read_bytes()).hexdigest() and max(o['errors'])<=1e-5 and all(o[h]==r[h] for h in ['components','layers','external','size']) for o in g)
 f,q=[A[ds+arm+w+'.h5'] for w in ['float','quantized']]
 layers=r['layers'];W=sum(math.prod(l['variables']['weights']) for l in layers)
 assert W+17==cnt(f)==cnt(q)-6 and all(l['bits']==b for l,b in zip(layers,[[8,8,4],[4,4,4],[4,4,4],[4,4,1]]))
 files.append([n,f['size'],q['size'],r['size'],W,cnt(f),cnt(q)])
 npcount,skip,ext=map(int,re.search(r'\[1, 1, 1\]\s+1\s+4\s+(\d+)\s+(\d+)\s+(\d+)',r['summary']).groups())
 assert ext==r['external'] and r['components']==({'Type.HRC':1,'Type.CNP1':24,'Type.FNP2':1,'Type.FNP3':1} if arm=='flat' else {'Type.HRC':1,'Type.CNP1':24,'Type.FNP3':2})
 code=int(re.search(r'size: (\d+) bytes',r['summary'])[1])
 clocks=[c[0] for a in g for c in a['clocks']]
 hw.append([n,len(layers),npcount,skip,ext,code,s.median(clocks),s.median([a['clocks'][-1][1] for a in g])])
 def prev(mode,h):
  z=[a[h] for a in B if a['series']=='main' and a['mode']==mode and a['model']==k];assert len(z)==5
  return s.mean(z)
 ram.append([n,prev('akida','rss_mb'),prev('chip','rss_mb'),*[s.mean(a['rss'][i] for a in g)/1e6 for i in range(4)],s.mean(s.mean(a['ram']) for a in g)/1e6])
 def ms(h):return [a[h]/1e6 for a in g]
 t=ms('load_ns');tim.append([n,s.mean(t),s.stdev(t),s.median(t),min(t),max(t),s.mean(ms('map_ns')),s.mean(ms('prime_ns'))])
 perf.append([n,*[prev('chip',h) for h in ['rmse','mae','p50_ms','total_mj','extra_mj']]])
 per.append('<section><h2>'+n+' · Katmanlar ve tekrarlar</h2>'+tab('Katman|Çıkış|Çekirdek|Ağırlık|Eşik|Adım|G / W / A bit',[[l['name'],'×'.join(map(str,l['dims'])),'×'.join(map(str,l['variables']['weights'])),*[math.prod(l['variables'][j]) for j in ['weights','threshold','act_step']],'/'.join(map(str,l['bits']))] for l in layers])+tab('Tekrar|Yükleme ms|Eşleme ms|Ön çıkarım ms|RSS MB¹|Test sayısı|En büyük sapma|Çıkarım çevrimi P50',[[a['repeat'],a['load_ns']/1e6,a['map_ns']/1e6,a['prime_ns']/1e6,s.mean(a['ram'])/1e6,len(a['errors']),max(a['errors']),s.median(c[0] for c in a['clocks'])] for a in g])+'<p>¹ Her tahminden sonraki süreç RSS ortalaması. G / W / A sırasıyla giriş, ağırlık ve etkinleştirme bitleridir. SHA-256 · '+r['sha']+'</p><pre>'+r['summary']+'</pre></section>')
 print(n,files[-1][3:],*[round(x,3) for x in [ram[-1][1],tim[-1][1],tim[-1][-2]]],hw[-1][-2:])
H="""<!doctype html><html lang=tr><meta charset=utf-8><title>FLAT ve GAP · Donanım kaynakları</title><style>body{font:15px/1.5 Segoe UI,Arial;color:#163249;max-width:1100px;margin:4% auto;padding:0 3%}h2,small{color:#086558}table{width:100%;font-size:14px;border-collapse:collapse;margin:18px 0;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:6px}td:first-child,th:first-child{text-align:left}th{background:#173950;color:white}tr:nth-child(odd),pre,aside{background:#eef6f5}aside,pre{padding:12px}pre{font:12px/1.2 Consolas,monospace}section{break-before:page}p{overflow-wrap:anywhere}@media print{@page{size:A4;margin:13mm}body{font-size:11px;margin:0}table{font-size:10px}td,th{padding:4px}pre{font-size:9px}}</style><small>09 ARALIK 2026 · E33D · PİLOT 05 · RASPBERRY PI 5 + AKD1000</small><h1>FLAT ve GAP modellerinin kaynak kullanımı</h1><aside>GAP, üç test hücresinde de FBZ boyutunu %88,2 ve çekirdek ağırlığı ile bias toplamını %92,3 azalttı. Eşleme için gereken harici bellek 46.336 bayttan sıfıra indi. Her iki mimari de 26 nöromorfik işlem birimi (NP) kullandı.</aside><h2>1 · Dosya boyutu ve parametreler</h2>"""
tables=[]
def add(h,rows):
 tables.append(dict(columns=h.split('|'),rows=rows));return tab(h,rows)
H+=add('Model|Float H5 B|QAT H5 B|FBZ B|Ağırlık|Ağırlık + bias|QAT toplam',files)
H+='<p>H5 dosyalarında model_weights altındaki dizilerin elemanları sayıldı. İki tam bağlı katmanda 16 + 1 bias bulunur. QAT ayrıca üç çift aralık ve ölçek değişkeni içerir. FBZ katmanlarında ağırlıklardan ayrı olarak 57 eşik ve 57 aktivasyon adımı vardır. Bu farklı gösterimler birbirine eklenmedi. Boyutlar bayt cinsindendir.</p><p>GAP ile özellik çıkışı 5×32×24 yerine 1×1×24 olur. Böylece soh_latent katmanı 3.840 yerine 24 giriş alır ve ağırlıkları 61.440’tan 384’e iner. Diğer üç katmanın ağırlık sayısı aynıdır.</p><h2>2 · Fiziksel eşleme ve SDK sayaçları</h2>'
H+=add('Model|Katman|NP|Skip DMA|Harici B|Program B|Çıkarım P50|Program P50',hw)
H+='<p>Her model tek donanım dizisinde 1 HRC ve 24 CNP1 kullanır. FLAT ayrıca 1 FNP2 ve 1 FNP3, GAP ise 2 FNP3 kullanır. Harici bellek SDK eşleme gereksinimidir. Program boyutu SDK özetindeki donanım dizisi boyutudur. Son iki sütun saat çevrimidir. Çıkarım için tüm geçerli tahminlerin, programlama için her tekrardaki son program sayacının medyanı alındı.</p><p><b>Sayaç sınırları.</b> Fiziksel nöron sayısı ve spike toplamı kullanılan SDK arayüzünde sunulmadı. NP sayısı ve katman çıkış boyutları fiziksel nöron sayısı olarak kullanılamaz. Model ve katman MAC alanları 0 döndürdü. Bu değer geçerli bir işlem sayısı olarak yorumlanmadı. Çevrim sayıları işlem sayısına dönüştürülmedi.</p><section><h2>3 · Yükleme ve başlatma süreleri (ms)</h2>'
H+=add('Model|Yükleme ort.|SS|P50|Min.|Maks.|Eşleme ort.|Ön çıkarım ort.',tim)
H+='<p>Beş karışık blokta her model yeni bir Python sürecinde açıldı (tohum 761). Yükleme yalnızca akida.Model ile FBZ açılışıdır. Cihaz keşfi ve kütüphane başlatma hariçtir. İşletim sistemi önbelleği temizlenmedi. map(hw_only=True) ve ilk predict ayrı ölçüldü. İlk çağrı kartı programlama maliyetini içerebilir. SS örnek standart sapmasıdır.</p><h2>4 · İşlem belleği (RSS, ondalık MB)</h2>'
H+=add('Model|CPU¹|AKD¹|Taban|Yüklü|Eşlenmiş|İlk tahmin|Test ort.',ram)
H+='<p>¹ Önceki 90 koşuluk karşılaştırmada aynı FBZ için beş adet 120 saniyelik aktif pencerenin süreç RSS ortalamaları. CPU yazılım SDK’sını, AKD ise kartı kullanan ana süreci gösterir. Son beş sütun bu çalışmanın kısa ölçümleridir. Taban okuması SDK, test verileri ve cihaz keşfi sonrasındadır. RSS yorumlayıcı ve ortak kütüphaneleri içerir. Modelin tek başına kapladığı bellek veya tepe değer olarak yorumlanamaz.</p><h2>5 · Önceki fiziksel kart sonuçlarıyla bağlantı</h2>'
H+=add('Model|RMSE|MAE|P50 ms|Toplam mJ/tahmin|Ek mJ/tahmin',perf)
H+='<p>Önceki ana serinin beş koşu ortalamaları. Enerji, adaptör dahil tüm sistem içindir. Bu çalışmada güç yeniden ölçülmedi. Tek hücre ve seed 0 ile kaynak farklarının doğruluk ve enerji üzerindeki nedensel etkisi belirlenemez.</p><p>D1 hücre 01, D2 hücre 1, D3 hücre 51 · outer00 · batch 1. Her ön çıkarımdan sonra tüm test örnekleri çalıştırıldı. 1.460 tahmin 10⁻⁵ toleransında doğrulandı. SDK '+r['sdk']+' · Python '+r['python'].split()[0]+' · '+r['os']+'</p></section>'
P('00_Kaynak_Raporu.html').write_text(H+''.join(per)+'</html>',encoding='utf8')
P('tables.json').write_text(json.dumps(tables,ensure_ascii=False,indent=2),encoding='utf8')
print(sum(len(a['errors']) for a in V),max(max(a['errors']) for a in V))

