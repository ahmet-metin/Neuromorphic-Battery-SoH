from series import *
import numpy as np,statistics as s
V=[json.loads(l) for p in 'ABCD' for l in open(p+'.jsonl')]
assert len(V)==246 and len({r['boot'] for r in V if r['phase'] in 'CD'})==96
assert len({r['pid'] for r in V if r['phase']=='B'})==75
events=json.loads(P('donguler.json').read_text())
assert sum(e[1]=='plug' and 'OFF' in e[2] and 'True' in e[2] for e in events)==12
for r in V:
 z=np.load(P('models')/r['k']/'hardware_vectors.npz');ref=z['expected_integer'].ravel();y=z['expected_soh'].ravel()
 assert np.array_equal(ref,r['raw']) and max(abs(y-r['soh']))<=1e-5 and r['second']['raw']==ref[0] and r['second']['err']<=1e-5
 assert (r['first']['raw']!=ref[0])==(r['first']['err']>1e-5)
def fmt(x):return ('%.6f'%x).replace('.',',') if isinstance(x,float) else str(x)
def tab(h,rows):return '<table><tr>'+''.join('<th>'+v+'</th>' for v in h.split('|'))+'</tr>'+''.join('<tr>'+''.join('<td>'+fmt(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'
def group(p,k):return [r for r in V if r['phase']==p and r['k'].endswith(k)]
def rate(g):return str(sum(r['first']['err']>1e-5 for r in g))+'/'+str(len(g))
def name(k):return k[:2]+' · '+json.loads(P('cases.json').read_text())[k]+' · '+k.split('_')[2][-1]
H="""<!doctype html><html lang=tr><meta charset=utf-8><title>AKD1000 ilk tahmin analizi</title><style>body{max-width:1080px;margin:4% auto;padding:0 3%;font:15px/1.5 Segoe UI,Arial;color:#16344b}h2,small{color:#08695e}table{width:100%;border-collapse:collapse;font-size:14px;margin:14px 0}th,td{padding:6px;text-align:right}th{background:#173954;color:white}tr:nth-child(odd),aside{background:#eef6f5}td:first-child,th:first-child{text-align:left}aside{padding:14px}section{break-before:page}@media print{@page{size:A4 landscape;margin:14mm}body{margin:0;font-size:12px}td,th{padding:4px}table{font-size:11px}}</style><small>10 ARALIK 2026 · E33D · RPi5 + AKD1000 · AKIDA SDK 2.19.3</small><h1>Başlangıç koşullarına göre ilk SoH tahmininin güvenilirliği</h1><aside>246 başlangıçta 22 ilk tahmin referanstan saptı. Hepsi FLAT modellerindeydi. Aynı girdinin ikinci çağrısında 246/246 sonuç doğruydu. Ardından işlenen 12.816 test örneğinin tam sayı ve SoH kontrollerinde sapma görülmedi.</aside>"""
labels=['A · Aynı süreçte model yükleme','B · Yeni Python süreci','C · RPi5 yeniden başlatma','D · Beslemeyi kesip açma']
H+=tab('Koşul|FLAT ilk hata/deneme|GAP ilk hata/deneme|İkinci hata|Test örneği',[[l,rate(group(l[0],'flat')),rate(group(l[0],'gap')),0,sum(r['n'] for r in group(l[0],''))] for l in labels])
H+='<h2>Önerilen başlatma protokolü</h2><p>Fiziksel eşleme sonrasında bilinen bir kontrol girdisini iki kez çalıştırın. İlk sonucu uygulamaya vermeyin. İkinci ham çıktı referansa eşitse ve mutlak SoH sapması 0,00001 değerini aşmıyorsa gerçek tahminlere geçin. Aksi durumda çıktıyı durdurup olayı kaydedin. Bu protokolün başarısı yalnızca incelenen paketlerde gözlendi.</p><h2>Deney sınırları</h2><p>A ve B’de her model beş kez, sapma görülen D1 hücre 10 FLAT ise 20 kez çalıştırıldı. C, FLAT başına dokuz ve GAP başına beş tekrarda sonlandırıldı. D, her modelde tek kontrolle sınırlandı. Kayıt üretmeyen birer C ve D başlangıcı dışarıda bırakıldı. D’de 12 priz kapama ve açma doğrulandı. Sonraki güvenli kapanmada priz kesilmedi.</p><p>FLAT modelleri önceki hatalara göre seçildi. Tekrar sayıları eşit değildir. Oranlar tüm modeller için hata olasılığı olarak yorumlanamaz. D’de hata görülmemesi elektrik kesmenin koruyucu olduğunu kanıtlamaz. C ve D’de ayrı Linux açılış kimlikleri doğrulandı. Kart içi gerilim veya bellek durumu ölçülmedi. Fiziksel neden kesinleşmedi.</p>'
for arm in ['flat','gap']:
 H+='<section><h2>'+arm.upper()+' · Hücre ve tohum düzeyinde ilk sapmalar</h2>'
 rows=[]
 for k in keys:
  if k.endswith(arm):
   gs=[group(p,k) for p in 'ABCD'];assert len(gs[3])==1
   rows.append([name(k),*[rate(g) for g in gs],max(r['first']['err'] for g in gs for r in g)])
 H+=tab('Veri · hücre · seed|A|B|C|D|En büyük mutlak SoH farkı',rows)
 H+='<h2>Başlatma maliyeti · ms</h2>'
 rows=[]
 for p in 'ABCD':
  g=group(p,arm);a=np.array([r['timing_ms'] for r in g]);rows.append([p,len(g),*np.median(a,axis=0),np.percentile(a[:,-1],95)])
  print(arm,p,rate(g),round(float(np.median(a[:,-1])),3))
 H+=tab('Koşul|n|Yükleme P50|Eşleme P50|İlk P50|İkinci P50|Hazır P50|Hazır P95',rows)
 H+='<p>Hazır süresi model yüklemeye başlayıp iki forward çıktısının kopyalanması, SoH dönüşümü ve sapmaların hesaplanmasıyla biter. Sistem açılışı, Python başlatma ve cihaz keşfi hariçtir. Tekil ölçümlerden hesaplanan yüzdelikler toplanamaz.</p><p>Batch 1, hw_only=True. İlk çağrıdan önce forward, predict veya ısınma yapılmadı. Aynı ilk test girdisi iki kez kullanıldı. SoH = ((ham − eşik) / aktivasyon adımı) × y_sd + y_mu. Dönüşüm arşiv referanslarıyla doğrulandı. Ardından tüm test dizisi tekil forward ve toplu predict ile denetlendi. Tolerans 10⁻⁵. Her satırdaki pay ilk çağrıdaki hata sayısıdır.</p></section>'
H+='<section><h2>FLAT · İlk tahminde sapma görülen bütün denemeler</h2>'+tab('Koşul|Veri · hücre · seed|Tekrar|Ref. ham|İlk ham|İkinci ham|Ref. SoH|İlk SoH|İkinci SoH|Mutlak fark',[[r['phase'],name(r['k']),r['rep'],r['reference'][0],r['first']['raw'],r['second']['raw'],r['reference'][1],r['first']['soh'],r['second']['soh'],r['first']['err']] for r in V if bad(r)])+'</section>'
P('00_Baslangic.html').write_text(H+'</html>',encoding='utf8')
P('sonuclar.json').write_text(json.dumps(V,indent=1))
P('donguler.json').write_text(json.dumps([e[:3] if e[1]=='plug' else e for e in events]))
print(len([r for r in V if bad(r)]),sum(r['n'] for r in V))

