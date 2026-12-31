from pathlib import Path as P
import json,zipfile,hashlib
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader,PdfWriter
for n,f in [('A','arial'),('B','arialbd')]:fm.registerFont(TTFont(n,'C:/Windows/Fonts/'+f+'.ttf'))
from statistics import mean,stdev
import sys,math
preview=False;audits={}
o=P('proof') if preview else P('../../../03_Yayinlarimiz/Makaleler/oneriMakale/E33D_Full_2026-12-07')
o.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_bytes())
idx=read(P('index.json'))
v=P('out');pilot=P('../2026-12-07_E33CD_Pilot_01/verified03')
rows=[];stats={};evidence={}
for k,b in sorted(idx.items()):
 m=b['meta']; d=m['dataset'];a=m['arm'].split('_')[2].upper();g='E33D'
 old=b['pilot'] or preview
 base=pilot if old else v;prefix='E33D_'+d+'_'+m['arm'] if old else k
 files=[base/(prefix+'.'+x) for x in ['report.json','load.power.json','load.json','log']]
 failed=not read(files[0])['parity_pass']
 if failed:
  files[1:3]=[P('audit')/f.name for f in files[1:3]]
  af=P('audit')/(k+'.audit.json');audits[k]=read(af);evidence[af.name]=af
 r,p,l=map(read,files[:3])
 idlefile=base/('idle.power.json' if old else d+'.idle.power.json')
 idle=read(idlefile)['ortalama_w']
 if failed:idlefile=P('audit')/idlefile.name;idle=read(idlefile)['ortalama_w']
 if not preview:
  assert r['model_sha256']==m['files']['model_akida.fbz'] and r['dataset']==d and r['arm']==m['arm']
  assert r['akida_version']=='2.19.3' and r['physical_chip_used'] and r['integer_exact']==r['parity_pass'] and r['physical_virtual_parity_max']<=1e-5
  assert r['sample_role']=='held_cell' and p['priz']=='pi5-priz' and p['n']==len(p['ornekler'])>=10 and p['kapsama']==1 and abs(l['seconds']-12)<.25
  assert abs(p['bas']-l['start'])<.001 and abs(p['son']-l['end'])<.001 and abs(p['enerji_j']/p['sure_sn']-p['ortalama_w'])<.002
  assert all(p['bas']<=s[0]<=p['son'] and s[1]>0 for s in p['ornekler'])
  for f in files:evidence[k+f.name[len(prefix):]]=f
  evidence['reference/'+('pilot' if old else ('audit_'+d if failed else d))+'.json']=idlefile
 rows.append((k,g,d,a,m,r,p,l))
 stats[k]=dict(passed=r['parity_pass'],dataset=d,cell=m['held_cell'],arm=a,seed=int(k.split('_')[2][-1]),pilot=b['pilot'],n=r['n'],rmse=r['rmse'],mae=r['mae'],med=r['inference_only_median_ms'],p95=r['inference_only_p95_ms'],w=p['ortalama_w'],ref=idle,j=p['enerji_j'],rate=l['count']/l['seconds'],mj=1000*p['enerji_j']/l['count'],samples=p['n'])
assert len(rows)==180
sets=['D1','D2','D3'];arms=['FLAT','GAP']
def group(d,a,cell=None):return [s for s in stats.values() if s['dataset']==d and s['arm']==a and (cell is None or s['cell']==cell)]
def avg(data,f):return mean(s[f] for s in data)
def cells(d):return sorted(set(s['cell'] for s in group(d,'FLAT')),key=int)
def wins(d,field):return sum(avg(group(d,'FLAT',u),field)<avg(group(d,'GAP',u),field) for u in cells(d))
assert sum(len(cells(d)) for d in sets)==18
for d in sets:
 for a in arms:
  for u in cells(d):assert sorted(x['seed'] for x in group(d,a,u))==list(range(5))
def fmt(x,n=3):return f'{x:.{n}f}'.replace('.',',')
navy='#12304A';teal='#006C69';muted='#415B70'
def text(x,y,s,size=10,b=False,color=navy):
 font='B' if b else 'A';c.setFont(font,size);c.setFillColor(color);c.drawString(x,842-y,s)
 assert x+fm.stringWidth(s,font,size)<584,(s,x)
def para(y,s,size=10):
 a=''
 for w in s.split():
  if fm.stringWidth(a+' '+w,'A',size)>506:text(44,y,a,size);y+=14;a=''
  a=(a+' '+w).strip()
 text(44,y,a,size);return y+14
def box(y,h):c.setFillColor('#EDF4F6');c.rect(40,842-y-h,515,h,stroke=0,fill=1)
def start(title,tag):
 c.bookmarkPage(tag);c.addOutlineEntry(title,tag);text(44,40,'BATARYA SAĞLIK DURUMU    /    FİZİKSEL DOĞRULAMA',9,True,teal);text(480,40,'07.12.2026',10,True)
 text(44,79,title,21,True);text(44,815,'RPi5 + AKD1000     /     '+tag,9,True,muted);text(458,815,'E33D  /  Tam seri',9,False,muted)
def h(y,s):text(44,y,s,13,True,teal)
def table(y,fields,positions,b=False):
 for x,s in zip(positions,fields):text(x,y,s,9.5,b)

c=Canvas(str(o/'01_E33D_Tam_Rapor.pdf'),pagesize=(595,842));c.setTitle('E33D | 180 fiziksel AKD1000 koşusu ve sistem gücü')
start('AKD1000 ile batarya sağlığı tahmini','01   Genel sonuçlar')
para(110,'Raspberry Pi 5 üzerindeki AKD1000, 180 koşuda referans SoH çıktısını aynen üretti. İlk tamsayı kontrolünü 174 koşu geçti, altı FLAT koşusu geçemedi. Tapo P115 ile her paket için ayrı bir sürekli çıkarım penceresinde sistem gücü ölçüldü.')
box(150,58)
for x,label,val in [(48,'Yeni koşu','174'),(177,'Önceki pilot','6'),(299,'Test hücresi','18'),(425,'Güç örneği',str(sum(s['samples'] for s in stats.values())))]:
 text(x,169,label,10,True,muted);text(x,194,val,17,True)
h(241,'Hata, gecikme ve sistem gücü')
pos=[45,89,142,182,245,310,365,416,472]
box(255,24);table(271,['Veri','Model','Koşu','RMSE','MAE','P50 ms','P95 ms','W','mJ/çağrı'],pos,True)
for j,(d,a) in enumerate((d,a) for d in sets for a in arms):
 data=group(d,a);y=298+23*j
 if j%2:box(y-15,21)
 table(y,[d,a,str(len(data))]+[fmt(avg(data,f),6 if f in ['rmse','mae'] else 3) for f in ['rmse','mae','med','p95','w','mj']],pos)
para(443,'Tabloda koşu metriklerinin aritmetik ortalamaları yer alır. Her hücre beş eğitim tohumuyla eşit temsil edilir. P50 ve P95, koşu başına yüzdeliklerin ortalamalarıdır. mJ/çağrı, yük penceresindeki toplam priz enerjisinin çağrı sayısına bölünmesiyle tahmin edildi.',9.6)
h(511,'Hücre bazında karşılaştırma')
for j,d in enumerate(sets):
 x,z=[group(d,a) for a in arms]
 para(534+j*38,f"{d} • FLAT, {len(cells(d))} hücrenin {wins(d,'rmse')} tanesinde daha düşük ortalama RMSE verdi. GAP eksi FLAT farkı RMSE için {fmt(avg(z,'rmse')-avg(x,'rmse'),6)}, güç için {fmt(avg(z,'w')-avg(x,'w'))} W.")
h(667,'Yorum sınırı')
para(690,'Enerji değerleri adaptör, ana bilgisayar ve hızlandırıcıyı birlikte kapsar. Her koşu için tek bir kısa yük penceresi alındı. Küçük güç farkları, tek başına mimariler arasında kalıcı bir enerji üstünlüğü göstermez. Tablolar, altı tanısal ölçüm dahil tüm koşuları kapsar. Uyuşmazlıklar sayfa 6’da incelenmiştir.')
para(767,'Okuma sırası • Sayfa 2 yöntem, 3–5 hücre sonuçları, 6 uyuşmazlıklar, 7–186 koşu raporları. PDF yer imleriyle ilgili bölüme geçilebilir.',9)
c.showPage()
start('Yöntem ve kalite kontrolleri','02   Ölçüm protokolü')
sections=[
('Deney düzeni','D1, D2 ve D3 için sırasıyla 5, 8 ve 5 hücre ayrı ayrı testte bırakıldı. Her hücrede beş tohum (0–4) ve iki kuantizasyon farkındalıklı eğitim (QAT) mimarisi kullanıldı. FLAT çıktıları düzleştirir, GAP küresel ortalama havuzlama uygular. Altı pilot paketi, tüm bileşenlerin SHA-256 kayıtlarıyla eşleştirilerek tek kez sayıldı.'),
('Fiziksel doğrulama',f"Python 3.10.19 ve ayrı Akida 2.19.3 ortamı kullanıldı. Betik, Akida v1 cihaz 0 üzerinde yalnızca donanım eşlemesi yaptı. Toplu ve tekil tamsayı çıktıları birebir karşılaştırıldı. SoH sapmasının kabul eşiği 0,00001, gözlenen en yüksek fark {fmt(max(x[5]['physical_virtual_parity_max'] for x in rows),8)}. Değerlendirme paketleri --diagnostic kipini gerektirir."),
('Hata ve süre','RMSE kareli hataların ortalamasının karekökü, MAE mutlak hataların ortalamasıdır. Ölçek arşivdeki SoH ölçeğidir. Tekil predict ve çıktı ölçeklemesi 10 ısınma sonrası 100 kez zamanlandı. Kodlama ve model yükleme hariçtir. Test hücreleri eğitimden ayrı tutuldu. Aynı hücrenin beş tohumu bağımsız hücre sayılmadı.'),
('Güç ve enerji','Doğrulama sonrasında her model yeniden eşlendi. 10 ısınma çağrısından sonra girdiler sırayla yaklaşık 12 saniye tek tek işlendi. Aibox saatiyle sınırlandırılan Tapo P115 örnekleri yaklaşık 1 Hz hızla alındı. Kenarlarda doğrusal ara değer, enerji için trapez integrasyonu kullanıldı. Kapsama tüm pencerelerde %100.'),
('Referanslar ve belirsizlik','Yeni seride her veri setinden önce 10 saniyelik referans alındı. '+ ' • '.join(d+' '+fmt(next(s['ref'] for s in stats.values() if s['passed'] and not s['pilot'] and s['dataset']==d))+' W' for d in sets)+'. Pilot referansı 6,667 W. Koşular sabit sırada yürütüldü. Sensör gecikmesi, sistem yükü ve sıcaklık küçük farkları etkileyebilir.'),
('Kanıtların kapsamı','Kayıt arşivi her koşunun fiziksel SDK çıktısını, güç serisini, çağrı sayısını ve kaynak paket dizinini içerir. Doğrulama JSON’undaki power_energy_measured alanı yalnız özgün betiği kapsar. Harici priz ölçümleri ayrı load.power.json kayıtlarındadır. Tarih rapor tarihidir.')]
for j,(title,body) in enumerate(sections):
 y=118+112*j;h(y,title);assert para(y+22,body)<=y+107
c.showPage()
for j,d in enumerate(sets):
 start(d+'   /   Hücre bazında sonuçlar',f'0{j+3}   '+d)
 para(108,'Her satır, aynı test hücresi için beş tohumun ortalamasını gösterir. n bir koşudaki test vektörü sayısıdır. SS, beş RMSE değerinin örnek standart sapmasıdır.')
 pos=[45,90,136,169,237,304,369,428,486]
 box(151,23);table(167,['Hücre','Model','n','RMSE','SS','MAE','P50 ms','W','mJ/çağrı'],pos,True)
 for i,u in enumerate(cells(d)):
  for z,a in enumerate(arms):
   sub=group(d,a,u);y=195+49*i+21*z
   if not z:box(y-15,20)
   table(y,[u,a,str(sub[0]['n']),fmt(avg(sub,'rmse'),6),fmt(stdev(s['rmse'] for s in sub),6),fmt(avg(sub,'mae'),6)]+[fmt(avg(sub,f)) for f in ['med','w','mj']],pos)
 h(602,'Hataların hücreler arasındaki dağılımı')
 for i,a in enumerate(arms):
  vals=[(avg(group(d,a,u),'rmse'),u) for u in cells(d)]
  small,large=min(vals),max(vals)
  para(629+42*i,f'{a} • En düşük ortalama RMSE {small[1]} numaralı hücrede {fmt(small[0],6)}, en yüksek ortalama RMSE {large[1]} numaralı hücrede {fmt(large[0],6)} olarak ölçüldü.')
 para(735,'Hücreler farklı sayıda giriş vektörü içerir. Veri seti karşılaştırmasında uzun serilerin baskın hale gelmesini önlemek için her hücreye eşit ağırlık verildi. SS, hücreler arası belirsizliği ölçmez.')
 c.showPage()
assert len(audits)==6
start('Tamsayı uyuşmazlıklarının incelenmesi','06   Tanısal tekrarlar')
para(111,'İlk fiziksel doğrulamada 90 FLAT paketinin 84’ü ve 90 GAP paketinin tümü geçti. Başarısız altı pakette SoH çıktısı referansla eşleşti. Betik tamsayı koşulunu da aradığı için ilk kararlar korundu.')
h(178,'Aynı paketlerle üç ek doğrulama')
pos=[45,94,143,196,270,340,419,490]
box(193,23);table(209,['Veri','Hücre','Tohum','Geçen','Toplu','Tekil','En büyük','Ref. W'],pos,True)
for i,(k,aa) in enumerate(audits.items()):
 s=stats[k];y=239+i*27
 if i%2:box(y-16,22)
 table(y,[s['dataset'],s['cell'],str(s['seed']),str(sum(e['parity_pass'] for e in aa))+'/3']+[str(sum(e[q]['mismatches'] for e in aa)) for q in ['batch','single']]+[str(max(e[q]['max_abs'] for e in aa for q in ['batch','single'])),fmt(s['ref'])],pos)
para(408,'Toplu ve tekil sütunları, üç tekrarda referanstan farklı çıkan toplam tamsayı öğesi sayısını verir. En büyük sütunu mutlak tamsayı farkını gösterir. Ref. W, tanısal güç ölçümü öncesinde veri seti için ölçülen sistem referansıdır.')
h(480,'Tekrarların yorumu')
para(505,f"18 ek karşılaştırmanın {sum(x['parity_pass'] for aa in audits.values() for x in aa)} tanesi her iki ölçütü geçti. Tekrarlarda en yüksek SoH farkı {fmt(max(x['physical_virtual_parity_max'] for aa in audits.values() for x in aa),8)}. İlk betik uyumsuz tamsayının konumunu kaydetmedi. Ek denemeler ilk farkın nedenini belirlemeye yetmez.")
h(579,'Sonuçlara etkisi')
para(603,'Güç pencereleri, ilk doğrulamada geçen 168 yeni koşu için ana seride, kalan altısı için tanısal oturumda kaydedildi. Pilotun altı ölçümü bir kez eklendi. Tekrarlar yeni bağımsız modeller olarak sayılmadı. Aşağıda yalnızca ilk kontrolden geçen FLAT koşularının ortalamaları gösterilir.')
for i,d in enumerate(sets):
 sub=[s for s in group(d,'FLAT') if s['passed']]
 para(684+28*i,f"{d} • {len(sub)} koşu   /   RMSE {fmt(avg(sub,'rmse'),6)}   /   Güç {fmt(avg(sub,'w'))} W   /   Medyanların ortalaması {fmt(avg(sub,'med'),4)} ms")
c.showPage()
for i,(k,g,d,a,m,r,p,l) in enumerate(rows,1):
 idle=stats[k]['ref']
 start(f"{d}    /    Hücre {m['held_cell']}    /    {a} QAT    /    Tohum {stats[k]['seed']}",k)
 diag=g=='E33C'
 para(108,('Tanısal çalışma • Eğitim kümesinden alınan girişlerle tamsayı çıktıları sınandı.' if diag else 'Hücre dışı değerlendirme • Test hücresi '+m['held_cell']+' eğitimden ayrı tutuldu.')+(' Pilot kaydı.' if idx[k]['pilot'] else ' Yeni koşu.')+' Raspberry Pi 5 ve PCIe AKD1000, Python 3.10.19, Akida 2.19.3, fiziksel cihaz 0.')
 box(148,56)
 for x,t,val in [(48,'Giriş sayısı',str(r['n'])),(152,'SoH RMSE',fmt(r['rmse'],6)),(288,'SoH MAE',fmt(r['mae'],6)),(424,'Yük ortalaması',fmt(p['ortalama_w'])+' W')]:
  text(x,166,t,9,True,muted);text(x,190,val,15,True)
 h(231,'01   Fiziksel çıktı doğrulaması')
 if not r['parity_pass']:
  para(253,f"İlk doğrulama başarısız. Ham tamsayılar eşleşmedi. SoH farkı 0,00000000. Üç tanısal tekrarın {sum(x['parity_pass'] for x in audits[k])} tanesi geçti. İlk karar korundu. Güç ölçümü ayrı tanısal çalışmaya aittir. Bu paket dağıtım için onaylanmadı.")
 else:para(253,f"Model yalnız fiziksel donanıma eşlendi. Toplu ve tekil çalıştırmalarda ham tamsayılar referansla birebir eşleşti. SoH çıktısındaki en büyük mutlak fark {fmt(r['physical_virtual_parity_max'],8)} (eşik 0,00001). Karar: Başarılı. Bu kontrol, test vektörlerindeki yazılım ve kart tutarlılığını ölçer.")
 para(307,'RMSE ve MAE, arşivdeki SoH hedef ölçeğindedir. '+('Örnekler eğitim kümesinden geldiği için hata değerleri genelleme kanıtı olarak kullanılamaz.' if diag else 'Bu değerler yalnız seçilen hücreye ve tek eğitim tohumuna aittir. Hücreler arası belirsizlik bu koşudan hesaplanamaz.'))
 h(355,'02   Tekil çıkarım gecikmesi')
 para(377,f"10 ısınma çağrısından sonra 100 tekrar yapıldı. Medyan {fmt(r['inference_only_median_ms'],5)} ms, 95. yüzdelik {fmt(r['inference_only_p95_ms'],5)} ms. Ölçüm, hazır girdiden predict çağrısını ve çıktı ölçeklemesini kapsar. Giriş kodlama süresi hariçtir.")
 h(435,'03   Prizden ölçülen sistem gücü')
 para(457,f"Tapo P115 • pi5-priz • {p['n']} örnek • {fmt(p['sure_sn'])} sn • %100 zaman kapsamı. Ölçülen aralık {fmt(p['min_w'])}–{fmt(p['maks_w'])} W. 10 sn referans ortalama {fmt(idle)} W. Yük farkı {fmt(p['ortalama_w']-idle)} W. Pencere enerjisi {fmt(p['enerji_j'])} J (doğrusal ara değer ve trapez integrasyonu).")
 samples=p['ornekler'];lo=min(x[6]['min_w'] for x in rows)-.05;hi=max(x[6]['maks_w'] for x in rows)+.05
 box(500,100)
 pts=[(90+441*(s[0]-p['bas'])/p['sure_sn'],842-577+61*(s[1]-lo)/(hi-lo)) for s in samples]
 text(46,520,fmt(hi,2),9);text(46,577,fmt(lo,2),9);text(46,550,'W',9,True)
 c.setStrokeColor(teal);c.setLineWidth(1.6)
 for j,(x,y) in enumerate(pts):
  if j:c.line(*pts[j-1],x,y)
  c.setFillColor(teal);c.circle(x,y,2.3,fill=1,stroke=0)
 text(89,594,'0 sn',8);text(258,594,'Sürekli çıkarım',8);text(504,594,'12 sn',8)
 para(622,f"Ayrı yük döngüsünde {l['count']} tekil predict çağrısı {fmt(l['seconds'])} sn sürdü ({fmt(l['count']/l['seconds'],1)} çağrı/sn). Priz, adaptör ve ana bilgisayar dahil tüm sistemi ölçer. Bu değerlerden yalnız çipin enerjisi çıkarılamaz. Pencere sınırlarında Aibox saati kullanıldı.")
 h(683,'04   Yeniden üretim ve kayıtlar')
 para(705,'Özgün betik --diagnostic seçeneğiyle çalıştırıldı. Güç kaydı ayrı ölçüm dosyasındadır. Standart doğrulama betiğinin kendi güç ölçümü yoktur. Kanıt arşivinde bu sayfanın altındaki kimlikle başlayan report.json, load.json ve load.power.json kayıtları bulunur.')
 text(44,763,'Model SHA-256',9,True);text(44,780,r['model_sha256'],9)
 c.showPage()
c.save()
pdf=PdfReader(o/'01_E33D_Tam_Rapor.pdf');assert len(pdf.pages)==186
w=PdfWriter()
for page in pdf.pages[:6]:w.add_page(page)
w.write(str(o/'00_E33D_Danisman_Ozeti.pdf'))
for d in sets:
 for arm in arms:
  print(d,arm,[fmt(avg(group(d,arm),f),6) for f in ['rmse','mae','med','p95','w','mj']])
if preview:sys.exit()
folder=o/'Kosu_Raporlari';folder.mkdir(exist_ok=True)
for i,(k,*_) in enumerate(rows,6):
 w=PdfWriter();w.add_page(pdf.pages[i]);out=folder/(k+'.pdf');w.write(str(out))
 assert k in PdfReader(out).pages[0].extract_text()
with zipfile.ZipFile(o/'02_E33D_Kanitlar.zip','w',8) as z:
 for n,path in evidence.items():z.write(path,n)
 for n in ['index.json','full.py','akd1000_e33d_run.py','run.log','rapor.py','audit.py','audit.log']:z.write(n)
 z.write(pilot/'pilot.py','pilot.py')
 z.writestr('metrics.json',json.dumps(stats,indent=2))
with zipfile.ZipFile(o/'02_E33D_Kanitlar.zip') as z:assert z.testzip() is None
print('wins',sum(wins(d,'rmse') for d in sets),'samples',sum(x['samples'] for x in stats.values()))

