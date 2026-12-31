from pathlib import Path as P
import json,zipfile,hashlib
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader,PdfWriter
for n,f in [('A','arial'),('B','arialbd')]:fm.registerFont(TTFont(n,'C:/Windows/Fonts/'+f+'.ttf'))
o=P('../../../03_Yayinlarimiz/Makaleler/oneriMakale/E33D_Flat_Analiz_2026-12-07');o.mkdir(exist_ok=True)
def rows(n):return [json.loads(s) for s in P(n+'.jsonl').read_text().splitlines()]
a,b,v=map(rows,['probe','causal','verify'])
assert [len(x) for x in (a,b,v)]==[864,600,120]
idx=json.loads(P('index.json').read_bytes());keys=sorted(set(x['k'] for x in v))
assert len(keys)==6 and all(not x['second'] and not x['third'] and not x['soh'] for x in a+b)
assert all(not x['batch'] and not x['single'] and x['delta']==0 for x in v)
assert all(j[0]==0 for x in a+b for j in x['first'])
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
 text(44,79,title,21,True);text(44,815,'RPi5 + AKD1000     /     '+tag,9,True,muted);text(458,815,'E33D  /  FLAT',9,False,muted)
def h(y,s):text(44,y,s,13,True,teal)
def table(y,fields,positions,b=False):
 for x,s in zip(positions,fields):text(x,y,s,9.5,b)

c=Canvas(str(o/'E33D_FLAT_Inceleme.pdf'),pagesize=(595,842));c.setTitle('E33D | FLAT modellerinde ilk çağrı uyuşmazlığı')

start('İlk çağrıda tamsayı uyuşmazlığı','01   Bulgular')
para(111,'Altı FLAT modelinde fiziksel eşlemeden sonraki ilk çıkarım bazen yanlış sonuç verdi. Farkı hem forward hem predict çağrısında yeniden ürettik. İkinci ve sonraki çağrılar aynı girdilerde referansla eşleşti.')
box(154,65)
for x,s,n in [(50,'Hemen çalıştırma','28 / 120'),(216,'100 ms bekleme','31 / 120'),(386,'Ön çağrı sonrası','0 / 240')]:
 text(x,174,s,10,True,muted);text(x,201,n,18,True)
para(239,'Sayılar, ilk değerlendirme grubunda ham çıktı farkı bulunan deneme sayısını gösterir. Ön çağrı kolunda ilk sonuç ayrıca kaydedildi ve değerlendirme grubuna katılmadı.',9)
h(293,'Önceki raporda SoH farkı neden sıfırdı?')
para(317,'Özgün doğrulama önce model.forward(x), ardından model.predict(x) çalıştırıyor. İki çağrı ayrı çıkarımlar yapıyor. İlk çağrıdaki tamsayı farkı, sonraki predict çıktısında görünmeyebiliyor. İlk çağrı predict olduğunda 72 toplu denemenin 10’unda ilk SoH değeri saptı. Bu nedenle önceki sıfır fark sonucu yalnızca o çağrı sırası için geçerlidir.')
h(403,'Bağımsız doğrulama serisi')
para(427,'Her modeli 20 kez yeniden yükleyip fiziksel karta eşledik. İlk tekil predict sonucunu ayrı kaydettik. 120 ilk değerin 64’ü 0,00001 toleransını aştı. En büyük mutlak fark 0,182938 SoH birimiydi. Aynı ilk girdiyi içeren tam veri üzerinde ardından yapılan toplu ve tekil kontrollerde 120/120 eşleşme sağlandı. En büyük SoH farkı sıfırdı.')
h(518,'Uygulama kararı')
para(542,'Her yeni model eşlemesinden sonra bilinen bir test girdisini bir kez çalıştırın. Bu sonucu kaydedin ve ölçümden ayırın. Sonra aynı girdiyi yeniden işleyip beklenen ham değer ve SoH ile karşılaştırın. Kontrol başarısızsa modelin kullanımını durdurun. İlk gerçek gözlemi atlamayın. İlk başlatma maliyetini ayrıca raporlayın.')
h(634,'Kanıtın sınırı')
para(659,'Sorun, bu kart ve SDK birleşiminde ilk fiziksel çıkarıma ve giriş sırasına bağlı bir geçiş davranışı olarak sınırlandı. Yalnızca bekleme yeterli olmadı. SDK, sürücü veya kart içindeki mekanizmayı bu deneyler birbirinden ayıramaz. İlk altı başarısız karar korunmuştur. Ek testler üretim onayı vermez.')
para(762,'Donanım • Raspberry Pi 5, PCIe AKD1000, Akida v1 cihaz 0, SDK 2.19.3. Bu ek çalışma doğruluğu sınar. Yeni bir güç veya gecikme karşılaştırması içermez.',9)
c.showPage()
start('Deney düzeni ve kontrol grupları','02   Yöntem')
h(117,'A   /   İlk çağrının sırası ve örnek konumu')
para(140,'Altı hedef paket, aynı katlama ve tohumdaki altı GAP paketi ve aynı katlamanın tohum 1 değerindeki altı FLAT paketi karşılaştırıldı. Her koşul paket başına 12 eşlemede sınandı. Her hücre, en az bir sapma görülen deneme sayısını verir. Satır başına 72 deneme vardır.')
pos=[46,208,298,400];box(195,23);table(211,['İlk çağrı','Hedef FLAT','Kontrol FLAT','Kontrol GAP'],pos,True)
for i,(mode,label) in enumerate([('batch','forward • toplu'),('single','forward • ilk tekil'),('reverse','forward • ters sıra'),('predict','predict • toplu')]):
 table(239+i*23,[label]+[str(sum(bool(x['first']) for x in a if x['mode']==mode and x['group']==g))+' / 72' for g in ['target','flat','gap']],pos)
para(344,'29 sapmanın tümü ilk konumdaydı. Sıra tersine çevrildiğinde eski ilk örnek son konumda doğru işlendi. Bu, her ilk girdinin bozulduğu anlamına gelmez. Ham çıktının anlık kopyası ile sonraki çağrılardan sonraki hali arasında değişiklik görülmedi.')
h(414,'B   /   Bekleme ve ön çağrı karşılaştırması')
para(438,'Her koşulda altı modelin her biri için 20 yeniden yükleme yapıldı. İlk dört koşulda model fiziksel karta eşlendi. Yazılım kolunda eşleme yapılmadı. Ana karşılaştırma her zaman özgün sıradaki tüm girdilerle yapıldı.')
pos=[46,265,390];box(484,23);table(500,['Koşul','Ön çağrı farkı','Ana grup farkı'],pos,True)
for i,(mode,label) in enumerate([('immediate','Hemen'),('delay','100 ms bekle'),('other','Son örnekle ön çağrı'),('duplicate','İlk örnekle ön çağrı'),('software','Yazılım referansı')]):
 sub=[x for x in b if x['mode']==mode];table(527+i*23,[label,str(sum(bool(x['warm']) for x in sub))+' / 120' if i in (2,3) else '—',str(sum(bool(x['first']) for x in sub))+' / 120'],pos)
para(650,'İlk örnekle ön çağrı 21 kez saptı. Aynı örnek ana grupta tekrar işlendiğinde tamamı eşleşti. A ve B serilerinde ikinci ve üçüncü kontrol gruplarında sapma görülmedi.')
para(718,'Serilerde koşu sırası sabit rastgelelik tohumlarıyla karıştırıldı (733, 734, 735). Tekrarlanan eşlemeler aynı kartta ve süreç içinde yapıldı. Sonuçlar bağımsız cihaz veya batarya sayısı olarak yorumlanamaz. Seriler arası yüzdeler farklı çağrı düzenlerine aittir.')
c.showPage()
start('Altı modelin ayrı sonuçları','03   Paket sonuçları')
para(112,'Tüm paketler FLAT QAT mimarisini kullanır. Hücre, eğitim dışında bırakılan hücre kimliğidir. Sayılar sapma görülen denemeleri gösterir. Model başına A serisinde her sütun 12, B ve C serilerinde 20 denemeye dayanır.')
pos=[45,83,126,173,226,279,335,388,446,502]
box(170,24);table(186,['Veri','Hücre','Tohum','A toplu','A tekil','A SoH','B hızlı','B bekle','C ilk','C son'],pos,True)
for i,k in enumerate(keys):
 m=idx[k]['meta'];sub=[x for x in v if x['k']==k]
 vals=[sum(bool(x['first']) for x in ar if x['k']==k and x['mode']==mode) for ar,mode in [(a,'batch'),(a,'single'),(a,'predict'),(b,'immediate'),(b,'delay')]]
 table(217+26*i,[m['dataset'],m['held_cell'],k.split('_')[2][-1]]+list(map(str,vals))+[str(sum(x['warm']>1e-5 for x in sub)),'0'],pos)
para(380,'A toplu ve tekil ham tamsayıyı, A SoH ilk toplu predict çıktısını gösterir. B hızlı eşlemeden hemen sonra, B bekle 100 ms sonra yapılan forward çağrısıdır. C ilk tekil predict sapmasıdır. C son, ön çağrı sonrasındaki dört kontrolden en az birinin başarısız olduğu deneme sayısıdır.')
h(464,'D1 • Hücre 10 • Tohum 2')
para(488,'Önceki tanısal kayıtta ilk toplu çıktı 60 yerine 70 geldi. Diğer 11 öğe ve tekil tekrarlar doğruydu. Bu olay başlangıç hipotezini oluşturdu. Yeni serilerde aynı modelin ilk tekil predict çağrısı 20 denemenin 14’ünde toleransı aştı.')
h(566,'Yeniden üretim ve izlenebilirlik')
para(590,'Kanıt arşivinde probe, causal ve verify betikleri ile aynı adlı JSONL kayıtları yer alır. Her satır tek bir yeniden yüklemeyi temsil eder. İlk iki seride farklar [konum, gözlenen, beklenen] düzenindedir. C serisinde warm ilk mutlak SoH farkını, delta sonraki en büyük farkı gösterir.')
para(671,'Paketler E33D Full içindeki özgün model, kodlayıcı ve test vektörleriyle çalıştırıldı. Betik dosya özetlerini her paket için kontrol etti. Orijinal koşu kayıtları ve ek incelemeler ayrı tutuldu. Önceki altı koşu için ilk sapmanın konumu kaydedilmediğinden geriye dönük kesin neden atanamaz.')
c.showPage();c.save()
with zipfile.ZipFile(o/'E33D_FLAT_Kanit.zip','w',8) as z:
 for f in ['probe.py','causal.py','verify.py','probe.jsonl','causal.jsonl','verify.jsonl','akd1000_e33d_run.py','index.json','analiz.py']:z.write(f)
 for k in keys:
  for f in [P('audit')/(k+'.audit.json'),P('out')/(k+'.report.json')]:z.write(f)
 for k in sorted(set(r['k'] for r in a)):
  for f in (P('inputs')/k).glob('*'):z.write(f)
with zipfile.ZipFile(o/'E33D_FLAT_Kanit.zip') as z:assert z.testzip()==None

