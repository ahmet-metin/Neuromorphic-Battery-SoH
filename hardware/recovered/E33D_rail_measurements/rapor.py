from pathlib import Path as P
import json,zipfile,hashlib
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader,PdfWriter
for n,f in [('A','arial'),('B','arialbd')]:fm.registerFont(TTFont(n,'C:/Windows/Fonts/'+f+'.ttf'))
from statistics import mean,stdev,median
from collections import Counter
import math
o=P('../../../03_Yayinlarimiz/Makaleler/oneriMakale/E33D_Guc_Ayrimi_2026-12-07')
o.mkdir(exist_ok=True)
root=P('rails01');idx=json.loads(P('rails_index.json').read_bytes())
rr={};limits=[];adcs=0
for path in sorted(root.glob('*.json')):
 r=json.loads(path.read_bytes());k=r['k'];m=idx[k]['meta'];assert r['pre']==r['post']==[0,0.0]
 raw=[json.loads(l) for l in (root/r['adc']).read_text().splitlines()]
 for phase in ('idle','active'):
  ph=r[phase];a=ph['start'];b=ph['end'];p=ph['meter']
  assert p['kapsama']==1 and p['priz']=='pi5-priz' and abs(p['enerji_j']/(b-a)-p['ortalama_w'])<.001
  rows=[((l+h)/2,w) for l,h,w in raw if a<=l<h<=b];assert len(rows)==ph['samples']
  adcs+=len(rows)
  edges=[a]+[(l[0]+h[0])/2 for l,h in zip(rows,rows[1:])]+[b]
  for rail,val in ph['rails'].items():
   q=sum((edges[j+1]-edges[j])*w[rail+'_A']*w[rail+'_V'] for j,(_,w) in enumerate(rows))/(b-a)
   assert abs(q-val)<1e-7
  assert abs(sum(ph['rails'].values())-ph['pmic'])<1e-7
  limits.append((p['n'],ph['samples'],p['en_buyuk_bosluk_sn']))
 i=r['idle'];a=r['active'];dur=a['end']-a['start'];n=r['n'];assert 12<=dur<12.25
 def calc(idle,load):
  diff=load-idle
  return dict(idle=idle,load=load,delta=diff,load_j=load*dur,delta_j=diff*dur,load_mj=load*dur*1000/n,delta_mj=diff*dur*1000/n)
 wall=calc(i['meter']['ortalama_w'],a['meter']['ortalama_w']);host=calc(i['pmic'],a['pmic'])
 gap={f:wall[f]-host[f] for f in ('delta','delta_j','delta_mj')}
 rr[k]=dict(dataset=m['dataset'],cell=m['held_cell'],arm=m['arm'].split('_')[2].upper(),seed=int(k.split('_')[2][-1]),warm=r['warm_delta'],n=n,seconds=dur,wall=wall,pmic=host,residual=gap,rails={q:calc(v,a['rails'][q]) for q,v in i['rails'].items()},sync=r['sync'],throttle=r['throttle'])
assert len(rr)==180 and set(rr)==set(idx)
sets=['D1','D2','D3'];arms=['FLAT','GAP'];allr=list(rr.values())
def sub(d=None,a=None):return [x for x in allr if (d==None or x['dataset']==d) and (a==None or x['arm']==a)]
def avg(xs,what,f):return mean(x[what][f] for x in xs)
def values(xs,what,f='delta'):return [x[what][f] for x in xs]
rails=sorted(allr[0]['rails'],key=lambda q:-abs(mean(x['rails'][q]['delta'] for x in allr)))
print('records',len(rr),adcs,sum(t[0] for t in limits),max(t[2] for t in limits),Counter(x['throttle'] for x in allr),sum(x['warm']>1e-5 for x in allr))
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
 c.bookmarkPage(tag);c.addOutlineEntry(title,tag);text(44,40,'BATARYA SAĞLIK DURUMU    /    GÜÇ VE ENERJİ',9,True,teal);text(480,40,'07.12.2026',10,True)
 text(44,79,title,21,True);text(44,815,'RPi5 + AKD1000     /     '+tag,9,True,muted);text(458,815,'E33D  /  Tam seri',9,False,muted)
def h(y,s):text(44,y,s,13,True,teal)
def table(y,fields,positions,b=False):
 for x,s in zip(positions,fields):text(x,y,s,9.5,b)

c=Canvas(str(o/'E33D_Ic_Hatlar_ve_Calisma_Farki.pdf'),pagesize=(595,842));c.setTitle('E33D | İç hatlar ve çalışma farkı')

def line(y,fields,pos,b=False):
 for x,s in zip(pos,fields):text(x,y,s,9,b)
def details(xs):
 for source in ['wall','pmic','residual']:
  print(source,{f:fmt(avg(xs,source,f),5) for f in xs[0][source]})
details(allr)
start('AKD1000 çalışırken güç nerede artıyor?','01   Ölçüm sınırları')
para(107,'180 E33D modeli Raspberry Pi 5 üzerinde yeniden çalıştırıldı. Her modelin boşta ve yükte priz ölçümleri, aynı zaman aralığındaki 12 PMIC çıkış hattıyla karşılaştırıldı. Aşağıdaki değerler koşu ortalamalarıdır.')
pos=[45,205,266,327,393,461]
box(152,23);line(168,['Ölçüm','Boşta W','Yük W','Fark W','Fark J','Fark mJ/çağrı'],pos,True)
for j,(src,name) in enumerate([('wall','Priz • tüm sistem'),('pmic','RPi5 • 12 iç hat'),('residual','Açıklanamayan fark')]):
 y=196+j*26
 if j==2:box(y-16,23)
 line(y,[name]+[fmt(avg(allr,src,f),4) if f in allr[0][src] else '—' for f in ['idle','load','delta','delta_j','delta_mj']],pos,j==2)
para(285,'Fark W, yükten boşta gücün çıkarılmasıyla hesaplandı. Fark J, bu artışın yaklaşık 12 saniyelik yük penceresindeki enerji karşılığıdır. Son sütun her koşunun ek enerjisini aynı penceredeki çıkarım sayısına böler.',9.5)
h(349,'AKD1000 için ne söyleyebiliriz?')
para(371,'Çalışma farkı, AKD1000 eşlenmiş ve beklerken ölçülen sisteme göre fiziksel çıkarımın ek yüküdür. PMIC toplamı sadece okunan RPi5 çıkışlarını kapsar. Prizdeki artıştan bu toplamın artışını çıkardığımızda kartın katkısı, güç dönüşüm kayıplarındaki değişim, izlenmeyen hatlar ve ölçüm hatası birlikte kalır.')
para(443,'AKD1000’in kendi INA sayacı başlatılamadı. Kartın bağımsız W veya mJ/çıkarım değeri bu iki ölçümle tekil olarak belirlenemez. Ayrı kart beslemesini ölçen bir sayaç veya doğrulanmış kart telemetrisi gerekir. Kalan fark bir üst sınır olarak da kullanılmamalıdır.')
h(531,'Ölçüm kalitesi')
neg=sum(x['residual']['delta']<0 for x in allr)
para(554,f"Toplam {sum(t[0] for t in limits)} priz örneği ve {adcs} iç hat sorgusu analiz edildi. Zaman kapsamı 360 pencerede %100. En büyük priz örneği aralığı {fmt(max(t[2] for t in limits))} sn. İlk tekil tahmin {sum(x['warm']>1e-5 for x in allr)} koşuda toleransı aştı. Kabul edilen 180 kaydın yük öncesi ve sonrası kontrolleri geçti. Bir ilk deneme yeniden çalıştırıldı (s. 4).")
para(635,f"Kalan farkın koşular arası standart sapması {fmt(stdev(values(allr,'residual')))} W. Negatif fark sayısı {neg}. Sonuçlar işaretleriyle korundu. Deneyler tek donanım düzeninde yapıldığından dağılım cihazlar arası belirsizliği göstermez.")
para(708,'VDD_CORE artışı 877,89 mW ile ölçülen iç hat artışının yaklaşık %98,3’ünü oluşturdu. Bu değer tüm çekirdek hattına aittir.',9)
para(748,'Sayfa 2 mimari ve veri seti sonuçlarını, sayfa 3 iç hatları, sayfa 4 yöntemi ve sonraki sayfalar her koşunun ölçümlerini içerir.',9)
c.showPage()
start('Güç ve enerji karşılaştırması','02   Mimari ve veri seti')
groups=[(d,a,sub(d,a)) for d in sets for a in arms]+[('Tümü',a,sub(None,a)) for a in arms]
for i,(title,f,scale) in enumerate([('Boşta duruma göre güç artışı (W)','delta',1),('Çıkarım başına ek enerji (mJ)','delta_mj',1)]):
 y=116+i*304
 h(y,title)
 pos=[45,95,143,190,256,327,405,480]
 box(y+12,22);line(y+27,['Veri','Model','Koşu','Priz','PMIC','Kalan','Kalan SS','Negatif'],pos,True)
 for j,(d,a,xs) in enumerate(groups):
  z=y+54+25*j
  if j%2:box(z-16,22)
  line(z,[d,a,str(len(xs))]+[fmt(avg(xs,src,f),4) for src in ['wall','pmic','residual']]+[fmt(stdev(values(xs,'residual',f)),4),str(sum(t<0 for t in values(xs,'residual',f)))],pos,j>=6)
para(704,'SS koşular arası örnek standart sapmasıdır. Negatif sütunu, iç hatlardaki artışın prizdeki artışı aştığı koşu sayısıdır. Her koşu aynı ağırlıktadır. Her hücrede beş tohum kullanıldı. Toplamlar 18 hücreyi eşit ağırlıklandırır. Aktif enerjinin tamamı ve boşta düzeltilmiş enerji sonraki sayfalarda ayrıdır.')
c.showPage()
def rails_table(xs,y):
 pos=[45,143,211,283,351,417,478]
 box(y-16,23);line(y,['PMIC hattı','Boşta W','Yük W','Fark W','Yük J','Fark J','Ek mJ/çağrı'],pos,True)
 for j,q in enumerate(rails+['Toplam']):
  z=y+26+j*23
  if j%2 or j==12:box(z-15,21)
  rs=[x['pmic'] if q=='Toplam' else x['rails'][q] for x in xs]
  line(z,[q]+[fmt(mean(r[f] for r in rs),5 if 'mj' in f else 4) for f in ['idle','load','delta','load_j','delta_j','delta_mj']],pos,j==12)
start('RPi5 iç hatlarının katkısı','03   PMIC çıkışları')
para(109,'Her hatta aynı ADC sorgusundan okunan gerilim ve akım çarpıldı. Ölçümler zamanla ağırlıklandırıldı. Hatlar mutlak ortalama güç değişimine göre sıralandı.')
rails_table(allr,170)
h(516,'En fazla değişen hatlar')
for j,q in enumerate(rails[:3]):
 delta=mean(x['rails'][q]['delta'] for x in allr)
 para(541+27*j,f'{q}    •    Ortalama değişim {fmt(delta*1000,2)} mW.  Koşular arası SS {fmt(stdev(x["rails"][q]["delta"] for x in allr)*1000,2)} mW.')
para(647,'Harici 5 V girişinde yalnız gerilim değeri bulunduğu için bu girişe ait güç toplamda bulunmaz. 0 olarak okunan akımlar ilgili bileşenlerin enerji tüketmediğini kanıtlamaz. PMIC çıkış toplamı Raspberry Pi kartının tam giriş gücünü vermez.')
para(731,'Yük J, aktif pencere boyunca tüketilen enerjidir. Fark J, aynı sürede boşta tüketilecek enerjinin çıkarılmasıyla bulunur. İşaretli farklar yuvarlanmadan önce toplanmıştır.',9)
c.showPage()
start('Ölçüm protokolü ve sensör erişimi','04   Yöntem')
for i,(title,body) in enumerate([
('Kart ve yazılım','Raspberry Pi 5 üzerinde PCIe AKD1000, Akida SDK 2.19.3 ve fiziksel cihaz 0 kullanıldı. 180 paket karıştırılmış sırayla (tohum 761) çalıştırıldı. Özgün dosya özetleri kontrol edildi. İlk predict çıktısı ayrıldı. Toplu tamsayı ve SoH doğrulamasını 10 tekil ısınma çağrısı izledi.'),
('Zaman pencereleri','Kart eşlenmiş durumda 3 sn beklendi ve 9 sn boşta ölçüldü. 3 sn sürekli geçiş yükü ardından hazır girdilerle yaklaşık 12 sn tekil predict çağrısı yapıldı. Kodlama dahil değildir. Aynı dönemde bağımsız bir işlem yaklaşık 5 Hz ile PMIC, Aibox yaklaşık 1 Hz ile Tapo P115 ölçümü aldı.'),
('Eşzamanlama ve integrasyon',f"Aibox ve RPi5 saatleri her koşuda üç sorgunun en kısa gidiş dönüşüyle eşlendi. Başlangıç ve bitiş ofsetleri arasındaki en büyük fark {fmt(max(abs(x['sync'][1]-x['sync'][3]) for x in allr)*1000,1)} ms. Priz gücü trapez, PMIC gücü sorgu orta noktaları arasındaki süre paylarıyla hesaplandı. Sensörün kendi gecikmesi ayrıca kalibre edilmedi."),
('Hesap','ΔP = P(yük) − P(boşta). Ek enerji = ΔP × yük süresi. Ek mJ/çağrı = 1000 × ek enerji (J) / çağrı sayısı. Kalan = ΔP(priz) − ΔP(PMIC). Priz AC, iç hatlar DC tarafındadır. Adaptör ve dönüştürücü verimleri bilinmediği için kalan değer doğrudan kart tüketimine dönüştürülemez.'),
('INA sayacı','power_measurement_enabled etkinleştirilirken “Unable to init INA: failed to send to bus: -2” hatası alındı. Proje notlarında başka bir ana bilgisayarda da aynı belirti kayıtlıdır. Bu hata tek başına fiziksel sensörün eksik olduğunu göstermez. Kart revizyonu ve INA desteği üreticiyle teyit edilmelidir.'),
('Kaynak ve izlenebilirlik','BrainChip, AKD1000 referans kartı için ölçüm örneği sunar. Bu kartla ilgili doğrulanmış bir yazılım düzeltmesi bulunamadı. Aşağıdaki bağlantılar üretici belgelerine gider. Deney kodu ve ölçüm kayıtları ek arşivdedir.')]):
 y=116+i*109;h(y,title);assert para(y+21,body,9.8)<y+108
for j,(label,url) in enumerate([('BrainChip • Güç ölçümü','https://doc.brainchipinc.com/power_number.html'),('Akida çalışma zamanı API','https://doc.brainchipinc.com/api_reference/akida_apis.html'),('AKD1000 M.2 ürün belgesi','https://brainchip.com/wp-content/uploads/2025/04/AKD1000-M.2-Product-Brief-1.0.pdf')]):
 x=45+j*173;text(x,758,label,9,True,teal);c.linkURL(url,(x,80,x+160,96))
para(780,'D1_outer02_seed3_flat ilk ön kontrolde bir tamsayı farkı verdi (SoH farkı 0). Yük başlamadan yeniden eşlendi. Başarılı tekrar hesaplara alındı. Tek ön çağrı her durumda yeterli olmayabilir.',8.5)
c.showPage()
for k,x in rr.items():
 start(f"{x['dataset']}   /   Hücre {x['cell']}   /   {x['arm']}   /   Tohum {x['seed']}",k)
 para(107,f"{x['n']} tekil çıkarım • {fmt(x['seconds'])} sn • {fmt(x['n']/x['seconds'],1)} çağrı/sn. Ön çağrı SoH farkı {fmt(x['warm'],6)}. Isınma sonrasında ve yük bitiminde toplu tamsayı ile SoH kontrolleri geçti.")
 pos=[45,153,222,290,355,420,488]
 box(146,22);line(161,['Kaynak','Boşta W','Yük W','Fark W','Yük J','Fark J','Ek mJ/çağrı'],pos,True)
 for i,(src,name) in enumerate([('wall','Priz'),('pmic','PMIC'),('residual','Kalan fark')]):
  line(187+i*23,[name]+[fmt(x[src][f],4) if f in x[src] else '—' for f in ['idle','load','delta','load_j','delta_j','delta_mj']],pos,i==2)
 h(279,'Hat bazında güç ve enerji')
 rails_table([x],312)
 h(659,'Ölçüm sınırı')
 para(682,f"Yükün tümü için prizde {fmt(x['wall']['load_mj'],4)} mJ/çağrı, PMIC hatlarında {fmt(x['pmic']['load_mj'],4)} mJ/çağrı ölçüldü. Ek enerji sütunu boşta referansını çıkarır. Kalan fark, kartın olası katkısıyla birlikte dönüşüm kayıplarının değişimini, izlenmeyen yükleri ve ölçüm belirsizliğini içerir.")
 if k=='D1_outer02_seed3_flat':para(740,'İlk denemede ön kontrolde bir tamsayı farkı kaydedildi. Bu sayfa başarılı ikinci denemeye aittir.',9)
 para(759,'E33D • RPi5 ve AKD1000 • Kartın bağımsız güç sayacı kullanılamadı. Bu koşu çip gücünü tek başına belirlemez.',9)
 c.showPage()
c.save()
pdf=PdfReader(o/'E33D_Ic_Hatlar_ve_Calisma_Farki.pdf');assert len(pdf.pages)==184
w=PdfWriter()
for p in pdf.pages[:4]:w.add_page(p)
w.write(str(o/'00_Danisman_Ozeti.pdf'))
with zipfile.ZipFile(o/'02_Olcumler.zip','w',8) as z:
 for f in [P('rails01.py'),P('rails_index.json'),P('rails01.log'),P('rapor.py'),*root.glob('*')]:z.write(f)
 z.writestr('results.json',json.dumps(rr,indent=2))
with zipfile.ZipFile(o/'02_Olcumler.zip') as z:assert z.testzip()==None

