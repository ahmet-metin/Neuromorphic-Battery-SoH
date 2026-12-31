from pathlib import Path as P
import json,zipfile
p=P(__file__).resolve().parent
r,f=[json.loads((p/n).read_bytes()) for n in ('e29_cpu.json','fbz_cpu.json')]
assert len(r)==len(f)==6 and all(x['integer'] and x['soh_max']==x['batch_max']==x['physical_ref_max']==0 and abs(x['rmse']-x['physical_rmse'])<1e-7 for x in f)
html="""<!doctype html><html lang="tr"><meta charset="utf-8"><title>CPU eşdeğerlik kontrolü</title><style>body{max-width:970px;margin:4% auto;padding:0 4%;color:#17344b;font:16px/1.45 Segoe UI,Arial}h2,b,a{color:#006860}th,td{padding:9px;text-align:left;border-bottom:1px solid #ccd}table{width:100%;border-collapse:collapse}th{background:#e1f3f5}tr{break-inside:avoid}</style><body>07.12.2026 · Danışman madde 1 · Pilot hazırlığı<h1>CPU çıktılarının doğrulanması</h1>
<p><b>12 model, 146 ayrı gözlem, 584 tekil tahmin.</b> Windows x64, Python 3.11.8, batch 1. Model seçimi outer00 ve seed 0. Bu kontrol RPi5 hız veya güç ölçümü içermez.</p>
<h2>Model kimliği ve karşılaştırma sınırı</h2>
<p><b>E29E2.</b> Öğretmensiz ANN ve SNN adayları aynı kodlanmış girişleri kullanır. Girişler D1 için A, D2 için fourbin_AD ve D3 için D olarak seçildi. Seçim özellik türüne dayanır. Her çiftin giriş SHA-256 değerleri aynıdır. Conv1D, dört gerilim bölgesi, dikkat ve artık bağlantı ortaktır. ANN sürekli aktivasyon, SNN eşik aşımında ateşleme ve çıkarımlı sıfırlama kullanır. ANN, sızıntılı durum tutan bir analog referanstır. Katı anlamda ileri beslemeli klasik ANN şartı varsa bu ayrım korunmalıdır.</p>
<p><b>E33D.</b> Girdi 5 × 32 × 3. İki evrişim ve iki tam bağlı katman, FLAT veya GAP. Dönüştürülmüş modelin CPU yürütmesi fiziksel pilotla aynı FBZ dosyasını kullanır. E29E2 girişi 5 × 250 × 3 ve mimarisi farklıdır. E33D modeli E29E2 LIF ağının donanıma aktarılmış sürümü olarak sunulamaz.</p>
<h2>Tekil tahminlerden RMSE</h2><table><tr><th>Hücre</th><th>n</th><th>E29 ANN</th><th>E29 SNN</th><th>E33 FLAT</th><th>E33 GAP</th></tr>"""
for i in [0,2,4]:
 a,b=r[i:i+2];assert a['xsha']==b['xsha'] and a['rpt']==b['rpt']
 html+='<tr><td>'+a['ds']+' / '+a['cell']+'</td><td>'+str(a['n'])+'</td>'+''.join('<td>'+format(x['rmse'],'.6f').replace('.',',')+'</td>' for x in [a,b,*f[i:i+2]])+'</tr>'
html+='''</table><p>PyTorch 2.14.1+cpu, tek iş parçacığı, FP32. Arşiv tahminleriyle maksimum mutlak fark 5,96 × 10⁻⁸. Akida SDK 2.19.3 yazılım modunda altı FBZ için tamsayı ve SoH farkı sıfır. Fiziksel karşılaştırma önceki pilotun aynı model özeti ve aynı referansa karşı kaydettiği doğrulama kararına dayanır. Yeni fiziksel test yapılmadı. İlk çağrı riski ayrıca izlenmelidir.</p>
<h2>Pilot kararı</h2><p>CPU’da ANN ile SNN karşılaştırması için E29E2 çifti uygundur. E33D için aynı FBZ yazılım ve kartta karşılaştırılabilir. İkinci ölçüm SDK yazılım yürütmesine göredir. Optimize CPU karşılaştırması ve aynı LIF modelinin fiziksel eşdeğerliği açık kalır. Farklı ağlar arasındaki süre oranı saf donanım hızlanması olarak kullanılamaz.</p>
<p>RPi5 ön kontrolü için pilot dizininde ilgili Python ortamlarıyla <code>python check.py torch</code> ve <code>python check.py akida</code> çalıştırılır. Fiziksel karta eşleme yapılmaz. Ölçümden önce bu kontrol ve gerçek kart başlatma testi ayrı kaydedilmelidir.</p><a href="e29_cpu.json">E29E2 kayıtları</a> · <a href="fbz_cpu.json">E33D kayıtları</a> · <a href="pilot.zip">Taşınabilir paket</a></body></html>'''
(p/'00_CPU_Dogrulama.html').write_text(html,encoding='utf8')
with zipfile.ZipFile(p/'pilot.zip','w',8) as z:
 for g in (p/'pilot').glob('*'):
  if g.is_file():z.write(g,'pilot/'+g.name)
with zipfile.ZipFile(p/'pilot.zip') as z:assert z.testzip()==None;print(len(z.namelist()))
