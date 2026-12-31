"""Seviye geçişli iki akışlı iğnecik kodlayıcı (plan.md 5.2).

V-akışı: voltaj, v0 + i*dV seviyesini yukarı yönde geçtiğinde i. nöron ateşler.
         Histerezis h: son ateşleyen seviyenin h altına inilmeden aynı seviye
         yeniden ateşlemez. h = 0 iken gürültü seviye çevresinde titreşime yol açar.
Q-akışı: her dQ'luk şarj birikiminde tek bir saat nöronu ateşler.
IC okuması: iki V-olayı arasındaki Q-olayı sayısı * dQ / dV. Türev ya da
            yumuşatma filtresi yoktur; yalnız olay sayımı vardır.
"""
import numpy as np


def v_olaylari(v, dV, h, v0):
    """Yukarı yönlü seviye geçişleri.

    Dönüş: (ornek_indisi, seviye) dizileri. Bir örnekte birden çok seviye
    geçilirse her seviye ayrı olay olarak, aynı örnek indisiyle yazılır.
    """
    v = np.asarray(v, dtype=float)
    # Başlangıç durumu: ilk örneğin altında kalan en yüksek seviye "ateşlemiş" sayılır.
    k = int(np.floor((v[0] - v0) / dV))
    idx, lev = [], []
    for n in range(1, len(v)):
        x = v[n]
        # Yukarı: bir sonraki seviye geçildiyse ateşle (birden çok seviye olabilir).
        while x >= v0 + (k + 1) * dV:
            k += 1
            idx.append(n)
            lev.append(k)
        # Aşağı: son ateşleyen seviyenin h altına inildiyse o seviyeyi yeniden kur.
        while x < v0 + k * dV - h:
            k -= 1
    return np.asarray(idx, dtype=int), np.asarray(lev, dtype=int)


def q_sayaci(q, dQ):
    """Her örnekte o ana kadar üretilmiş Q-olayı sayısı (birikimli).

    Şarj birikimi azalırsa sayaç geri gitmez (saat nöronu yalnız ileri sayar).
    """
    q = np.asarray(q, dtype=float)
    birikim = np.maximum.accumulate(q - q[0])
    return np.floor(birikim / dQ).astype(int)


def ic_ignecik(v, q, dV, dQ, h, v0, v1, w):
    """İğnecik kodundan IC eğrisi.

    Her seviye için ilk ateşleme anı alınır. l ile l+w seviyelerinin ilk
    ateşlemeleri arasındaki Q-olayı sayısı, (w*dV) genişliğindeki pencerenin
    IC değerini verir: sayi * dQ / (w*dV).

    Dönüş: dict(seviye_v, ic, n_v, n_q). n_v ve n_q, [v0, v1] penceresindeki
    toplam V- ve Q-olayı sayılarıdır (tekrarlı ateşlemeler dahil).
    """
    idx, lev = v_olaylari(v, dV, h, v0)
    qs = q_sayaci(q, dQ)
    lmax = int(np.floor((v1 - v0) / dV))
    pencere = (lev >= 0) & (lev <= lmax)
    idx_p, lev_p = idx[pencere], lev[pencere]
    ilk = np.full(lmax + 1, -1, dtype=int)
    for i, l in zip(idx_p[::-1], lev_p[::-1]):  # tersten: en son yazılan = ilk ateşleme
        ilk[l] = i
    sev, ic = [], []
    for l in range(0, lmax + 1 - w):
        a, b = ilk[l], ilk[l + w]
        if a < 0 or b < 0 or b < a:
            continue
        sev.append(v0 + (l + w / 2) * dV)
        ic.append((qs[b] - qs[a]) * dQ / (w * dV))
    if len(idx_p):
        n_q = int(qs[idx_p.max()] - qs[idx_p.min()])
    else:
        n_q = 0
    return dict(seviye_v=np.asarray(sev), ic=np.asarray(ic),
                n_v=int(pencere.sum()), n_q=n_q)
