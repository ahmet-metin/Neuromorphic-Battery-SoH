"""Üç veri setinden, öncülün kullandığı kaynaklarla tek bir şarj eğrisi okuyan ortak işlevler.

Her işlev, karakterizasyon (RPT) başına dict(hucre, rpt, cevrim, kapasite_ah, t, v, q, q_toplam)
döndürür. v ve q yalnız sabit akım (CC) evresini kapsar; q_toplam, CV dahil o şarjın toplam
şarjıdır (SoC paydası).

- D1 UofM NMC   : OCV_wExpansion.csv, C/20 şarj (200–300 mA), hücre 01, 03, 10, 11, 12.
                  Kapasite = o RPT'nin "Capacity [Ah]" en büyük değeri.
- D2 Oxford     : C1ch (1C) şarj; kapasite = C1dc deşarj kapasitesi.
- D3 UConn LFP  : 02_Veri/ara/uconn_ref/cellXX.npz (uconn_ref_cikar.py). ref_chg etiketi bir
                  RPT içinde birden çok 1C şarj adımı içerir ve kapasite sayacı her adımda
                  sıfırlanır. Kullanılan eğri: ref_dchg'den (C/3 referans deşarjı) sonraki ilk
                  1C CC şarj adımı (≈%0 SoC'den başlar) ve onu izleyen CV adımı.
                  Kapasite = ref_dchg kapasitesi.
"""
import os
import zipfile

import numpy as np
import pandas as pd
import scipy.io as sio

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HAM = os.path.join(KOK, "02_Veri", "ham")
ARA = os.path.join(KOK, "02_Veri", "ara")


def _en_uzun_ardisik(maske):
    en, bas, iyi = 0, None, (0, 0)
    for k, m in enumerate(np.append(maske, False)):
        if m and bas is None:
            bas = k
        elif not m and bas is not None:
            if k - bas > en:
                en, iyi = k - bas, (bas, k)
            bas = None
    return iyi


def d1_uofm(hucreler=("01", "03", "10", "11", "12")):
    z = zipfile.ZipFile(os.path.join(HAM, "uofm", "data.zip"))
    out = []
    for h in hucreler:
        o = pd.read_csv(z.open(f"data/{h}/OCV_wExpansion.csv"))
        o.columns = ["t", "I", "V", "exp", "T", "Q", "cap", "cyc", "thr"]
        for r, (c, g) in enumerate(o.groupby("cyc", sort=True)):
            g = g.reset_index(drop=True)
            a, b = _en_uzun_ardisik(((g.I > 200) & (g.I < 300)).to_numpy())
            s = g.iloc[a:b]
            q = s.Q.to_numpy(float) - s.Q.iloc[0]
            out.append(dict(veri="D1", hucre=h, rpt=r, cevrim=float(c), kapasite_ah=float(g.cap.max()),
                            t=s.t.to_numpy(float), v=s.V.to_numpy(float), q=q, q_toplam=float(q[-1])))
    return out


def d2_oxford():
    m = sio.loadmat(os.path.join(HAM, "oxford", "Oxford_Battery_Degradation_Dataset_1.mat"),
                    squeeze_me=True, struct_as_record=False)
    out = []
    for h in range(1, 9):
        c = m[f"Cell{h}"]
        for r, ad in enumerate(sorted(c._fieldnames)):
            x = getattr(c, ad)
            v, q = np.asarray(x.C1ch.v, float), np.asarray(x.C1ch.q, float) / 1000.0
            t = np.asarray(x.C1ch.t, float) * 86400.0
            son = int(np.argmax(v >= 4.195)) if np.any(v >= 4.195) else len(v)
            out.append(dict(veri="D2", hucre=str(h), rpt=r, cevrim=float(ad[3:]),
                            kapasite_ah=float(-np.min(x.C1dc.q)) / 1000.0,
                            t=t[:son] - t[0], v=v[:son], q=q[:son] - q[0], q_toplam=float(q[-1] - q[0])))
    return out


def _adimlar(t, q):
    sinir = sorted(set([-1] + np.where(np.diff(q) < -1e-3)[0].tolist()
                       + np.where(np.diff(t) > 60)[0].tolist() + [len(t) - 1]))
    return [(a + 1, b + 1) for a, b in zip(sinir[:-1], sinir[1:]) if b - a >= 3]


def d3_uconn(hucreler=(51, 52, 53, 54, 55)):
    out = []
    for h in hucreler:
        d = np.load(os.path.join(ARA, "uconn_ref", f"cell{h:02d}.npz"))
        for r in range(int(d["rpt_sayisi"])):
            on = f"r{r:03d}_"
            t, v, i, q = (d[on + "ref_chg_" + k] for k in "tviq")
            td = d[on + "ref_dchg_t"]
            qd = d[on + "ref_dchg_q"]
            if len(t) < 30 or len(td) < 30:
                continue
            adim = [(a, b) for a, b in _adimlar(t, q) if t[a] > td.max()]
            cc = [(a, b) for a, b in adim if np.median(i[a:b]) > 1.0 and v[a] < 2.9]
            if not cc:
                continue
            a, b = cc[0]
            sonraki = [(x, y) for x, y in adim if x >= b]
            cv_q = float(q[sonraki[0][0]:sonraki[0][1]].max()) if sonraki and np.median(
                i[sonraki[0][0]:sonraki[0][1]]) < 1.0 else 0.0
            qq = q[a:b] - q[a]
            out.append(dict(veri="D3", hucre=str(h), rpt=r, cevrim=float(d[on + "cevrim"]),
                            kapasite_ah=float(np.max(qd) - np.min(qd)),
                            t=t[a:b] - t[a], v=v[a:b], q=qq, q_toplam=float(qq[-1] + cv_q)))
    return out
