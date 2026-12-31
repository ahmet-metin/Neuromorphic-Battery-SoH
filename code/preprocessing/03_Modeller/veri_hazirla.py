"""E2 girdileri: her (veri, pencere) için iğnecik kodlu IC dizileri (TASARIM.md §3).

Çıktı: 02_Veri/ara/e2/<veri>_<pencere>.npz (depo dışı)
  c      (N, L)  adım l: seviye l ile l+1'in ilk ateşlemeleri arasındaki Q-olayı sayısı × δQ/δV
  maske  (N, L)  1 = adım gözlendi
  soh, cevrim, hucre, rpt, n_v, n_q

Çalıştırma (makale kökünden):
  .venv\\Scripts\\python.exe 03_Kod\\03_Modeller\\veri_hazirla.py
"""
import os
import sys

import numpy as np

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(KOK, "03_Kod", "01_Fizibilite"))
sys.path.insert(0, os.path.join(KOK, "03_Kod", "02_Kodlayici"))
import veri_okuyucu as vo  # noqa: E402
from seviye_gecis import q_sayaci, v_olaylari  # noqa: E402

CIKTI = os.path.join(KOK, "02_Veri", "ara", "e2")
DV, H, DQ_ORAN = 0.002, 0.001, 0.001
C_NOM = {"D1": 5.0, "D2": 0.74, "D3": 1.2}
PENCERE = {
    "D1": {"medium": (3.50, 4.00), "full": (3.20, 4.20), "narrow": (3.60, 3.85)},
    "D2": {"medium": (3.70, 4.00), "full": (3.60, 4.20), "narrow": (3.75, 3.95)},
    "D3": {"medium": (3.20, 3.426), "full": (2.70, 3.426), "narrow": (3.30, 3.426)},
}
OKUYUCU = {"D1": vo.d1_uofm, "D2": vo.d2_oxford, "D3": vo.d3_uconn}


def ignecik_ic(v, q, v0, v1, dq):
    """Sabit uzunluklu IC dizisi ve maske. L = (v1 - v0) / δV adım."""
    L = int(round((v1 - v0) / DV))
    idx, lev = v_olaylari(v, DV, H, v0)
    qs = q_sayaci(q, dq)
    ilk = np.full(L + 1, -1, dtype=int)
    for i, l in zip(idx[::-1], lev[::-1]):
        if 0 <= l <= L:
            ilk[l] = i
    c, m = np.zeros(L), np.zeros(L)
    for l in range(L):
        a, b = ilk[l], ilk[l + 1]
        if a >= 0 and b >= a:
            c[l] = (qs[b] - qs[a]) * dq / DV
            m[l] = 1.0
    pen = (lev >= 0) & (lev <= L)
    n_v = int(pen.sum())
    n_q = int(qs[idx[pen]].max() - qs[idx[pen]].min()) if n_v else 0
    return c, m, n_v, n_q


def main():
    os.makedirs(CIKTI, exist_ok=True)
    for kod, oku in OKUYUCU.items():
        satir = oku()
        ilk_kap = {}
        for x in sorted(satir, key=lambda s: (s["hucre"], s["rpt"])):
            ilk_kap.setdefault(x["hucre"], x["kapasite_ah"])
        dq = DQ_ORAN * C_NOM[kod]
        for pad, (v0, v1) in PENCERE[kod].items():
            C, Mk, meta = [], [], []
            for x in satir:
                c, m, nv, nq = ignecik_ic(x["v"], x["q"], v0, v1, dq)
                C.append(c)
                Mk.append(m)
                meta.append((x["hucre"], x["rpt"], x["cevrim"], x["kapasite_ah"] / ilk_kap[x["hucre"]], nv, nq))
            hucre, rpt, cevrim, soh, nv, nq = map(np.array, zip(*meta))
            np.savez_compressed(os.path.join(CIKTI, f"{kod}_{pad}.npz"), c=np.array(C), maske=np.array(Mk),
                                soh=soh.astype(float), cevrim=cevrim.astype(float), hucre=hucre.astype(str),
                                rpt=rpt.astype(int), n_v=nv.astype(int), n_q=nq.astype(int))
            M = np.array(Mk)
            print(f"{kod} {pad:6s} N={len(C)} L={M.shape[1]} tam_gozlem={np.mean(M.min(1) == 1):.2f} "
                  f"V medyan={np.median(nv):.0f} Q medyan={np.median(nq):.0f} SoH [{soh.min():.3f}, {soh.max():.3f}]",
                  flush=True)


if __name__ == "__main__":
    main()
