"""D3 (UConn-ISU-ILCC LFP) ham RPT verisinden referans şarj/deşarj eğrilerini çıkarır.

Girdi : 02_Veri/ham/uconn_lfp/rpt_data.zip (rpt_cell_XX_partYY.csv)
Çıktı : 02_Veri/ara/uconn_ref/cellXX.npz (depo dışı). Her RPT için ref_chg ve ref_dchg
        bölümlerinin zaman, voltaj, akım ve kapasite dizileri, ayrıca Week Number ve
        birikimli çevrim sayısı.

Birikimli çevrim: "Num Cycles" (son RPT'den bu yana yapılan çevrim) RPT'ler boyunca toplanır.

Çalıştırma (makale kökünden):
  .venv\\Scripts\\python.exe 03_Kod\\01_Fizibilite\\uconn_ref_cikar.py 51 52 53 54 55
"""
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ZIP = os.path.join(KOK, "02_Veri", "ham", "uconn_lfp", "rpt_data.zip")
CIKTI = os.path.join(KOK, "02_Veri", "ara", "uconn_ref")
SUTUN = ["Week Number", "RPT Number", "Time (s)", "Voltage (V)", "Current (A)", "Capacity (Ah)",
         "Segment Key", "Num Cycles"]


def hucre_cikar(z, hucre):
    adlar = sorted((n for n in z.namelist() if re.search(rf"rpt_cell_{hucre:02d}_part\d+\.csv$", n)),
                   key=lambda n: int(re.search(r"part(\d+)", n).group(1)))
    parcalar = []
    for ad in adlar:
        for blok in pd.read_csv(z.open(ad), usecols=SUTUN, chunksize=500_000):
            parcalar.append(blok[blok["Segment Key"].isin(["ref_chg", "ref_dchg"]) |
                                 blok["Num Cycles"].notna()])
    d = pd.concat(parcalar, ignore_index=True)
    rpt_ler = sorted(d["RPT Number"].dropna().unique())
    cikti, cevrim = {}, 0.0
    for i, r in enumerate(rpt_ler):
        g = d[d["RPT Number"] == r]
        nc = g["Num Cycles"].dropna()
        cevrim += float(nc.iloc[0]) if len(nc) else 0.0
        for seg in ("ref_chg", "ref_dchg"):
            s = g[g["Segment Key"] == seg]
            on = f"r{i:03d}_{seg}"
            cikti[on + "_t"] = s["Time (s)"].to_numpy(float)
            cikti[on + "_v"] = s["Voltage (V)"].to_numpy(float)
            cikti[on + "_i"] = s["Current (A)"].to_numpy(float)
            cikti[on + "_q"] = s["Capacity (Ah)"].to_numpy(float)
        cikti[f"r{i:03d}_hafta"] = np.array(float(g["Week Number"].iloc[0]))
        cikti[f"r{i:03d}_cevrim"] = np.array(cevrim)
    cikti["rpt_sayisi"] = np.array(len(rpt_ler))
    return cikti


def main():
    os.makedirs(CIKTI, exist_ok=True)
    z = zipfile.ZipFile(ZIP)
    for h in [int(x) for x in sys.argv[1:]]:
        c = hucre_cikar(z, h)
        np.savez_compressed(os.path.join(CIKTI, f"cell{h:02d}.npz"), **c)
        print(f"cell{h:02d}: {int(c['rpt_sayisi'])} RPT", flush=True)


if __name__ == "__main__":
    main()
