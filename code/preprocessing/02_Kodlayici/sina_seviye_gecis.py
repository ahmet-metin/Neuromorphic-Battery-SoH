"""seviye_gecis.py için yapay sinyallerle sınamalar. Çalıştırma: python sina_seviye_gecis.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seviye_gecis import ic_ignecik, q_sayaci, v_olaylari  # noqa: E402


def sina_dogrusal_rampa():
    v = np.linspace(3.0, 3.1, 10001)  # 100 mV rampa
    idx, lev = v_olaylari(v, dV=0.001, h=0.0, v0=3.0)
    assert len(idx) == 100, len(idx)
    assert np.all(np.diff(lev) == 1)


def sina_titresim_ve_histerezis():
    rng = np.random.default_rng(0)
    v = 3.0005 + 0.0008 * rng.standard_normal(5000)  # sabit voltaj + gürültü
    n0 = len(v_olaylari(v, dV=0.001, h=0.0, v0=3.0)[0])
    n2 = len(v_olaylari(v, dV=0.001, h=0.002, v0=3.0)[0])
    n5 = len(v_olaylari(v, dV=0.001, h=0.005, v0=3.0)[0])
    assert n0 > 100, n0       # histerezis yoksa titreşim
    # h = 2 mV ≈ 2,5σ yetmez: tepeden tepeye gürültü ~6σ ≈ 5 mV. h tepe genliğine göre seçilir.
    assert n2 > n0 / 20, (n0, n2)
    assert n5 < n0 / 100, (n0, n5)


def sina_q_sayaci():
    q = np.array([0.0, 0.4, 0.9, 1.1, 1.0, 2.05, 3.0])
    assert list(q_sayaci(q, 1.0)) == [0, 0, 0, 1, 1, 2, 3]


def sina_bilinen_ic():
    # Q(V) = 100*(V-3) + A*sin(2*pi*(V-3)/0.1), dQ/dV = 100 + A*2*pi/0.1*cos(...)
    # A = 1 iken dQ/dV > 0 kalır (Q tekdüze artar; şarjda gerçek durum budur).
    A = 1.0
    v = np.linspace(3.0, 3.2, 200001)
    q = 100 * (v - 3.0) + A * np.sin(2 * np.pi * (v - 3.0) / 0.1)
    r = ic_ignecik(v, q, dV=0.001, dQ=0.01, h=0.0, v0=3.0, v1=3.2, w=5)
    gercek = 100 + A * 2 * np.pi / 0.1 * np.cos(2 * np.pi * (r["seviye_v"] - 3.0) / 0.1)
    hata = np.max(np.abs(r["ic"] - gercek)) / np.max(gercek)
    assert hata < 0.05, hata


if __name__ == "__main__":
    for ad, f in list(globals().items()):
        if ad.startswith("sina_"):
            f()
            print("GECTI", ad)
