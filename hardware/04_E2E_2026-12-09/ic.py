import numpy as np
from seviye_gecis import q_sayaci,v_olaylari
DV,H=0.002,0.001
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
