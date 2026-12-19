"""MIT. Detectability test used as a gate inside the easy-set generator (same test as audit_v1 A2, on in-memory frames):
block-level SCR of the ship's predicted signature window against random open-sea windows of the same shape in the same clip."""
import math
import numpy as np

BLK = 8
ANN_IN, ANN_OUT = 15.0, 60.0


def tail_thr(x, p):
    x = x[np.isfinite(x)]
    if len(x) < 100:
        return float('nan'), False
    if len(x) * p >= 10:
        return float(np.quantile(x, 1 - p)), True
    q = np.quantile(x, 0.95)
    exc = x[x > q] - q
    return float(q + (exc.mean() if len(exc) else 0.0) * math.log(0.05 / p)), False


def detect(db, x0, y0, pix, wins, u, a, n_fa=3000, seed=0, pfa=1e-3):
    """db [F, n, n] float32 dB; wins[ship][frame] = (qe, qn, cu, ca, hu, ha) signature rectangles (range u / iso-range a axes);
    u, a: ground unit vectors (scene centre, mid frame). Returns per ship dict(scr [F], clut [F], thr, thr_empirical, margin [F])."""
    F, n, _ = db.shape
    nb = n // BLK
    bm = db[:, :nb * BLK, :nb * BLK].reshape(F, nb, BLK, nb, BLK).max((2, 4))
    sub = db[:, BLK // 2:nb * BLK:BLK, BLK // 2:nb * BLK:BLK]
    bj = np.arange(nb) * BLK + (BLK - 1) / 2
    BE, BN = np.meshgrid(x0 + bj * pix, y0 - bj * pix)
    ns = len(wins)
    win = np.zeros((ns, F, nb, nb), bool)
    for si in range(ns):
        for k in range(F):
            qe, qn, cu, ca, hu, ha = wins[si][k]
            de, dn = BE - qe, BN - qn
            du, da = de * u[0] + dn * u[1] - cu, de * a[0] + dn * a[1] - ca
            win[si, k] = (np.abs(du) <= hu) & (np.abs(da) <= ha)
    anyw = win.any(0) if ns else np.zeros((F, nb, nb), bool)
    rng = np.random.default_rng(seed)
    out = []
    for si in range(ns):
        scr = np.full(F, np.nan)
        clut = np.full(F, np.nan)
        for k in range(F):
            qe, qn, cu, ca, hu, ha = wins[si][k]
            w = win[si, k]
            if not w.any():
                continue
            others = np.delete(win[:, k], si, 0).any(0) if ns > 1 else np.zeros_like(w)
            de, dn = BE - qe, BN - qn
            du, da = de * u[0] + dn * u[1] - cu, de * a[0] + dn * a[1] - ca
            ann = (np.abs(du) <= hu + ANN_OUT) & (np.abs(da) <= ha + ANN_OUT) & ~((np.abs(du) <= hu + ANN_IN) & (np.abs(da) <= ha + ANN_IN)) & ~others
            if ann.sum() < 30:
                continue
            clut[k] = np.median(sub[k][ann])
            scr[k] = bm[k][w].max() - clut[k]
        hu = float(np.median([wins[si][k][4] for k in range(F)]))
        ha = float(np.median([wins[si][k][5] for k in range(F)]))
        m = int(math.ceil((max(hu, ha) + ANN_OUT) / (BLK * pix))) + 1
        oi, oj = np.meshgrid(np.arange(-m, m + 1), np.arange(-m, m + 1), indexing='ij')
        de, dn = oj * BLK * pix, -oi * BLK * pix
        du, da = de * u[0] + dn * u[1], de * a[0] + dn * a[1]
        wsel = (np.abs(du) <= hu) & (np.abs(da) <= ha)
        asel = (np.abs(du) <= hu + ANN_OUT) & (np.abs(da) <= ha + ANN_OUT) & ~((np.abs(du) <= hu + ANN_IN) & (np.abs(da) <= ha + ANN_IN))
        wi, wj = oi[wsel], oj[wsel]
        ai, aj = oi[asel], oj[asel]
        if len(ai) > 800:
            pick = rng.choice(len(ai), 800, replace=False)
            ai, aj = ai[pick], aj[pick]
        ei, ej = int(np.abs(wi).max()) + 1, int(np.abs(wj).max()) + 1
        fa = np.zeros(0)
        if 2 * ei + 1 < nb and 2 * ej + 1 < nb:
            ci = rng.integers(ei, nb - ei, n_fa)
            cj = rng.integers(ej, nb - ej, n_fa)
            kk = rng.integers(0, F, n_fa)
            WI, WJ = ci[:, None] + wi[None], cj[:, None] + wj[None]
            ok = ~anyw[kk[:, None], WI, WJ].any(1)
            pk = bm[kk[:, None], WI, WJ].max(1)
            AI, AJ = ci[:, None] + ai[None], cj[:, None] + aj[None]
            oob = (AI < 0) | (AI >= nb) | (AJ < 0) | (AJ >= nb)
            av = sub[kk[:, None], np.clip(AI, 0, nb - 1), np.clip(AJ, 0, nb - 1)].astype(np.float32)
            av[oob | anyw[kk[:, None], np.clip(AI, 0, nb - 1), np.clip(AJ, 0, nb - 1)]] = np.nan
            with np.errstate(all='ignore'):
                med = np.nanmedian(av, 1)
            ok &= np.isfinite(av).sum(1) >= 30
            fa = (pk - med)[ok]
        thr, emp = tail_thr(fa, pfa)
        out.append(dict(scr=scr, clut=clut, thr=thr, thr_empirical=emp, n_fa=int(len(fa)), margin=scr - thr,
                        fa_median=float(np.median(fa)) if len(fa) else float('nan')))
    return out
