"""Peint le panorama de nuages du jeu (textures/nuages.webp).
Vrais volumes : chaque rayon traverse une couche de cumulus, éclairée de la gauche, de la droite et du dessus.
L'image empile quatre bandes grises : lumière de gauche, de droite, du dessus, opacité. Le jeu les recolore selon l'heure.
Lancement : python3 nuages.py [largeur] [sortie]   (pip install numba scipy pillow)"""
import sys, numpy as np
from numba import njit, prange
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
from PIL import Image
W = int(sys.argv[1]) if len(sys.argv) > 1 else 2560; H = W // 5; SORTIE = sys.argv[2] if len(sys.argv) > 2 else 'nuages.webp'
R = np.random.default_rng(11)

def worley(n, pts):
    P = R.random((pts ** 3, 3)); t = cKDTree(P, boxsize=1.0); g = (np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing='ij'), -1) + .5) / n
    d = t.query(g.reshape(-1, 3), workers=-1)[0].reshape(n, n, n) * pts; return np.clip(1 - d / 1.05, 0, 1)
def lisse(shape, s, **k):
    a = gaussian_filter(R.standard_normal(shape), s, mode='wrap'); return (a / a.std()).astype(np.float32)
N = 128
FORME = (.5 * worley(N, 5) + .30 * worley(N, 11) + .20 * worley(N, 23)).astype(np.float32); FORME = (FORME - FORME.mean()) / FORME.std()
FIN = (.55 * worley(96, 7) + .30 * worley(96, 15) + .15 * worley(96, 30)).astype(np.float32); FIN = (FIN - FIN.mean()) / FIN.std()
COUV = .75 * lisse((512, 512), 15) + .5 * lisse((512, 512), 6) + .25 * lisse((512, 512), 3)            # où il y a des nuages (80 km)
a = sum(w * lisse((1024, 1024), (s * 5, s)) for w, s in ((.5, 14), (.35, 6), (.25, 2.6), (.16, 1.2))); CIRRUS = a.astype(np.float32); MASQ = lisse((256, 256), 11)

@njit(fastmath=True)
def tri(V, x, y, z):
    n = V.shape[0]; x = (x % 1.) * n; y = (y % 1.) * n; z = (z % 1.) * n; i, j, k = int(x), int(y), int(z); u, v, w = x - i, y - j, z - k
    i %= n; j %= n; k %= n; a, b, c = (i + 1) % n, (j + 1) % n, (k + 1) % n
    return ((V[i, j, k] * (1 - w) + V[i, j, c] * w) * (1 - v) + (V[i, b, k] * (1 - w) + V[i, b, c] * w) * v) * (1 - u) + ((V[a, j, k] * (1 - w) + V[a, j, c] * w) * (1 - v) + (V[a, b, k] * (1 - w) + V[a, b, c] * w) * v) * u
@njit(fastmath=True)
def bil(V, x, y):
    n = V.shape[0]; x = (x % 1.) * n; y = (y % 1.) * n; i, j = int(x), int(y); u, v = x - i, y - j; i %= n; j %= n; a, b = (i + 1) % n, (j + 1) % n
    return (V[i, j] * (1 - v) + V[i, b] * v) * (1 - u) + (V[a, j] * (1 - v) + V[a, b] * v) * u
BASE, TOIT = 1.3, 4.4                # km
@njit(fastmath=True)
def dens(COUV, FORME, FIN, x, y, z, fin):
    r = np.sqrt(x * x + z * z); c = bil(COUV, x / 62. + .31, z / 62. + .17) - .52 - .75 * min(1., max(0., (r - 9.) / 26.))
    if c < 0: return 0.
    haut = min(1., c * 1.05); e = .35 + 2.7 * haut; h = (y - BASE) / e                  # le coeur du nuage monte plus haut que ses bords
    if h < 0 or h > 1: return 0.
    prof = min(1., h * 5.) * (1. - h) ** .6
    d = min(1., c * 2.6) * prof * 1.25 + .24 * tri(FORME, x / 5.2, y / 5.2, z / 5.2) - .30
    if d <= 0: return 0.
    if fin: d -= (.5 - .16 * tri(FIN, x / 1.35, y / 1.35, z / 1.35)) * .62 * (1. - min(1., d * 1.05))
    return max(0., min(1., d * 1.9))
@njit(parallel=True, fastmath=True)
def peindre(W, H, COUV, FORME, FIN, CIRRUS, MASQ):
    O = np.zeros((4, H, W), np.float32); SIG = 7.5
    for j in prange(H):
        el = ((H - .5 - j) / H) ** 2 * np.pi / 2; sy, cy = np.sin(el), np.cos(el)
        for i in range(W):
            az = (i + .5) / W * 2 * np.pi; dx, dz = np.cos(az) * cy, np.sin(az) * cy
            px, pz = -np.sin(az), np.cos(az)                  # « droite » de l'image (u croissant)
            T = 1.; L = np.zeros(3)
            s = max(sy, .012); t0, t1 = BASE / s, min(TOIT / s, 46.)
            if t0 < 46.:
                n = int(min(420, max(110, (t1 - t0) / .04))); pas = (t1 - t0) / n; t = t0 + pas * ((i * .7548777 + j * .5698403) % 1.)
                for _ in range(n):
                    x, y, z = dx * t, sy * t, dz * t; d = dens(COUV, FORME, FIN, x, y, z, True)
                    if d > .004:
                        k = 1. - np.exp(-d * SIG * pas)
                        for q in range(3):
                            if q == 0: lx, ly, lz = -px * .95, .31, -pz * .95
                            elif q == 1: lx, ly, lz = px * .95, .31, pz * .95
                            else: lx, ly, lz = 0., 1., 0.
                            o = 0.; u = .05; a = 0.
                            for _k in range(6):
                                m = a + u * .5; o += dens(COUV, FORME, FIN, x + lx * m, y + ly * m, z + lz * m, _k < 2) * u; a += u; u *= 1.7
                            o *= SIG; L[q] += T * k * (.72 * np.exp(-o * 1.0) + .28 * np.exp(-o * .15)) * (1. - .35 * np.exp(-d * 5.))
                        T *= 1. - k
                        if T < .01: break
                    t += pas
            # cirrus : voile étiré par le vent, loin au-dessus
            tc = 8.5 / max(sy, .06); X, Z = dx * tc, dz * tc; m = bil(MASQ, X / 150. + .4, Z / 150.) * .55 + .12; X += 2.2 * bil(MASQ, X / 60., Z / 60.)
            c = max(0., min(1., (bil(CIRRUS, X / 70., Z / 70.) * .55 + m - .10) * .72)); c = c * c * (3 - 2 * c) * .66 * min(1., max(0., (sy - .03) / .13))
            A = 1. - T; for_ = (1. - A) * c
            tot = A + for_
            for q in range(3): O[q, j, i] = (L[q] + for_ * .80) / tot if tot > 1e-3 else -1.
            O[3, j, i] = tot
    return O
O = peindre(W, H, COUV, FORME, FIN, CIRRUS, MASQ)
# sous les zones vides, on prolonge la lumière des bords : pas de liseré sombre
for q in range(4): O[q] = gaussian_filter(O[q] * (1 if q == 3 else np.maximum(O[3], 0)), .75, mode=('nearest', 'wrap'))
O[:3] = np.where(O[3] > 1e-3, O[:3] / np.maximum(O[3], 1e-3), -1)
vide = O[3] <= 1e-3; p = np.where(vide, 0, 1.); g = lambda a, s: gaussian_filter(a, s, mode=('nearest', 'wrap'))
for q in range(3):
    s = g(np.where(vide, 0, O[q]), 6); O[q] = np.where(vide, s / np.maximum(g(p, 6), 1e-3), O[q])
print([tuple(np.round(np.percentile(O[q][~vide], [2, 50, 98]), 2)) for q in range(3)], 'couvert', O[3].mean())
Image.fromarray((np.clip(O.reshape(4 * H, W), 0, 1) * 255 + .5).astype(np.uint8)).convert('RGB').save(SORTIE, quality=82, method=6)
