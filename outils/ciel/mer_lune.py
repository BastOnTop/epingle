"""Houle répétable (textures/houle.webp : pente x, pente z, hauteur, écume, quatre tuiles grises) et lune (textures/lune.webp).
python3 mer_lune.py dossier"""
import sys, numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom
D = sys.argv[1]; rng = np.random.default_rng(5)
# --- Houle : spectre de Phillips sur une tuile de 60 m, crêtes pincées, écume là où la surface se replie
N, L, V = 512, 60., 7.5; k1 = np.fft.fftfreq(N, L / N) * 2 * np.pi; KX, KZ = np.meshgrid(k1, k1); K = np.hypot(KX, KZ); K[0, 0] = 1e-6
w = np.array([-.94, .34]); cos = (KX * w[0] + KZ * w[1]) / K; Lg = V * V / 9.81
P = np.exp(-1 / (K * Lg) ** 2) / K ** 4 * (np.abs(cos) ** 2.2 * .9 + .1) * np.where(cos < 0, .25, 1) * np.exp(-(K * .11) ** 2); P[0, 0] = 0
H = np.fft.fft2(rng.standard_normal((N, N))) * np.sqrt(P); H[np.abs(K) < 2 * np.pi / L * 1.5] *= .5
f = lambda X: np.real(np.fft.ifft2(X)); h = f(H); S = .42 / h.std(); H *= S; h *= S
dx, dz = f(-1j * KX / K * H), f(-1j * KZ / K * H); sx, sz = f(1j * KX * H), f(1j * KZ * H); c = 1.15
J = (1 + c * f(KX * KX / K * H)) * (1 + c * f(KZ * KZ / K * H)) - (c * f(KX * KZ / K * H)) ** 2
# déplacement horizontal (crêtes plus pointues) : on relit la surface décalée
from scipy.ndimage import map_coordinates
j, i = np.mgrid[0:N, 0:N].astype(float); px = L / N; lis = lambda a, o=-1: map_coordinates(a, [j + o * c * dz / px, i + o * c * dx / px], order=1, mode='wrap')
sx, sz, h2 = lis(sx), lis(sz), lis(h); J = lis(J); seuil = np.percentile(J, 9); ec = np.clip((seuil - J) / (seuil - np.percentile(J, .6)), 0, 1)
ec = np.maximum(ec, gaussian_filter(ec, 1.6, mode="wrap") * 1.3); print('pente', sx.std(), sz.std(), 'écume', ec.mean())
T = np.vstack([np.clip(sx / 1.6 * .5 + .5, 0, 1), np.clip(sz / 1.6 * .5 + .5, 0, 1), np.clip(h2 / h2.std() / 6 + .5, 0, 1), ec])
Image.fromarray((T * 255 + .5).astype(np.uint8)).convert('RGB').save(D + '/houle.webp', quality=84, method=6)
# --- Lune presque pleine : mers, cratères, rayons, éclairée un peu de côté
M = 768; y, x = (np.mgrid[0:M, 0:M] + .5) / M * 2 - 1; r2 = x * x + y * y; z = np.sqrt(np.clip(1 - r2, 0, 1)); B = np.stack([x, -y, z], -1)
def bruit(s): a = gaussian_filter(rng.standard_normal((M, M)), s); return a / a.std()
fb = .5 * bruit(38) + .28 * bruit(16) + .18 * bruit(7) + .10 * bruit(3); mers = np.zeros((M, M))
for a, b, R in [(-.50, .42, .30), (-.62, .05, .30), (.18, .48, .19), (.36, .22, .22), (.56, .06, .17), (.70, .34, .11), (-.22, -.28, .20), (-.52, -.30, .16), (.52, -.14, .13), (-.05, .72, .13), (.30, .02, .12)]:
    mers = np.maximum(mers, 1 / (1 + np.exp((np.hypot(x - a, -y - b) - R + fb * .035) * 34)))
alb = .86 + .045 * fb - .40 * mers * (1 + .10 * fb); alt = np.zeros((M, M))
def crat(n, rmin, rmax, e):
    global alt
    for _ in range(n):
        t = rng.random() * 6.283; q = np.sqrt(rng.random()) * .985; cx, cy = np.cos(t) * q, np.sin(t) * q; c = np.array([cx, cy, np.sqrt(1 - q * q)]); R = rmin * (rmax / rmin) ** (rng.random() ** 2.2); m = int((R * 2.2) * M / 2) + 2
        u0, v0 = int((cx + 1) * M / 2), int((1 - cy) * M / 2); sl = np.s_[max(0, v0 - m):v0 + m, max(0, u0 - m):u0 + m]; d = np.linalg.norm(B[sl] - c, axis=-1) / R
        alt[sl] += e * R * (np.where(d < 1, d * d - 1, 0) * .8 + np.exp(-((d - 1) / .22) ** 2) * .55) * np.where(mers[sl] > .5, .45, 1)
crat(520, .008, .07, .42)
for cx, cy, R, e in [(-.14, -.68, .05, 1), (-.33, .16, .04, .8), (-.62, .14, .025, .7), (.62, -.45, .03, .4)]:      # Tycho, Copernic, Kepler : rayons clairs
    dx_, dy_ = x - cx, -y - cy; d = np.hypot(dx_, dy_); an = np.arctan2(dy_, dx_); ray = sum(np.cos(an * q + p) for q, p in zip((7, 11, 17, 23), rng.random(4) * 6)) / 4
    alb += e * (.20 * np.exp(-d / (R * 7)) * np.clip(.35 + ray, 0, 1) * 1.6 + .13 * np.exp(-(d / R) ** 2))
gy, gx = np.gradient(alt * M / 2); nx, ny = B[..., 0] - gx * 1.1, B[..., 1] + gy * 1.1; n = np.stack([nx, ny, z + .05], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
l = np.array([.42, .24, .87]); l /= np.linalg.norm(l); dif = np.clip(n @ l, 0, 1) ** .75; I = np.clip(alb * (.06 + .99 * dif), 0, 1) * np.clip((1 - np.sqrt(r2)) * M / 4, 0, 1)
Image.fromarray((I * 255).astype(np.uint8)).resize((256, 256), Image.LANCZOS).convert('RGB').save(D + '/lune.webp', quality=88, method=6)
