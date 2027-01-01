#!/usr/bin/env python3
"""Compose et fabrique la musique du jeu (rap trap et synthwave), sans aucun son enregistré ailleurs.

Usage : python3 outils/musique.py <dossier de sortie .wav> [morceau ...]
Chaque morceau est calculé en boucle parfaite : les fins de notes et l'écho reviennent au début.
"""
import sys, wave
import numpy as np
from scipy.signal import butter, sosfilt

SR = 44100
BAVARD = '-v' in sys.argv
rng = np.random.default_rng(84)
hz = lambda m: 440 * 2 ** ((np.asarray(m, float) - 69) / 12)

def filtre(x, genre, f, o=2):
    return sosfilt(butter(o, np.clip(np.asarray(f) / (SR / 2), 1e-4, .99), genre, output='sos'), x, axis=-1)
bas = lambda x, f, o=2: filtre(x, 'low', f, o)
haut = lambda x, f, o=2: filtre(x, 'high', f, o)
bande = lambda x, a, b, o=2: filtre(x, 'band', [a, b], o)

def scie(ph, dph):
    """Dent de scie sans repliement (polyBLEP)."""
    p = ph % 1; y = 2 * p - 1; dph = np.broadcast_to(dph, p.shape)
    a = p < dph; t = p[a] / dph[a]; y[a] -= t + t - t * t - 1
    b = p > 1 - dph; t = (p[b] - 1) / dph[b]; y[b] -= t * t + t + t + 1
    return y
def osc(f, n, onde='scie', ph=0):
    f = np.broadcast_to(np.asarray(f, float), (n,)); p = ph + np.cumsum(f) / SR; d = f / SR
    if onde == 'scie': return scie(p, d)
    if onde == 'carre': return (scie(p, d) - scie(p + .5, d)) * .7
    if onde == 'pouls': return (scie(p, d) - scie(p + .25, d)) * .7
    if onde == 'tri': return 2 * np.abs(2 * (p % 1) - 1) - 1
    return np.sin(2 * np.pi * p)
def env(n, a=.003, d=.2, s=0., r=.02, tenue=None):
    """Attaque, chute vers s, puis relâche à partir de tenue (secondes)."""
    t = np.arange(n) / SR; e = np.minimum(1, t / a) * (s + (1 - s) * np.exp(-np.maximum(0, t - a) / d))
    if tenue is not None: e *= np.where(t < tenue, 1, np.exp(-(t - tenue) / r))
    return e * np.minimum(1, (n - np.arange(n)) / 200)
def balaye(x, e, f0, f1):
    """Filtre passe-bas qui se ferme avec l'enveloppe e (1 : f1, 0 : f0), par fondu entre quatre filtres fixes."""
    F = np.geomspace(f0, f1, 4); u = np.clip(e, 0, 1) * 3; y = 0
    for i, f in enumerate(F): y = y + bas(x, f) * np.maximum(0, 1 - np.abs(u - i))
    return y

class Morceau:
    def __init__(s, bpm, mesures, swing=0.):
        s.d = 15 / bpm; s.N = int(round(mesures * 16 * s.d * SR)); s.mes = mesures; s.swing = swing; s.p = {}; s.kicks = []
    def piste(s, nom): return s.p.setdefault(nom, np.zeros((2, s.N)))
    def pose(s, nom, pas, x, v=1., pan=0.):
        """Ajoute un son au pas donné ; ce qui dépasse de la fin revient au début."""
        if s.swing and pas % 2 == 1: pas += s.swing
        i = int(round(pas * s.d * SR)) % s.N; x = np.atleast_2d(x)
        if x.shape[0] == 1: x = np.vstack([x * np.cos((pan + 1) * np.pi / 4), x * np.sin((pan + 1) * np.pi / 4)]) * 1.2
        P = s.piste(nom); k = 0
        while k < x.shape[1]:
            m = min(s.N - i, x.shape[1] - k); P[:, i:i + m] += x[:, k:k + m] * v; k += m; i = 0
    def boucle(s, x, h): return np.fft.irfft(np.fft.rfft(x, axis=-1) * np.fft.rfft(plier(h, s.N), axis=-1), s.N, axis=-1)
    def reverb(s, x, l=1.6, clair=5000, avant=.02):
        n = int(l * 2.2 * SR); g = np.random.default_rng(5); h = g.standard_normal((2, n)) * np.exp(-np.arange(n) / SR * 6.9 / l / 1.1)
        h = haut(bas(h, clair), 250); h = np.pad(h, ((0, 0), (int(avant * SR), 0))); return s.boucle(x, h / np.sqrt((h ** 2).sum(1, keepdims=True)))
    def porte(s, x, l=.23):
        n = int(l * SR); g = np.random.default_rng(6); h = bande(g.standard_normal((2, n)), 400, 7000) * (1 - .3 * np.arange(n) / n); h[:, -300:] *= np.linspace(1, 0, 300); return s.boucle(x, h / np.sqrt((h ** 2).sum(1, keepdims=True)))
    def echo(s, x, pas=3, retour=.42, clair=3500):
        d = int(pas * s.d * SR); y = np.zeros_like(x); z = bas(haut(x, 300), clair); g = 1.
        for k in range(1, 7): g *= retour; z = z[::-1]; y += np.roll(z, k * d, axis=1) * g / retour
        return y
    def pompe(s, x, prof=.7, l=.22):
        """La basse et les nappes s'effacent à chaque coup de grosse caisse."""
        e = np.ones(s.N); n = int(l * 1.6 * SR); c = 1 - prof * np.exp(-(np.arange(n) / SR / l) ** 2 * 3.2); c[:60] = np.linspace(1, c[60], 60)
        for k in s.kicks:
            i = np.arange(n) + int(round(k * s.d * SR)); e[i % s.N] = np.minimum(e[i % s.N], c)
        return x * e
def plier(h, N):
    m = -(-h.shape[1] // N) * N; return np.pad(h, ((0, 0), (0, m - h.shape[1]))).reshape(2, -1, N).sum(1)

# ---------- Batterie ----------
def kick(l=.34, f0=190, f1=47, force=2.2):
    n = int(l * SR); t = np.arange(n) / SR; x = np.sin(2 * np.pi * np.cumsum(f1 + (f0 - f1) * np.exp(-t * 34)) / SR) * np.exp(-t * 8.5)
    x = np.tanh(x * force) / np.tanh(force); x[:350] += haut(rng.standard_normal(350), 2500) * np.linspace(.5, 0, 350); return x * env(n, .0008, 9)
def sub(m, l, glisse=None, sale=2.4, chute=.9):
    """Basse 808 : une grosse caisse tenue et accordée, saturée pour s'entendre aussi sur un téléphone."""
    n = int((l + .06) * SR); t = np.arange(n) / SR; f = np.full(n, hz(m))
    if glisse: k0, m1 = glisse; u = np.clip((t - k0 * l) / .07, 0, 1); f = f * 2 ** ((m1 - m) / 12 * u)
    f = f * (1 + 2.2 * np.exp(-t * 60)); x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / chute)
    y = np.tanh(x * sale + .18) ; y = y * .8 + .95 * bande(np.tanh(x * 8), 170, 1600); return bas(y - y.mean(), 3200) * env(n, .002, 9, 1, .02, l)
def caisse(genre='trap'):
    n = int(.42 * SR); t = np.arange(n) / SR; b = rng.standard_normal(n)
    corps = np.sin(2 * np.pi * np.cumsum(190 + 140 * np.exp(-t * 60)) / SR) * np.exp(-t * 20)
    if genre == 'neon': return np.tanh(1.5 * (corps * .9 + haut(b, 1100) * np.exp(-t * 15) * .55)) * env(n, .001, 9)
    if genre == 'rap': return np.tanh(1.8 * (corps * .8 + bande(b, 700, 8000) * np.exp(-t * 21) * .8)) * env(n, .001, 9)
    return np.tanh(1.7 * (corps * .75 + haut(b, 1600) * np.exp(-t * 24) * .62)) * env(n, .001, 9)
def clap():
    n = int(.36 * SR); t = np.arange(n) / SR; e = np.exp(-t * 17) * .75
    for d in (0, .011, .023): e += np.where(t >= d, np.exp(-(t - d) * 190), 0)
    return np.vstack([bande(rng.standard_normal(n), 900, 7500) * e * .6 for _ in 'gd'])
METAL = [263, 400, 421, 474, 587, 845]
def charley(l=.045, ouvert=False):
    n = int((.32 if ouvert else .11) * SR); x = sum(osc(f * 1.7, n, 'carre', rng.random()) for f in METAL) / 4 + rng.standard_normal(n) * .5; return haut(x, 7200, 4) * env(n, .0006, .11 if ouvert else l) * .8
def cloche_vache(m):      # cloche du phonk
    n = int(.32 * SR); f = hz(m); x = osc(f, n, 'carre') + osc(f * 1.483, n, 'carre') * .75; return np.tanh(bande(x, 500, 5200) * 1.6) * (env(n, .001, .035) * .6 + env(n, .001, .13) * .6)
def cymbale(l=2.2):
    n = int(l * SR); return np.vstack([haut(rng.standard_normal(n) * .7 + sum(osc(f * 2.3, n, 'carre', rng.random()) for f in METAL) * .12, 4200) for _ in 'gd']) * env(n, .001, l / 4)
def montee(l):
    n = int(l * SR); u = np.arange(n) / n; x = rng.standard_normal((2, n)); return (balaye(x, u, 500, 9000) * u ** 2.2) * np.minimum(1, (n - np.arange(n)) / 300)
def impact(l=1.8):
    n = int(l * SR); t = np.arange(n) / SR; return np.tanh(2 * np.sin(2 * np.pi * np.cumsum(34 + 90 * np.exp(-t * 9)) / SR) * np.exp(-t * 2.4)) * env(n, .001, 9)

# ---------- Synthés ----------
def supersaw(m, l, f0=700, f1=6000, a=.006, d=.5, s=.55, r=.12, voix=7, det=.13):
    n = int((l + r * 5) * SR); y = np.zeros((2, n))
    for i in range(voix):
        u = (i / (voix - 1) * 2 - 1) if voix > 1 else 0; x = osc(hz(m + u * det), n, 'scie', rng.random()); p = (u * .85 + 1) * np.pi / 4; y[0] += x * np.cos(p); y[1] += x * np.sin(p)
    e = env(n, a, d, s, r, l); return balaye(y, e, f0, f1) * e / voix ** .5
def pluck(m, l=.3, onde='scie', f1=5200, d=.13):
    n = int((l + .25) * SR); x = osc(hz(m), n, onde) + osc(hz(m + .07), n, onde, .3); e = env(n, .002, d); return balaye(x, e, 350, f1) * env(n, .002, d * 1.7) * .6
def basse(m, l, f1=1900, onde='scie', d=.12):
    n = int((l + .05) * SR); x = osc(hz(m), n, onde) * .6 + osc(hz(m) * 1.004, n, onde, .4) * .5 + osc(hz(m - 12 if m > 40 else m), n, 'sin') * .7; e = env(n, .003, d, .25); return np.tanh(balaye(x, e, 180, f1) * 1.5) * env(n, .003, .4, .5, .015, l) * .8
def meneur(notes, S, f1=5200, onde='scie', glisse=.035, vib=.18, r=.12):
    """Mélodie liée : une seule voix qui glisse d'une note à l'autre. notes = [(pas, durée, note)], S = morceau."""
    p0 = notes[0][0]; n = int(((notes[-1][0] + notes[-1][1] - p0) * S.d + r * 5) * SR); cible = np.zeros(n); amp = np.zeros(n); t = np.arange(n) / SR
    for p, l, m in notes:
        i = int((p - p0) * S.d * SR); cible[i:] = m; j = int((p - p0 + l) * S.d * SR); q = np.arange(j - i) / SR; amp[i:j] = np.minimum(1, q / .008) * (.72 + .28 * np.exp(-q * 7))
    a = np.exp(-1 / (glisse * SR)); from_ = notes[0][2]; from scipy.signal import lfilter; m_ = lfilter([1 - a], [1, -a], cible, zi=[from_ * a])[0]; g = np.exp(-1 / (.012 * SR)); amp = lfilter([1 - g], [1, -g], amp)
    m_ = m_ + vib * np.sin(2 * np.pi * 5.4 * t) * np.minimum(1, amp * 1.2); y = np.vstack([osc(hz(m_ - .06), n, onde) + osc(hz(m_ + .05), n, onde, .5) * .7, osc(hz(m_ + .07), n, onde, .2) + osc(hz(m_ - .04), n, onde, .7) * .7]); return bas(y, f1) * amp * .5
def cloche(m, l=.9):
    n = int(l * SR); t = np.arange(n) / SR; f = hz(m); mod = np.sin(2 * np.pi * f * 3.01 * t) * 2.4 * np.exp(-t * 9); x = np.sin(2 * np.pi * f * t + mod) * np.exp(-t * 4.2) + .35 * np.sin(2 * np.pi * f * 2 * t + mod * .5) * np.exp(-t * 7); return x * env(n, .002, 9) * .7
def piano_e(m, l=.8):
    n = int((l + .2) * SR); t = np.arange(n) / SR; f = hz(m); x = np.sin(2 * np.pi * f * t + (1.3 * np.exp(-t * 5) + .25) * np.sin(2 * np.pi * f * t)) + .22 * np.sin(2 * np.pi * f * 7 * t) * np.exp(-t * 22); return np.tanh(x * np.exp(-t * 2.3) * 1.2) * env(n, .003, 9, 1, .05, l) * .6
def nappe(ms, l, f0=500, f1=1800):
    n = int((l + .5) * SR); y = np.zeros((2, n)); t = np.arange(n) / SR
    for m in ms:
        for u in (-.09, -.03, .04, .1): p = (u * 7 + 1) * np.pi / 4; x = osc(hz(m + u), n, 'scie', rng.random()); y += np.vstack([x * np.cos(p), x * np.sin(p)])
    return balaye(y, .5 - .5 * np.cos(np.pi * 2 * t / t[-1]), f0, f1) * env(n, .12, 9, 1, .12, l) / (4 * len(ms)) ** .5

def mixer(S, niveaux, crete=1.35):
    """niveaux = {piste: (volume, réverbération, écho, pompe)}"""
    seche = np.zeros((2, S.N)); rv = np.zeros((2, S.N))
    for nom, (v, r, e, p) in niveaux.items():
        if nom not in S.p: continue
        x = S.p[nom] * v
        if p: x = S.pompe(x, p)
        seche += x
        if e: y = S.echo(x) * e; seche += y; rv += y * .3
        if r: rv += x * r
        if BAVARD: print(f'{nom:8} moyenne {20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9):6.1f}  crête {20 * np.log10(np.abs(x).max() + 1e-9):6.1f}  médium {20 * np.log10(np.sqrt((bande(x, 500, 6000) ** 2).mean()) + 1e-9):6.1f}')
    y = haut(seche + S.reverb(rv), 28); y = y - .22 * bas(y, 110) + .55 * bande(y, 700, 7500, 1); return maitre(y, crete)
def maitre(y, pousse=1.35):
    k = np.quantile(np.abs(y), .995); y = y / k * pousse * .62; return np.tanh(y * 1.15) / np.tanh(1.15 * 1.6) * .92

def rouler(S, nom, pas, n, div, v, son=None):
    for i in range(n): S.pose(nom, pas + i * div, son if son is not None else charley(.03), v * (.55 + .45 * (i + 1) / n), (i % 2 - .5) * .5)

# ---------- Morceaux ----------
LAm = [(57, [57, 60, 64, 71], 33), (53, [57, 60, 65, 67], 29), (48, [55, 60, 64, 67], 36), (55, [55, 59, 62, 67], 31)]
ACC_NEON = [(33, [57, 60, 64, 67]), (29, [57, 60, 65, 69]), (36, [55, 60, 64, 67]), (31, [55, 59, 62, 67])]
HOOK_NEON = [[(0, 3, 76), (3, 3, 74), (6, 4, 72), (10, 2, 74), (12, 4, 76)], [(0, 6, 77), (6, 2, 76), (8, 4, 72), (12, 4, 69)], [(0, 3, 76), (3, 3, 79), (6, 6, 76), (12, 2, 74), (14, 2, 72)], [(0, 6, 74), (6, 2, 72), (8, 2, 71), (10, 6, 74)],
             [(0, 3, 81), (3, 3, 79), (6, 4, 76), (10, 2, 74), (12, 4, 72)], [(0, 6, 77), (6, 2, 79), (8, 8, 81)], [(0, 4, 79), (4, 4, 76), (8, 4, 74), (12, 4, 72)], [(0, 8, 74), (8, 4, 71), (12, 4, 67)]]
def neon():
    """Synthwave de nuit à batterie trap : le thème du jeu."""
    S = Morceau(104, 24); K, C, H, O = kick(), caisse('neon'), None, charley(ouvert=True)
    for b in range(24):
        r, A = ACC_NEON[b % 4]; p = b * 16; fort = b >= 8; calme = 16 <= b < 20
        for i in range(16):
            if not (calme and i % 4): S.pose('basse', p + i, basse(r + (12 if i % 4 == 2 else 0), S.d * .85, 1300 if not fort else 2300), 1 if i % 4 else .85)
        for i in ([0, 8] if calme else [0, 6, 10] if b % 2 == 0 else [0, 7, 10, 14] if fort else [0, 8, 10]): S.pose('kick', p + i, K); S.kicks.append(p + i)
        if not calme or b == 19:
            for i in (4, 12): S.pose('caisse', p + i, C)
        for i in range(0, 16, 1 if fort and not calme else 2): S.pose('hat', p + i, charley(.035), .9 if i % 4 == 2 else .5, .25)
        if b % 2: rouler(S, 'hat', p + 14, 6, 1 / 3, .8)
        elif fort: rouler(S, 'hat', p + 6, 4, .5, .6)
        if fort: S.pose('hat', p + 10, O, .5, -.3)
        for i in range(16): S.pose('arp', p + i, pluck([A[0], A[2], A[3], A[1] + 12, A[3], A[2], A[0] + 12, A[2]][i % 8] + (12 if not fort else 0), .16, 'pouls', 2600 + 2200 * np.sin(np.pi * b / 8) ** 2), .8, .5 if i % 2 else -.5)
        S.pose('nappe', p, nappe([m for m in A], 16 * S.d, 600, 2600))
        if fort and not calme:
            for i, l in ((0, 3), (3, 3), (6, 2), (10, 3), (14, 2)):
                for m in A: S.pose('saw', p + i, supersaw(m + 12, l * S.d * .8, 900, 5200, r=.06), .5)
        if fort: S.pose('lead', p, meneur(HOOK_NEON[b % 8], S, 4200 if not calme else 1800))
    for b in (8, 20): S.pose('fx', b * 16, cymbale()); S.pose('fx', b * 16, impact(), .8); S.pose('fx', b * 16 - 16, montee(16 * S.d), .5)
    for i, m in enumerate((0, 1, 2, 3, 4, 5)): S.pose('caisse', 7 * 16 + 10 + i, caisse('neon'), .4 + .1 * i)
    S.p['caisse'] = S.p['caisse'] + S.porte(S.p['caisse']) * .55
    return mixer(S, dict(kick=(.84, 0, 0, 0), caisse=(.62, .10, 0, 0), hat=(.30, .05, 0, 0), basse=(.62, 0, 0, .6), arp=(.27, .2, .45, .35), nappe=(.20, .2, 0, .7), saw=(.30, .25, 0, .6), lead=(.46, .28, .35, .2), fx=(.32, .3, 0, 0)))

def trap():
    """Trap sombre : 808 qui glisse, cloches, charleys en rafales."""
    S = Morceau(142, 24); K = kick(.22, 210, 52, 2.6); C = caisse(); L = clap(); O = charley(ouvert=True)
    A = [(29, [77, 80, 84]), (29, [77, 80, 84]), (25, [77, 80, 85]), (24, [76, 79, 84])]
    M = [[(0, 84), (3, 80), (6, 77), (8, 79), (11, 80), (14, 77)], [(0, 84), (3, 80), (6, 77), (8, 87), (11, 84), (14, 80)], [(0, 85), (3, 80), (6, 77), (8, 85), (11, 84), (14, 80)], [(0, 84), (3, 79), (6, 76), (8, 79), (11, 82), (14, 79)]]
    B8 = [[(0, 5), (6, 3), (10, 5)], [(0, 3), (3, 6), (11, 5)], [(0, 6), (7, 3), (10, 6)], [(0, 5), (6, 4), (10, 2), (12, 2), (14, 2)]]
    for b in range(24):
        r, a = A[b % 4]; p = b * 16; fort = b >= 4; pause = b in (12, 13)
        for i, m in M[b % 4]: S.pose('cloche', p + i, cloche(m, .8), .9 if i % 8 == 0 else .7, -.35 if i % 4 else .35); S.pose('cloche', p + i, cloche(m - 12, .8), .35)
        if b >= 8 and not pause:
            for i, l in ((0, 7), (8, 7)):
                for m in a: S.pose('saw', p + i, supersaw(m - 12, l * S.d, 350, 2600 if b < 16 else 4200, .03, .8, .6), .5)
        if b >= 16: S.pose('lead', p, meneur([(0, 6, a[2]), (6, 2, a[1]), (8, 5, a[2] + (3 if b % 4 == 1 else 0)), (13, 3, a[1])], S, 3600, 'carre'))
        if fort and not pause:
            for k, (i, l) in enumerate(B8[b % 4]):
                g = (.55, r + 12) if b % 4 == 1 and k == 2 else (.6, r + 7) if b % 4 == 2 and k == 2 else None; S.pose('808', p + i, sub(r, l * S.d * .97, g)); S.pose('kick', p + i, K); S.kicks.append(p + i)
        if fort:
            S.pose('caisse', p + 8, C); S.pose('caisse', p + 8, L, .8)
            if b % 4 == 3: S.pose('caisse', p + 14, C, .45); S.pose('caisse', p + 15, C, .6)
        if b >= 2:
            for i in range(0, 16, 2): S.pose('hat', p + i, charley(.035), .85 if i % 4 == 0 else .6, .15)
            if b % 2: rouler(S, 'hat', p + 12, 8, .5, .8)
            else: rouler(S, 'hat', p + 6, 6, 1 / 3, .75)
            if b % 4 == 2: rouler(S, 'hat', p + 10, 12, 1 / 6 * 2, .7)
            if fort and b % 2 == 0: S.pose('hat', p + 14, O, .6, -.3)
        S.pose('nappe', p, nappe([a[0] - 12, a[1] - 12, a[2] - 24], 16 * S.d, 300, 1100))
    for b in (4, 14): S.pose('fx', b * 16, cymbale(), .8); S.pose('fx', b * 16, impact()); S.pose('fx', b * 16 - 16, montee(16 * S.d), .55)
    return mixer(S, {'kick': (.82, 0, 0, 0), '808': (.72, 0, 0, .35), 'caisse': (.62, .12, 0, 0), 'hat': (.31, .04, 0, 0), 'cloche': (.36, .3, .3, .2), 'saw': (.29, .3, 0, .4), 'lead': (.34, .3, .3, .2), 'nappe': (.22, .2, 0, .5), 'fx': (.32, .3, 0, 0)}, 1.45)

def course():
    """Synthwave rapide : autoroute, néons, basse en doubles croches."""
    S = Morceau(122, 24); K = kick(.26, 200, 50); C = caisse('neon'); O = charley(ouvert=True)
    A = [(38, [62, 65, 69]), (34, [62, 65, 70]), (41, [60, 65, 69]), (36, [60, 64, 67])]
    H = [[(0, 4, 81), (4, 2, 79), (6, 4, 77), (10, 2, 76), (12, 4, 77)], [(0, 6, 74), (6, 2, 77), (8, 8, 82)], [(0, 4, 81), (4, 2, 84), (6, 6, 81), (12, 4, 77)], [(0, 6, 79), (6, 2, 77), (8, 4, 76), (12, 4, 72)],
         [(0, 4, 81), (4, 2, 79), (6, 4, 77), (10, 2, 79), (12, 4, 81)], [(0, 6, 82), (6, 2, 81), (8, 4, 79), (12, 4, 77)], [(0, 4, 84), (4, 4, 81), (8, 4, 77), (12, 4, 81)], [(0, 10, 79), (10, 3, 76), (13, 3, 79)]]
    for b in range(24):
        r, a = A[b % 4]; p = b * 16; fort = b >= 8; pause = b in (16, 17, 18, 19)
        for i in range(16): S.pose('basse', p + i, basse(r + (12 if i % 4 == 3 or i % 8 == 6 else 0), S.d * .8, 1500 + 1300 * fort), .75 if i % 4 == 0 else 1)
        if not pause:
            for i in range(0, 16, 4): S.pose('kick', p + i, K); S.kicks.append(p + i)
            for i in range(16): S.pose('hat', p + i, charley(.03), .8 if i % 4 == 2 else .35, .25)
            for i in (2, 6, 10, 14): S.pose('hat', p + i, O, .4, -.2)
        if b >= 2:
            for i in (4, 12): S.pose('caisse', p + i, C)
        if b % 4 == 3: [S.pose('caisse', p + 12 + k, C, .4 + .15 * k) for k in (1, 2, 3)]
        for i in range(16): S.pose('arp', p + i, pluck((a + [a[0] + 12, a[1] + 12, a[2] + 12, a[1] + 12, a[0] + 12])[i % 8] + 12, .12, 'scie', 3000 + 1800 * pause), .7, -.6 if i % 2 else .6)
        S.pose('nappe', p, nappe(a, 16 * S.d, 700, 2600))
        if fort:
            for i, l in ((0, 6), (6, 6), (12, 4)):
                for m in a: S.pose('saw', p + i, supersaw(m, l * S.d * .9, 900, 5000, r=.08), .5)
            S.pose('lead', p, meneur(H[b % 8], S, 4600 if not pause else 2200))
    for b in (8, 20): S.pose('fx', b * 16, cymbale()); S.pose('fx', b * 16, impact(), .7); S.pose('fx', b * 16 - 16, montee(16 * S.d), .5)
    S.p['caisse'] = S.p['caisse'] + S.porte(S.p['caisse']) * .6
    return mixer(S, dict(kick=(.84, 0, 0, 0), caisse=(.56, .1, 0, 0), hat=(.30, .04, 0, 0), basse=(.58, 0, 0, .65), arp=(.29, .2, .4, .4), nappe=(.20, .2, 0, .75), saw=(.30, .25, 0, .65), lead=(.42, .28, .32, .2), fx=(.32, .3, 0, 0)))

def rap():
    """Rap de nuit, balancé : piano électrique, basse ronde, sifflet de synthé."""
    S = Morceau(93, 20, .16); K = kick(.26, 170, 52, 2.8); C = caisse('rap'); L = clap(); O = charley(ouvert=True)
    A = [(28, [59, 62, 66, 67]), (33, [60, 64, 67, 71]), (36, [59, 64, 67, 71]), (35, [57, 63, 66, 71])]
    H = [[(0, 3, 88), (3, 1, 86), (4, 4, 83), (10, 2, 86), (12, 4, 88)], [(0, 6, 84), (6, 2, 83), (8, 6, 81)], [(0, 3, 88), (3, 1, 90), (4, 4, 91), (10, 2, 90), (12, 4, 86)], [(0, 6, 87), (6, 2, 83), (8, 7, 83)]]
    for b in range(20):
        r, a = A[b % 4]; p = b * 16; fort = b >= 4; pause = b in (12, 13)
        for i, l in ((0, 5), (7, 2), (10, 4)):
            for k, m in enumerate(a): S.pose('piano', p + i, piano_e(m, l * S.d), .8, (k - 1.5) * .35)
        if not pause:
            for i in ([0, 3, 10] if b % 2 == 0 else [0, 7, 10, 11]): S.pose('kick', p + i, K); S.kicks.append(p + i)
            for i in (4, 12): S.pose('caisse', p + i, C); S.pose('caisse', p + i, L, .6)
            if b % 4 == 3: S.pose('caisse', p + 15, C, .5)
        for i in range(0, 16, 2): S.pose('hat', p + i, charley(.04), .9 if i % 4 == 2 else .6, .2)
        for i in (3, 7, 11): S.pose('hat', p + i, charley(.025), .4, .2)
        if b % 2: rouler(S, 'hat', p + 14, 4, .5, .7); S.pose('hat', p + 6, O, .45, -.3)
        for i, l, q in ((0, 3, 0), (3, 2, 0), (6, 1, 12), (7, 3, 0), (10, 3, 7 if b % 4 != 3 else 0), (13, 1, 10), (14, 2, 12)): S.pose('basse', p + i, basse(r + q, l * S.d * .9, 1500, 'carre', .16))
        if fort and not pause: S.pose('808', p, sub(r + (12 if r < 30 else 0), 6 * S.d, None, 2, .5))
        for i in range(16): S.pose('arp', p + i, pluck(a[(i * 3) % 4] + 12, .1, 'pouls', 2200), .5 if i % 4 else .8, .6 if i % 2 else -.6)
        if b >= 8 and not pause or b in (5, 7): S.pose('lead', p, meneur(H[b % 4], S, 5200, 'scie', .05, .22))
        if b >= 12: S.pose('nappe', p, nappe([m - 12 for m in a], 16 * S.d, 500, 2200))
    for b in (4, 14): S.pose('fx', b * 16, cymbale(), .8); S.pose('fx', b * 16 - 8, montee(8 * S.d), .45)
    return mixer(S, {'kick': (.84, 0, 0, 0), 'caisse': (.80, .1, 0, 0), 'hat': (.36, .04, 0, 0), 'basse': (.46, 0, 0, .45), '808': (.34, 0, 0, .3), 'piano': (.27, .2, .12, .35), 'arp': (.16, .2, .4, .3), 'lead': (.32, .25, .35, .15), 'nappe': (.30, .2, 0, .5), 'fx': (.30, .3, 0, 0)}, 1.3)

def _poursuite(couche):
    """Trois couches de même longueur, jouées ensemble : 1 caché, 2 repéré, 3 trois étoiles et plus."""
    S = Morceau(152, 16); K = kick(.24, 220, 50, 3); C = caisse(); L = clap(); O = charley(ouvert=True); R = [28, 28, 31, 29]
    V = [[(0, 76), (3, 76), (6, 79), (8, 76), (11, 74), (14, 71)], [(0, 76), (3, 76), (6, 79), (8, 81), (11, 79), (14, 76)], [(0, 79), (3, 79), (6, 83), (8, 79), (11, 78), (14, 74)], [(0, 77), (3, 77), (6, 81), (8, 77), (11, 76), (14, 72)]]
    for b in range(16):
        r = R[b % 4]; p = b * 16
        for i in ([0, 3, 6, 10, 12] if b % 2 == 0 else [0, 3, 6, 9, 12, 14]): S.kicks.append(p + i)
        if couche == 1:
            for i in range(16): S.pose('basse', p + i, basse(r + 12 + (12 if i in (6, 14) else 1 if i == 11 else 0), S.d * .7, 900 + 1300 * (.5 - .5 * np.cos(np.pi * b / 8))), 1 if i % 4 == 0 else .7)
            for i in range(0, 16, 4): S.pose('tic', p + i + 2, charley(.03), .8)
            for i in (0, 2): S.pose('coeur', p + i, kick(.3, 90, 42, 1.4), .9 if i == 0 else .6)
            S.pose('nappe', p, nappe([r + 24, r + 31, r + 36], 16 * S.d, 300, 1300))
        if couche == 2:
            for k, i in enumerate([0, 3, 6, 10, 12] if b % 2 == 0 else [0, 3, 6, 9, 12, 14]): S.pose('kick', p + i, K)
            for i in (4, 12): S.pose('caisse', p + i, C); S.pose('caisse', p + i, L, .7)
            for i, l in ((0, 6), (6, 4), (10, 6)): S.pose('808', p + i, sub(r, l * S.d * .95, (.6, r + 12) if i == 10 and b % 4 == 3 else None, 3.2))
            for i in range(16): S.pose('hat', p + i, charley(.03), .9 if i % 4 == 2 else .45, .2)
            rouler(S, 'hat', p + (12 if b % 2 else 6), 8 if b % 2 else 6, .5 if b % 2 else 1 / 3, .8); S.pose('hat', p + 10, O, .5, -.3)
            if b % 4 == 3: [S.pose('caisse', p + 13 + k, C, .5 + .15 * k) for k in range(3)]
            if b % 8 == 0: S.pose('fx', p, cymbale(), .8)
        if couche == 3:
            for i, m in V[b % 4]: S.pose('vache', p + i, cloche_vache(m), 1, .15); S.pose('vache', p + i, cloche_vache(m - 12), .5, -.15)
            for i, l in ((0, 2), (3, 2), (6, 5), (12, 3)):
                for q in (24, 31, 36, 39 if r == 28 else 40): S.pose('saw', p + i, supersaw(r + q, l * S.d * .8, 700, 5200, r=.05, d=.25), .5)
            for i in range(16): S.pose('arp', p + i, pluck(r + 48 + [0, 7, 12, 15 if r == 28 else 16][i % 4], .09, 'carre', 4200), .7, .7 if i % 2 else -.7)
            if b >= 8: S.pose('lead', p, meneur([(0, 6, r + 60), (6, 2, r + 63 - (r != 28) * -1), (8, 5, r + 67), (13, 3, r + 60)], S, 4200, glisse=.06))
            if b == 15: S.pose('fx', p, montee(16 * S.d), .6)
    return mixer(S, {'basse': (.62, 0, 0, .4), 'tic': (.3, .1, .2, 0), 'coeur': (.8, 0, 0, 0), 'nappe': (.34, .2, 0, .5), 'kick': (.84, 0, 0, 0), 'caisse': (.95, .12, 0, 0), '808': (.56, 0, 0, .4), 'hat': (.32, .03, 0, 0), 'fx': (.32, .3, 0, 0), 'vache': (.5, .15, .18, .2), 'saw': (.36, .2, 0, .5), 'arp': (.2, .15, .3, .3), 'lead': (.3, .25, .3, .3)}, 1.4)
def poursuite1(): return _poursuite(1)
def poursuite2(): return _poursuite(2)
def poursuite3(): return _poursuite(3)

def alerte():
    """Repéré : choc, cuivres graves et charge."""
    S = Morceau(152, 2); S.pose('fx', 0, impact(1.4)); S.pose('fx', 0, cymbale(1.6), .7)
    for m in (28, 40, 41, 47, 52): S.pose('saw', 0, supersaw(m, .55, 300, 4200, .004, .35, .35, .18, 7, .2), .8)
    for i in range(6): S.pose('hat', 4 + i, caisse(), .3 + .1 * i)
    return mixer(S, {'fx': (.6, .2, 0, 0), 'saw': (.6, .3, 0, 0), 'hat': (.4, .1, 0, 0)})
def semee():
    """Semée : grand accord qui s'ouvre et arpège qui retombe."""
    S = Morceau(104, 3); S.pose('fx', 0, impact(1.2), .6); S.pose('fx', 0, cymbale(1.8), .6)
    for m in (43, 55, 62, 66, 69, 74): S.pose('saw', 0, supersaw(m, 1.5, 500, 5200, .02, 1.2, .5, .4), .6)
    for i, m in enumerate((86, 81, 78, 74, 81, 78, 74, 69, 74)): S.pose('arp', i * 2, cloche(m, 1.1), .9 - .07 * i, .5 if i % 2 else -.5)
    return mixer(S, {'fx': (.5, .2, 0, 0), 'saw': (.5, .35, 0, 0), 'arp': (.5, .3, .3, 0)})

MARGE = .2      # secondes ajoutées avant et après : la boucle tombe au milieu, sans trou
if __name__ == '__main__':
    MORCEAUX = {f.__name__: f for f in (neon, trap, course, rap, poursuite1, poursuite2, poursuite3, alerte, semee)}
    for nom in [a for a in sys.argv[2:] if a != '-v'] or MORCEAUX:
        y = MORCEAUX[nom](); print(nom, f'{y.shape[1] / SR:.5f} s'); m = int(MARGE * SR)
        if nom in ('alerte', 'semee'): f = int(.4 * SR); y[:, -f:] *= np.linspace(1, 0, f) ** 2
        else: y = np.hstack([y[:, -m:], y, y[:, :m]])
        w = wave.open(f'{sys.argv[1]}/{nom}.wav', 'wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((np.clip(y, -1, 1).T * 32767).astype('<i2').tobytes()); w.close()
