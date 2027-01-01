"""Halos des lumières, contraste, puis images prêtes pour le jeu.
usage : python finir.py <dossier des rendus> <dossier textures>"""
import sys
import numpy as np
from PIL import Image, ImageFilter
src, dst = sys.argv[1:3]
for s, l in (('paysage', 2200), ('portrait', 1080)):
    for h in ('soir', 'nuit'):
        try: i = Image.open(f'{src}/fin-{s}-{h}.png').convert('RGB')
        except FileNotFoundError: print('absent', s, h); continue
        a = np.asarray(i, 'f') / 255; u = i.width / 1000 * (1 if s == 'paysage' else 2)
        v = np.clip((a.max(2, keepdims=True) - .72) / .28, 0, 1) * a; v = Image.fromarray((v * 255).astype('u1')); g = 0
        for r, k in ((2, .30), (7, .30), (24, .34)): g = g + k * np.asarray(v.filter(ImageFilter.GaussianBlur(r * u)), 'f') / 255
        g *= 1.15 if h == 'nuit' else .35
        a = 1 - (1 - a) * (1 - np.clip(g, 0, 1)); c = .22 if h == 'soir' else .10; a = a * (1 - c) + c * (a * a * (3 - 2 * a))
        m = a.mean(2, keepdims=True); a = m + (a - m) * 1.10
        a += np.random.default_rng(1).normal(0, .004, a.shape[:2] + (1,))
        o = Image.fromarray((np.clip(a, 0, 1) * 255).round().astype('u1')).resize((l, round(l * i.height / i.width)), Image.LANCZOS)
        n = f'{dst}/accueil-{s}-{h}.webp'; o.save(n, quality=80, method=6); import os; print(n, o.size, os.path.getsize(n) // 1000, 'ko')
