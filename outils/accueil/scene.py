"""Image d'accueil du jeu, calculée avec Blender (module Python bpy 5.3).
usage : python scene.py <paysage|portrait> <soir|nuit> <largeur> <échantillons> <sortie.png> <CarConcept.glb>
La voiture est Car Concept (Khronos Group, CC BY 4.0), repeinte ; tout le reste est construit ici."""
import bpy, sys, math, random
import numpy as np
from mathutils import Vector, Matrix
sens, heure, larg, ech, sortie, glb = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
NUIT = heure == 'nuit'; PORT = sens == 'portrait'; pi = math.pi
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene; random.seed(7); R = np.random.default_rng(7)
MER = -90.
def lin(h):
    c = [int(h[i:i+2], 16) / 255 for i in (1, 3, 5)]
    return tuple(x / 12.92 if x < .04045 else ((x + .055) / 1.055) ** 2.4 for x in c) + (1,)

# ---------- petites fonctions pour les matières ----------
class N:
    def __init__(s, t): s.t = t; s.n = t.nodes; s.l = t.links
    def a(s, k, **p):
        e = s.n.new(k)
        for a, v in p.items(): setattr(e, a, v)
        return e
    def lie(s, a, b):
        if hasattr(a, 'outputs'): a = a.outputs[0]
        if isinstance(a, (int, float, tuple)): b.default_value = a
        else: s.l.new(a, b)
    def m(s, op, *v, borne=False):
        e = s.a('ShaderNodeMath', operation=op, use_clamp=borne)
        for i, x in enumerate(v): s.lie(x, e.inputs[i])
        return e.outputs[0]
    def mel(s, f, a, b):
        e = s.a('ShaderNodeMix', data_type='RGBA'); s.lie(f, e.inputs[0]); s.lie(a, e.inputs[6]); s.lie(b, e.inputs[7]); return e.outputs[2]
    def bruit(s, v, ech, d=4., r=.55):
        e = s.a('ShaderNodeTexNoise'); s.lie(v, e.inputs['Vector']); e.inputs['Scale'].default_value = ech; e.inputs['Detail'].default_value = d; e.inputs['Roughness'].default_value = r; return e.outputs[0]
    def pas(s, x, a, b):
        e = s.a('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP'); s.lie(x, e.inputs[0]); e.inputs[1].default_value = a; e.inputs[2].default_value = b; return e.outputs[0]
BRUME = lin('#3a3560') if NUIT else lin('#f09a86')
def matiere(nom, faire, brume=0):
    """faire(n, principled) règle la matière ; brume = distance (m) à laquelle l'air la couvre."""
    m = bpy.data.materials.new(nom); m.use_nodes = True; n = N(m.node_tree)
    p = m.node_tree.nodes['Principled BSDF']; faire(n, p)
    if brume:
        o = m.node_tree.nodes['Material Output']; cd = n.a('ShaderNodeCameraData'); f = n.m('SUBTRACT', 1., n.m('EXPONENT', n.m('DIVIDE', cd.outputs['View Distance'], -float(brume))))
        e = n.a('ShaderNodeEmission'); e.inputs[0].default_value = BRUME; e.inputs[1].default_value = .30 if NUIT else 1.
        x = n.a('ShaderNodeMixShader'); n.lie(f, x.inputs[0]); n.lie(p, x.inputs[1]); n.lie(e, x.inputs[2]); n.lie(x, o.inputs[0])
    return m
def uni(nom, c, r=.6, met=0., em=0., brume=0):
    def f(n, p):
        p.inputs['Base Color'].default_value = lin(c); p.inputs['Roughness'].default_value = r; p.inputs['Metallic'].default_value = met
        if em: p.inputs['Emission Color'].default_value = lin(c); p.inputs['Emission Strength'].default_value = em
    return matiere(nom, f, brume)
def maille(nom, V, F, mat, uv=None, lisse=False):
    me = bpy.data.meshes.new(nom); me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(map(int, f)) for f in F]); me.update()
    if uv is not None: me.uv_layers.new(name='uv').data.foreach_set('uv', np.asarray(uv, 'f').ravel())
    if lisse: me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    o = bpy.data.objects.new(nom, me); S.collection.objects.link(o); me.materials.append(mat); return o
def boites(nom, L, mat):
    """L : (cx, cy, z0, demi x, demi y, hauteur, angle). UV en mètres, décalés par bâtiment."""
    V, F, U = [], [], []
    for cx, cy, z0, a, b, h, t in L:
        k = len(V); c, s = math.cos(t), math.sin(t); d = R.integers(0, 400) * 3.
        for z in (z0, z0 + h):
            for x, y in ((-a, -b), (a, -b), (a, b), (-a, b)): V.append((cx + x * c - y * s, cy + x * s + y * c, z))
        for i in range(4):
            j = (i + 1) % 4; w = 2 * (a if i % 2 == 0 else b); F.append((k + i, k + j, k + 4 + j, k + 4 + i)); u = d + i * 60; U += [(u, 0), (u + w, 0), (u + w, h), (u, h)]
        F.append((k + 4, k + 5, k + 6, k + 7)); U += [(0, -9)] * 4
    return maille(nom, V, F, mat, U)
def ruban(P, larg, z, mat, nom='ruban'):
    P = np.asarray(P, float); T = np.gradient(P[:, :2], axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; G = np.stack([-T[:, 1], T[:, 0]], 1) * larg / 2
    V = np.concatenate([np.c_[P[:, :2] + G, P[:, 2] + z], np.c_[P[:, :2] - G, P[:, 2] + z]]); n = len(P)
    return maille(nom, V, [(i, n + i, n + i + 1, i + 1) for i in range(n - 1)], mat, lisse=True)
def courbe(P, ray, mat, nom='tube'):
    c = bpy.data.curves.new(nom, 'CURVE'); c.dimensions = '3D'; c.bevel_depth = ray; c.bevel_resolution = 2; s = c.splines.new('POLY'); s.points.add(len(P) - 1)
    for p, q in zip(s.points, P): p.co = (*map(float, q), 1)
    c.materials.append(mat); o = bpy.data.objects.new(nom, c); S.collection.objects.link(o); return o
def lisser(P, n):
    """Catmull-Rom passant par P."""
    P = np.asarray(P, float); P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); r = []
    for i in range(1, len(P) - 2):
        for t in np.linspace(0, 1, n, endpoint=False):
            a, b, c, d = P[i - 1:i + 3]; r.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(r)

# ---------- ciel ----------
AZ = math.radians(4)                      # direction du couchant, un peu à droite du nord
W = bpy.data.worlds.new('ciel'); S.world = W; W.use_nodes = True; n = N(W.node_tree); fond = W.node_tree.nodes['Background']
g = n.a('ShaderNodeTexCoord').outputs['Generated']; sep = n.a('ShaderNodeSeparateXYZ'); n.lie(g, sep.inputs[0]); x, y, z = sep.outputs
rampe = n.a('ShaderNodeValToRGB'); n.lie(n.m('POWER', n.m('MAXIMUM', z, 0.), .6), rampe.inputs[0]); r = rampe.color_ramp
P = [(0, '#ff8a62'), (.045, '#d9587a'), (.10, '#9a4a86'), (.22, '#54408a'), (.42, '#232a63'), (1, '#0a1030')] if NUIT else [(0, '#ffb45c'), (.09, '#ff8d5a'), (.20, '#e4688a'), (.36, '#8d62ab'), (.62, '#45579f'), (1, '#243a78')]
while len(r.elements) < len(P): r.elements.new(.5)
for e, (p, c) in zip(r.elements, P): e.position = p; e.color = lin(c)
face = n.m('ADD', n.m('MULTIPLY', x, math.sin(AZ)), n.m('MULTIPLY', y, math.cos(AZ)))
col = n.mel(n.pas(face, -.4, .95), lin('#141a44') if NUIT else lin('#5b5a96'), rampe)
# nuages étirés, éclairés par le bas
v = n.a('ShaderNodeCombineXYZ'); d = n.m('ADD', n.m('MAXIMUM', z, 0.), .10); n.lie(n.m('DIVIDE', x, d), v.inputs[0]); n.lie(n.m('MULTIPLY', n.m('DIVIDE', y, d), 1.9), v.inputs[1]); n.lie(3.7, v.inputs[2])
b = n.bruit(v, .62, 9., .56); nu = n.m('MULTIPLY', n.pas(b, .50, .72), n.pas(z, .015, .12)); coeur = n.pas(b, .60, .84)
clair, sombre = (lin('#b0507f'), lin('#2a2656')) if NUIT else (lin('#ff9f74'), lin('#8a5f97'))
col = n.mel(n.m('MULTIPLY', nu, .80), col, n.mel(coeur, clair, sombre))
ha = n.a('ShaderNodeVectorMath', operation='DOT_PRODUCT'); n.lie(g, ha.inputs[0]); ha.inputs[1].default_value = (math.sin(AZ + .22), math.cos(AZ + .22), .02); lu = n.m('POWER', n.m('MAXIMUM', ha.outputs['Value'], 0.), 90. if NUIT else 60.)
col = n.mel(n.m('MULTIPLY', lu, .38 if NUIT else .75), col, lin('#ff9a5c') if NUIT else (1.35, .66, .26, 1))
fo = .55 if NUIT else 1.25
if NUIT:
    et = n.a('ShaderNodeTexVoronoi'); n.lie(g, et.inputs['Vector']); et.inputs['Scale'].default_value = 170; s_ = n.m('MULTIPLY', n.m('LESS_THAN', et.outputs['Distance'], .05), n.pas(z, .12, .45))
    col = n.mel(n.m('MULTIPLY', n.m('MULTIPLY', s_, n.m('SUBTRACT', 1., nu)), n.pas(et.outputs['Color'], .35, 1.)), col, (3., 3.1, 3.4, 1))
n.lie(col, fond.inputs[0]); fond.inputs[1].default_value = fo
def lampe(k, nom, pos, vers, e, c, **p):
    l = bpy.data.lights.new(nom, k); l.energy = e; l.color = lin(c)[:3]
    for a, w in p.items(): setattr(l, a, w)
    o = bpy.data.objects.new(nom, l); o.location = pos; o.rotation_euler = (Vector(vers) - Vector(pos)).to_track_quat('-Z', 'Y').to_euler(); S.collection.objects.link(o); return o
el = math.radians(5.5); D = Vector((math.sin(AZ + .85) * math.cos(el), math.cos(AZ + .85) * math.cos(el), math.sin(el))) * 100
if not NUIT: lampe('SUN', 'soleil', D, (0, 0, 0), 3.6, '#ffb070', angle=.03)

# ---------- la route qui descend en épingles ----------
ROUTE = lisser([(70, 50, -13), (25, 56, -14.5), (-4, 62, -16), (-13, 70, -17.5), (-6, 79, -19), (20, 86, -20.5), (48, 96, -22), (54, 108, -23.5), (38, 119, -25), (0, 128, -26.5), (-24, 140, -28), (-27, 154, -29), (-8, 168, -30), (40, 182, -31.2), (80, 200, -32.5), (86, 220, -33.8), (60, 238, -35), (-10, 256, -36), (-60, 280, -37.5), (-72, 306, -38.5), (-120, 322, -41), (-200, 340, -44)], 20)
def hauteur(X, Y):
    d = np.maximum(0, np.hypot(X - 10.8, Y + 7.2) - 16.7); z = -.55 - 8 * (1 - np.exp(-d / 12)) - 38 * (1 - np.exp(-d / 190))
    bosse = 7 * np.sin(X * .021 + 1) * np.sin(Y * .017) + 3.5 * np.sin(X * .06 + Y * .045) + 1.6 * np.sin(X * .17 - Y * .13)
    return z + bosse * .5 * np.clip(d / 90, 0, 1) - 60 * np.clip((Y - 330 - 40 * np.sin(X * .006) - np.clip(-X - 150, 0, 900) * .7) / 200, 0, 1) ** 1.5
nx, ny = 420, 380
gx = np.sinh(np.linspace(-4.2, 4.2, nx)) * 30; gy = -40 + 950 * (np.linspace(0, 1, ny) ** 1.9); X, Y = np.meshgrid(gx, gy); Z = hauteur(X, Y)
P2 = ROUTE[::2]; D2 = np.full(X.shape, 1e9); ZR = np.zeros(X.shape)
for q in P2:
    d = np.hypot(X - q[0], Y - q[1]); k = d < D2; D2[k] = d[k]; ZR[k] = q[2]
t = np.clip((D2 - 5) / 12, 0, 1); t = t * t * (3 - 2 * t); Z = ZR * (1 - t) + Z * t - .25 * (D2 < 5)
Z += R.normal(0, .35, Z.shape) * np.clip((D2 - 9) / 10, 0, 1) * np.clip((np.hypot(X - 10.8, Y + 7.2) - 19) / 20, 0, 1)
def roc(n, p):
    c = n.a('ShaderNodeTexCoord').outputs['Object']; b = n.bruit(c, .05, 8.); q = n.bruit(c, .9, 8.)
    n.lie(n.mel(n.pas(b, .38, .62), lin('#4b4038'), lin('#7d6a58')), p.inputs['Base Color']); p.inputs['Roughness'].default_value = .95
    bu = n.a('ShaderNodeBump'); bu.inputs['Distance'].default_value = 1.6; n.lie(q, bu.inputs['Height']); n.lie(bu, p.inputs['Normal'])
maille('pente', np.c_[X.ravel(), Y.ravel(), Z.ravel()], [(j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i) for j in range(ny - 1) for i in range(nx - 1)], matiere('roche', roc, 2600), lisse=True)
bitume2 = uni('bitume loin', '#3a3b42', .8, brume=2600); blanc2 = uni('trait loin', '#d8d5cc', .7, brume=2600)
ruban(ROUTE, 8, .25, bitume2); ruban(ROUTE, .3, .32, blanc2)
def decale(P, d, z):
    T = np.gradient(P[:, :2], axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; return np.c_[P[:, 0] - T[:, 1] * d, P[:, 1] + T[:, 0] * d, P[:, 2] + z]
for d in (3.6, -3.6): ruban(decale(ROUTE, d, 0), .25, .33, blanc2)
muret = uni('muret loin', '#a59a8b', .9, brume=2600); q = decale(ROUTE, 4.5, .6); courbe(q, .3, muret); courbe(decale(ROUTE, -4.5, .6), .3, muret)
# traînées des phares, qui dessinent les épingles
f = 1 if NUIT else .08
for d, c, e, r_ in ((1.4, '#ffe2a8', 22, .07), (2.5, '#ffd27a', 16, .06), (2.0, '#fff0d0', 10, .035), (-1.4, '#ff2a1c', 18, .07), (-2.5, '#ff3a24', 12, .05)): courbe(decale(ROUTE, d, .9), r_, uni('trainee', c, em=e * f))
# lampadaires de la route : une flaque chaude chacun
if NUIT:
    chaud = uni('ampoule', '#ffc880', em=60)
    for q in decale(ROUTE, 5, 0)[10::14]:
        if q[1] < 560:
            bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=6, radius=.2, location=(q[0], q[1], q[2] + 7)); bpy.context.object.data.materials.append(chaud)
            courbe([(q[0], q[1], q[2]), (q[0], q[1], q[2] + 7)], .06, muret); l = bpy.data.lights.new('lamp', 'POINT'); l.energy = 3000; l.color = lin('#ffb968')[:3]; l.shadow_soft_size = .4; o = bpy.data.objects.new('lamp', l); o.location = (q[0], q[1], q[2] + 6.4); S.collection.objects.link(o)

# ---------- mer ----------
def mer(n, p):
    p.inputs['Base Color'].default_value = lin('#0b1c33') if NUIT else lin('#17405a'); p.inputs['Roughness'].default_value = .12; p.inputs['IOR'].default_value = 1.33
    c = n.a('ShaderNodeTexCoord').outputs['Object']; mp = n.a('ShaderNodeMapping'); n.lie(c, mp.inputs[0]); mp.inputs['Scale'].default_value = (.35, 1., 1.)
    bu = n.a('ShaderNodeBump'); bu.inputs['Strength'].default_value = .55; bu.inputs['Distance'].default_value = 1.1; n.lie(n.bruit(mp, .11, 6., .6), bu.inputs['Height']); n.lie(bu, p.inputs['Normal'])
maille('mer', [(-9000, 100, MER), (9000, 100, MER), (9000, 14000, MER), (-9000, 14000, MER)], [(0, 1, 2, 3)], matiere('mer', mer, 9000))

# ---------- la ville, en arc autour de la baie ----------
def cote(x): return 1330 + 520 * np.exp(-((x + 330) / 330) ** 2) - .10 * np.clip(x, 0, 900) - np.clip(-x - 650, 0, 700) * .9
def relief(X, Y):
    d = Y - cote(X); return MER + 3 + 330 * (1 - np.exp(-np.clip(d - 700, 0, 9e9) / 1500)) * (.62 + .38 * np.sin(X * .0021 + 2.2) * np.sin(Y * .0013 + 1)) + 40 * np.sin(X * .006) * np.clip(d - 800, 0, 900) / 900
nx, ny = 260, 160; gx = np.linspace(-3600, 3600, nx); u = np.linspace(0, 1, ny) ** 1.6; X = np.tile(gx, (ny, 1)); Y = cote(X) + u[:, None] * 5200; Z = relief(X, Y); Z[0] = MER - 5
maille('terre', np.c_[X.ravel(), Y.ravel(), Z.ravel()], [(j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i) for j in range(ny - 1) for i in range(nx - 1)], uni('terre', '#2c2a30' if NUIT else '#5a4c4c', .95, brume=4200), lisse=True)
def facade(n, p):
    uv = n.a('ShaderNodeUVMap', uv_map='uv'); s = n.a('ShaderNodeSeparateXYZ'); n.lie(uv, s.inputs[0]); u, v = s.outputs[0], s.outputs[1]
    cu, cv = n.m('DIVIDE', u, 3.4), n.m('DIVIDE', v, 3.5); fu, fv = n.m('FRACT', cu), n.m('FRACT', cv)
    vit = n.m('MULTIPLY', n.m('MULTIPLY', n.m('GREATER_THAN', fu, .16), n.m('LESS_THAN', fu, .84)), n.m('MULTIPLY', n.m('GREATER_THAN', fv, .22), n.m('LESS_THAN', fv, .80)))
    c = n.a('ShaderNodeCombineXYZ'); n.lie(n.m('FLOOR', cu), c.inputs[0]); n.lie(n.m('FLOOR', cv), c.inputs[1]); w = n.a('ShaderNodeTexWhiteNoise', noise_dimensions='2D'); n.lie(c, w.inputs[0])
    c2 = n.a('ShaderNodeCombineXYZ'); n.lie(n.m('FLOOR', n.m('DIVIDE', u, 240.)), c2.inputs[0]); w2 = n.a('ShaderNodeTexWhiteNoise', noise_dimensions='2D'); n.lie(c2, w2.inputs[0])
    seuil = n.m('ADD', .60 if NUIT else .82, n.m('MULTIPLY', w2.outputs[0], .34 if NUIT else .16)); allume = n.m('MULTIPLY', vit, n.m('GREATER_THAN', w.outputs[0], seuil)); allume = n.m('MULTIPLY', allume, n.m('GREATER_THAN', v, .5))
    tons = n.a('ShaderNodeValToRGB'); n.lie(w2.outputs[0], tons.inputs[0]); r = tons.color_ramp; r.interpolation = 'CONSTANT'; r.elements[1].position = .5
    for e, k in zip(r.elements, ('#8a8290', '#a08a80')): e.color = lin(k)
    for q, k in ((.25, '#5d6880'), (.75, '#6b6274')): r.elements.new(q).color = lin(k)
    n.lie(n.mel(vit, tons, lin('#20293a')), p.inputs['Base Color']); n.lie(n.mel(vit, (.7, .7, .7, 1), (.2, .2, .2, 1)), p.inputs['Roughness'])
    n.lie(n.mel(n.pas(w.outputs['Color'], .2, .9), lin('#ffb25a'), lin('#ffe9c8')), p.inputs['Emission Color']); n.lie(n.m('MULTIPLY', allume, 2.1 if NUIT else 1.6), p.inputs['Emission Strength'])
L, neons = [], []
for i in range(-46, 60):
    for j in range(0, 44):
        x = i * 46 + R.uniform(-5, 5); d = 34 + j * 46 + R.uniform(-5, 5); y = float(cote(x)) + d
        if i % 6 == 0 or j % 5 == 4 or R.random() < .10: continue
        c = math.exp(-((x - 520) / 300) ** 2 - ((d - 330) / 260) ** 2); c2 = math.exp(-((x + 60) / 170) ** 2 - ((d - 420) / 230) ** 2)
        h = R.uniform(12, 30) + 235 * c * R.uniform(.25, 1) ** 1.3 + 130 * c2 * R.uniform(.2, 1) ** 1.5; a, b = R.uniform(12, 18), R.uniform(12, 18); z = float(relief(np.float64(x), np.float64(y))) - 2; t = R.uniform(-.06, .06)
        L.append((x, y, z, a, b, h, t))
        if h > 85:
            L.append((x, y, z + h, a * .62, b * .62, h * R.uniform(.06, .20), t)); neons.append((x, y, z, a, b, h, t))
        elif d < 60 and R.random() < .5: neons.append((x, y, z, a, b, h, t))
boites('ville', L, matiere('facade', facade, 6500))
for k, (x, y, z, a, b, h, t) in enumerate(neons):
    c = ('#ff2f8e', '#22d3ff', '#ffb52e', '#9a5bff', '#2effc0')[k % 5]; e = (15 if NUIT else 2.4); m = bpy.data.materials.get('neon' + c) or uni('neon' + c, c, em=e)
    if h > 85:
        boites('n', [(x, y, z + h - .4, a + .7, b + .7, 1.7, t)], m)
        if k % 3 == 0:
            for sx in (-1, 1): boites('n', [(x + sx * a, y - b - .5, z + h * .2, .7, .5, h * .8, 0)], m)
    else: boites('n', [(x + R.uniform(-6, 6), y - b - .6, z + h * .45, R.uniform(3, 7), .3, 2.6, 0)], m)
# promenade : guirlande de lampadaires au bord de l'eau
amp = uni('promenade', '#ffc070', em=46 if NUIT else 7); BO = []
for x in np.arange(-1500, 1700, 17.): BO.append((x, float(cote(x)) + 8, MER + 9, .75, .75, 1.3, 0))
boites('promenade', BO, amp)
boites('quai', [(x, float(cote(x)) + 14, MER - 3, 9.5, 12, 7, 0) for x in np.arange(-1500, 1700, 17.)], uni('quai', '#8a7f78', .9, brume=6500))
# points lumineux des collines
pts = []
for _ in range(1500 if NUIT else 500):
    x = R.uniform(-2600, 2600); d = 1300 + 2600 * R.random() ** 1.5; y = float(cote(x)) + d
    if R.random() < .5 + .5 * math.sin(x * .009 + d * .004): pts.append((x, y, float(relief(np.float64(x), np.float64(y))) + 5, 2., 2., 3.6, 0))
boites('collines', pts, uni('maisons', '#ffbe78', em=11 if NUIT else 2))
# grande roue sur sa jetée
rx, ry = -120, 1500; rr = 62; rz = MER + 12 + rr
boites('jetee', [(rx, ry + 130, MER - 2, 15, 210, 8, 0), (rx, ry, MER - 2, 48, 26, 9, 0)], uni('jetee', '#6d6058', .9, brume=6500))
struct = uni('roue', '#e8e4dc', .5, em=.7 if NUIT else 0)
for q, r_ in ((rr, .8), (rr * .9, .5)): courbe([(rx + q * math.cos(a), ry, rz + q * math.sin(a)) for a in np.linspace(0, 2 * pi, 73)], r_, uni('jante', '#ff3f98' if q == rr else '#38d8ff', em=(14 if NUIT else 2)))
for k in range(20):
    a = k * pi / 10; courbe([(rx, ry, rz), (rx + rr * math.cos(a), ry, rz + rr * math.sin(a))], .28, uni('rayon', '#ffd9a0', em=5 if NUIT else .8) if k % 2 else struct)
    boites('nacelle', [(rx + (rr + 1) * math.cos(a), ry, rz + (rr + 1) * math.sin(a) - 5, 2.4, 2.4, 4.4, 0)], uni('nac', ('#ffc400', '#ff4a5e', '#3cc8ff', '#ffffff')[k % 4], em=6 if NUIT else .6))
for sx in (-1, 1): courbe([(rx, ry, rz), (rx + sx * 30, ry, MER + 5)], 1.5, struct)

# ---------- le belvédère : virage au premier plan ----------
C = Vector((10.8, -7.2)); SOL = -.16
def sol(n, p):
    c = n.a('ShaderNodeTexCoord').outputs['Object']; gr = n.bruit(c, 55., 3.); ta = n.bruit(c, .35, 6.)
    n.lie(n.mel(n.pas(ta, .35, .68), lin('#303138'), lin('#484951')), p.inputs['Base Color']); p.inputs['Roughness'].default_value = .86; p.inputs['Specular IOR Level'].default_value = .25
    bu = n.a('ShaderNodeBump'); bu.inputs['Strength'].default_value = .5; bu.inputs['Distance'].default_value = .012; n.lie(gr, bu.inputs['Height']); n.lie(bu, p.inputs['Normal'])
def arc(r, a0=0, a1=2 * pi, n=200, z=SOL): return np.array([(C.x + r * math.cos(a), C.y + r * math.sin(a), z) for a in np.linspace(a0, a1, n)])
A = arc(16.9); maille('sol', A, [tuple(range(200))], matiere('bitume', sol))
peint = uni('peinture', '#dcd8cc', .7); ruban(arc(15.0), .16, .004, peint)
for k in range(0, 60, 2): ruban(arc(10.6, k * pi / 30, (k + .9) * pi / 30, 14), .15, .004, peint)
# parapet de pierre claire, à créneaux comme sur les corniches
def pierre(n, p):
    c = n.a('ShaderNodeTexCoord').outputs['Object']; b = n.bruit(c, 2.2, 8.); vo = n.a('ShaderNodeTexVoronoi', feature='DISTANCE_TO_EDGE'); mz = n.a('ShaderNodeMapping'); mz.inputs['Scale'].default_value = (1, 1, 1.9); n.lie(c, mz.inputs[0]); n.lie(mz, vo.inputs['Vector']); vo.inputs['Scale'].default_value = 6.5; j = n.pas(vo.outputs[0], .0, .10)
    n.lie(n.mel(j, lin('#8d8172'), n.mel(n.pas(b, .35, .65), lin('#a39582'), lin('#cbbda8'))), p.inputs['Base Color']); p.inputs['Roughness'].default_value = .9
    bu = n.a('ShaderNodeBump'); bu.inputs['Distance'].default_value = .03; n.lie(n.m('ADD', j, n.m('MULTIPLY', b, .6)), bu.inputs['Height']); n.lie(bu, p.inputs['Normal'])
mp = matiere('pierre', pierre); cap = uni('couronnement', '#d9cfbd', .8); L1, L2 = [], []
for k in range(52):
    a = k * 2 * pi / 52; x, y = C.x + 16.4 * math.cos(a), C.y + 16.4 * math.sin(a); L1.append((x, y, SOL - .3, .86, .21, .88, a + pi / 2)); L2.append((x, y, SOL + .56, .92, .27, .10, a + pi / 2))
for l, m in ((L1, mp), (L2, cap)):
    o = boites('parapet', l, m); b = o.modifiers.new('b', 'BEVEL'); b.width = .025; b.segments = 2

# ---------- la voiture ----------
avant = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=glb); V = [o for o in bpy.data.objects if o not in avant]
M = bpy.data.materials
def regler(nom, **p):
    m = M.get(nom); b = next((q for q in m.node_tree.nodes if q.type == 'BSDF_PRINCIPLED'), None) if m else None
    if not b: print('absent', nom); return
    for k, v in p.items():
        i = b.inputs[k.replace('_', ' ')]
        for l in list(i.links): m.node_tree.links.remove(l)
        i.default_value = v
regler('Paint 1 Carmine', Base_Color=lin('#f6b800'), Metallic=.25, Roughness=.30, Coat_Weight=1., Coat_Roughness=.03)
regler('Paint 2 Carmine', Base_Color=lin('#2b3038'), Metallic=.55, Roughness=.32, Coat_Weight=1., Coat_Roughness=.04)
regler('Interior 3 Carmine', Base_Color=lin('#c08a10'))
for q in ('Rim1', 'Rim2'): regler(q, Base_Color=lin('#c9ccd2'), Metallic=.9, Roughness=.28)
regler('Headlight', Emission_Color=lin('#fff3dc'), Emission_Strength=26. if NUIT else 9.)
regler('Brakelight', Emission_Color=lin('#ff1a10'), Emission_Strength=8.)
piv = bpy.data.objects.new('auto', None); S.collection.objects.link(piv)
for o in V:
    if o.parent is None: o.parent = piv
piv.location = (0, 0, SOL); cap_ = Vector((-.755, -.656)); piv.rotation_euler = (0, 0, math.atan2(cap_.y, cap_.x) + pi / 2)
F3, G3 = Vector((cap_.x, cap_.y, 0)), Vector((-cap_.y, cap_.x, 0))
for s in (-1, 1): p = F3 * 2.35 + G3 * s * .72 + Vector((0, 0, .5)); lampe('SPOT', 'phare', p, p + F3 * 12 + Vector((0, 0, -.55)), 700 if NUIT else 160, '#ffe9c4', spot_size=1.5, spot_blend=1., shadow_soft_size=.05)
# éclairage de studio, doux, pour lire la carrosserie
k = 1 if NUIT else .55
lampe('AREA', 'dessus', (-3.5, -1.5, 5.6), (0, 0, .4), 190 * k, '#a9b8ff' if NUIT else '#ffd9c4', shape='RECTANGLE', size=5., size_y=1.4)
lampe('AREA', 'contre', (5, 6.5, 3.4), (0, 0, .5), 170 * k, '#ff8a9e' if NUIT else '#ffb070', shape='RECTANGLE', size=4., size_y=1.2)
lampe('AREA', 'cote', (-8.5, -8.5, 2.6), (0, 0, .5), 420 * k, '#ffcf96', shape='RECTANGLE', size=5., size_y=1.2)
lampe('AREA', 'flanc', (3.2, -8.5, 1.5), (.6, 0, .35), 210 * k, '#ffd9b0', shape='RECTANGLE', size=4.5, size_y=.8)
lampe('AREA', 'face', (-5.6, -7.6, .9), (-.6, -1, .3), 90 * k, '#dfe6ff', shape='RECTANGLE', size=3.6, size_y=.5)

# ---------- cadre et rendu ----------
cam = bpy.data.cameras.new('cam'); co = bpy.data.objects.new('cam', cam); S.collection.objects.link(co); S.camera = co; cam.clip_end = 20000
if PORT: co.location = (-4.4, -13.6, 2.7); vers = (-1.0, 0, 1.9); cam.sensor_fit = 'HORIZONTAL'; cam.angle = math.radians(26)
else: co.location = (-3.9, -9.0, 2.35); vers = (-2.05, 0, 1.62); cam.sensor_fit = 'HORIZONTAL'; cam.angle = math.radians(56)
co.rotation_euler = (Vector(vers) - co.location).to_track_quat('-Z', 'Y').to_euler()
S.render.engine = 'CYCLES'; S.cycles.samples = ech; S.cycles.use_denoising = True; S.cycles.denoiser = 'OPENIMAGEDENOISE'; S.cycles.use_adaptive_sampling = True; S.cycles.adaptive_threshold = .015; S.cycles.max_bounces = 7; S.cycles.sample_clamp_indirect = 6; S.cycles.device = 'CPU'
S.render.resolution_x = larg; S.render.resolution_y = round(larg * (2.17 if PORT else 1 / 2.17)); S.render.resolution_percentage = 100
S.view_settings.view_transform = 'AgX'; S.view_settings.look = 'AgX - Medium High Contrast'; S.view_settings.exposure = .55 if NUIT else .15
S.render.image_settings.file_format = 'PNG'; S.render.image_settings.color_depth = '16'; S.render.filepath = sortie
bpy.ops.render.render(write_still=True)
