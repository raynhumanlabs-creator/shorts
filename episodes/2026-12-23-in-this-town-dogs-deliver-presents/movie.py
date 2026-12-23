import json, math, re, subprocess, sys, os, random
import numpy as np, soundfile as sf
from PIL import Image, ImageDraw, ImageFont, ImageChops
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chars import *
from engine import _cyl

W, H, FPS, SR = 1080, 1920, 30, 24000
BASE = os.path.dirname(os.path.abspath(__file__))
meta = json.load(open(f'{BASE}/vo/meta.json'))

# ================= timeline =================
GAP = {0: 0.4, 1: 0.5, 2: 1.0, 3: 1.0, 4: 1.1, 5: 0.9, 6: 2.8, 7: 2.4}
t = 0.5
for m in meta:
    m['start'] = t; m['end'] = t + m['dur']; t = m['end'] + GAP.get(m['i'], 0.35)
TOTAL = t; NF = int(TOTAL * FPS)
L = {m['i']: m for m in meta}
ORDER = ['hook', 'route', 'bark', 'keep', 'big', 'old', 'twist', 'end']
SC = {}
for s in ORDER:
    ls = [m for m in meta if m['scene'] == s]; SC[s] = [ls[0]['start'], ls[-1]['end']]
for a, b in zip(ORDER, ORDER[1:]):
    cut = SC[b][0] - 0.22; SC[a][1] = cut; SC[b][0] = cut
SC['hook'][0] = 0; SC['end'][1] = TOTAL
def scene_at(tm): return next((s for s in ORDER if SC[s][0] <= tm < SC[s][1]), 'end')

def word_t(i, word, nth=0):
    m = L[i]; words = m['text'].split(); wts = []
    for w in words:
        wt = len(re.sub(r'\W', '', w)) + 2.5
        if w.endswith('...'): wt += 7
        elif w[-1] in '.?!': wt += 4
        elif w[-1] == ',': wt += 2.5
        wts.append(wt)
    tot = sum(wts); tc = m['start']; k = 0
    for w, wt in zip(words, wts):
        if re.sub(r'\W', '', w).lower() == word.lower():
            if k == nth: return tc
            k += 1
        tc += m['dur'] * wt / tot
    return m['start']

# ================= helpers =================
SHM = _cyl(16)
LAWN = (236, 240, 247); ROAD = (78, 80, 90); WALK = (212, 214, 220)
def shadow(fr, x, z, rx, rz, gcol, y=0.006, yaw=0.0, scale=1.0):
    g = np.array(gcol, float); sc = max(0.4, scale)
    fr.mesh(SHM, C(T(x, y, z), Ry(yaw), S(rx * 1.35 * sc, 0.002, rz * 1.35 * sc)), g * 0.8, layer=2, jit=0, cull=False)
    fr.mesh(SHM, C(T(x, y + 0.002, z), Ry(yaw), S(rx * sc, 0.002, rz * sc)), g * (0.58 + 0.2 * (1 - scale)), layer=3, jit=0, cull=False)
def ground_col(x): return ROAD if abs(x) < 3 else (WALK if abs(x) < 4.6 else LAWN)

def house2(fr, x, z, wc, rc, rot=0.0):
    R = C(T(x, 0, z), Ry(rot))
    fr.mesh(BOX, C(R, T(0, 1.4, 0), S(5, 2.8, 4)), wc, jit=0.03)
    fr.mesh(PRISM, C(R, T(0, 2.8, 0), S(5.6, 1.8, 4.6)), rc, jit=0.05)
    fr.mesh(BOX, C(R, T(0.4, 0.95, -2.01), S(1.0, 1.9, 0.05)), (110, 70, 40), jit=0)
    for wx in (-1.5, 1.8): fr.mesh(BOX, C(R, T(wx, 1.7, -2.01), S(0.9, 0.8, 0.05)), (200, 225, 240), jit=0)
def tree2(fr, x, z, s=1.0):
    fr.mesh(CYL5, C(T(x, 0, z), S(0.15 * s, 1.2 * s, 0.15 * s)), (110, 75, 45))
    fr.mesh(CONE6, C(T(x, 0.9 * s, z), S(1.0 * s, 1.6 * s, 1.0 * s)), (60, 130, 60))
    fr.mesh(CONE6, C(T(x, 1.8 * s, z), S(0.75 * s, 1.3 * s, 0.75 * s)), (66, 140, 66))
def car2(fr, x, z, col, rot):
    R = C(T(x, 0, z), Ry(rot))
    fr.mesh(BOX, C(R, T(0, 0.55, 0), S(3.8, 0.6, 1.7)), col, jit=0.02)
    fr.mesh(BOX, C(R, T(-0.2, 1.05, 0), S(2.0, 0.5, 1.5)), np.array(col) * 0.9, jit=0.02)
    fr.mesh(BOX, C(R, T(-0.2, 1.05, 0), S(1.9, 0.38, 1.52)), (60, 80, 100), jit=0)
    for wx in (-1.2, 1.2):
        for wz in (-0.8, 0.8): fr.mesh(CYL8, C(R, T(wx, 0.33, wz - 0.1 * np.sign(wz)), Rx(math.pi / 2), S(0.33, 0.2, 0.33)), (30, 30, 32))
_cache2 = {}
def cache(k, fn):
    if k not in _cache2: _cache2[k] = fn()
    return _cache2[k]
def bx(fr, x0, x1, y0, y1, z0, z1, col, layer=4, jit=0.01):
    fr.mesh(BOX, C(T((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), S(x1 - x0, y1 - y0, z1 - z0)), col, layer=layer, jit=jit)

# ================= the street =================
HCOL = [((240, 210, 170), (150, 70, 60)), ((200, 215, 235), (80, 90, 120)), ((235, 225, 190), (130, 80, 60)),
        ((220, 200, 210), (100, 70, 80)), ((210, 228, 200), (90, 110, 80))]
def lawn_tris():
    r = np.random.RandomState(5); out = []
    for xs, zs in ((np.linspace(-40, -4.6, 19), np.linspace(-14, 60, 38)), (np.linspace(4.6, 40, 19), np.linspace(-14, 60, 38)),
                   (np.linspace(-60, 60, 13), np.linspace(60, 230, 18))):
        out.append(grid(xs, zs, np.zeros((len(zs), len(xs))), lambda c: np.array(LAWN)[None] * (1 + r.uniform(-0.07, 0.07, (len(c), 1)))))
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
def street(fr, tm, near=60.0):
    tr, cl = cache('lawn', lawn_tris); fr.tris(tr, cl, 0)
    for k in range(int((near + 14) / 4) + 1):
        z0 = -14 + 4 * k
        bx(fr, -3, 3, -0.04, 0.0, z0, z0 + 4, ROAD, 0, 0.02)
        for sx in (-1, 1): bx(fr, sx * 3 if sx > 0 else -4.6, 4.6 if sx > 0 else -3, -0.03, 0.02, z0, z0 + 4, WALK, 0, 0.02)
        bx(fr, -0.07, 0.07, 0.0, 0.004, z0 + 0.6, z0 + 2.0, (235, 225, 120), 1, 0)
    for k in range(15):
        z = -6 + 13 * k
        if z > near: break
        wc, rc = HCOL[k % 5]; wc2, rc2 = HCOL[(k + 2) % 5]
        house2(fr, 10.5, z, wc, rc, math.pi / 2); house2(fr, -10.5, z + 6, wc2, rc2, -math.pi / 2)
        tree2(fr, 6.8, z + 6.5, 1.25); tree2(fr, -6.8, z, 1.3)
        for j in range(5):
            fr.mesh(SHM, C(T(4.9 + 0.72 * j, 0.003, z - 0.4), S(0.3, 0.002, 0.24)), (176, 172, 165), layer=1, jit=0.05, cull=False)

def env_day(dark=0.0):
    e = dict(sky=[(0, (70, 150, 230)), (1, (200, 230, 250))], fog=(205, 228, 245), dens=0.012, light=(0.45, 0.8, -0.4),
             lcol=(1.0, 0.98, 0.94), amb=0.56, dif=0.5, skyamb=(0.04, 0.04, 0.06), under=(92, 158, 68))
    if dark > 0:
        e['sky'] = [(0, tuple(lerp((70, 150, 230), (70, 80, 105), dark))), (1, tuple(lerp((200, 230, 250), (150, 150, 165), dark)))]
        e['fog'] = tuple(lerp(e['fog'], (150, 152, 165), dark)); e['lcol'] = tuple(lerp(e['lcol'], (0.8, 0.82, 0.9), dark))
    return e

# ================= people =================
MOUTHS = {}
def amp(f, sp):
    a = MOUTHS.get(sp)
    return 0.0 if a is None else float(a[min(f, len(a) - 1)])
MAN = dict(shirt=(70, 120, 200), pants=(50, 55, 75), hair=(60, 40, 28))
EARC = (178, 122, 64)
WOMAN = dict(shirt=(225, 95, 135), pants=(60, 60, 90), hair=(112, 64, 36))
MAIL = dict(shirt=(70, 100, 170), pants=(45, 60, 110), hair=(40, 30, 25), cap=(40, 65, 140), bag=True)
def spring(x):
    if x <= 0: return 0.0
    return 1 - math.exp(-6 * x) * math.cos(9 * x)
def guy(fr, root, tm, f, perk=0.0, wag=0.3, ears=EARC, **k):
    a = amp(f, 'M')
    k['headdown'] = k.get('headdown', 0.0) - 0.08 * a
    person(fr, root, tm, ears=ears, tail=ears, perk=perk, wag=wag, **MAN, **k)
def girl(fr, root, tm, f, **k):
    a = amp(f, 'F')
    k['headdown'] = k.get('headdown', 0.0) - 0.07 * a
    person(fr, root, tm, long_hair=True, brow=0.15, **WOMAN, **k)
def face(a, b): return math.atan2(b[0] - a[0], b[2] - a[2])
def puff(fr, p, age):
    if not 0 < age < 0.6: return
    r = 0.15 + 0.7 * ease(age / 0.6); s = 0.16 * (1 - age / 0.6)
    for i in range(10):
        a = i / 10 * 2 * math.pi
        fr.mesh(ICO0, C(T(p[0] + r * math.cos(a), p[1] + 0.25 * math.sin(a * 2), p[2] + r * math.sin(a)), S(s)), (250, 250, 250), jit=0.02)

# ================= snowy-town props =================
LCOLS = [(255, 90, 80), (255, 210, 90), (110, 200, 255), (130, 255, 140)]
def house_lights(fr, tm, near):
    for k in range(15):
        z = -6 + 13 * k
        if z > near: break
        for side, zc in ((1, z), (-1, z + 6)):
            x = side * 8.42
            for j in range(13):
                zz = zc - 2.6 + 0.43 * j; on = 0.5 + 0.5 * math.sin(tm * 2.2 + j * 1.3 + k)
                fr.mesh(BOX, C(T(x, 2.74, zz), S(0.06)), np.array(LCOLS[(j + k) % 4]) * (0.55 + 0.45 * on), jit=0, emit=True)
def present(fr, M, col=(210, 45, 55), rib=(250, 210, 80), s=1.0):
    fr.mesh(BOX, C(M, S(0.2 * s, 0.17 * s, 0.17 * s)), col, jit=0.02)
    fr.mesh(BOX, C(M, S(0.04 * s, 0.175 * s, 0.175 * s)), rib, jit=0)
    fr.mesh(BOX, C(M, S(0.205 * s, 0.175 * s, 0.04 * s)), rib, jit=0)
    for sx in (-1, 1): fr.mesh(ICO0, C(M, T(sx * 0.03 * s, 0.1 * s, 0), S(0.04 * s, 0.028 * s, 0.028 * s)), rib, jit=0)
def carry(fr, Hm, **k): present(fr, C(Hm, T(0, -0.1, 0.38)), **k)
def rod(fr, p0, p1, r, col):
    p0 = np.array(p0, float); p1 = np.array(p1, float); d = p1 - p0; ln = np.linalg.norm(d)
    yv = d / ln; xv = np.cross(yv, [0, 0, 1.0])
    if np.linalg.norm(xv) < 1e-6: xv = np.cross(yv, [1.0, 0, 0])
    xv /= np.linalg.norm(xv); zv = np.cross(xv, yv)
    Mx = np.eye(4); Mx[:3, 0] = xv * r; Mx[:3, 1] = yv * ln; Mx[:3, 2] = zv * r; Mx[:3, 3] = (p0 + p1) / 2
    fr.mesh(BOX, Mx, col, jit=0)
BENCH = np.array((5.22, 0, 8.1))
def bench(fr):
    x, z = BENCH[0], BENCH[2]
    bx(fr, x - 0.3, x + 0.3, 0.4, 0.46, z - 0.85, z + 0.85, (120, 82, 56))
    bx(fr, x + 0.26, x + 0.32, 0.46, 0.92, z - 0.85, z + 0.85, (110, 75, 52))
    for zz in (z - 0.75, z + 0.75):
        for xx in (x - 0.24, x + 0.24): bx(fr, xx - 0.03, xx + 0.03, 0, 0.4, zz - 0.03, zz + 0.03, (40, 40, 44))
    shadow(fr, x, z, 0.4, 0.9, LAWN)
FLK = np.random.RandomState(11).uniform(0, 1, (230, 4))
def snowfall(fr, cam, tm):
    pos = np.array(cam['pos'], float); fw = np.array(cam['tgt'], float) - pos; fw /= np.linalg.norm(fw)
    rt = np.cross([0, 1, 0], fw); rt /= np.linalg.norm(rt); up = np.cross(fw, rt)
    th = math.tan(math.radians(cam.get('fov', 50)) / 2)
    for d0, x0, y0, s0 in FLK:
        d = 1.4 + 7.5 * d0 ** 1.2
        y = ((y0 - tm * (0.12 + 0.08 * s0)) % 1.0) * 2 - 1
        x = (x0 * 2 - 1) + 0.05 * math.sin(tm * 1.3 + 10 * s0)
        p = pos + fw * d + rt * (x * d * th * 0.6) + up * (y * d * th * 1.05)
        fr.mesh(ICO0, C(T(*p), S(0.006 + 0.008 * s0)), (246, 248, 252), jit=0, emit=True)

def env_snow():
    return dict(sky=[(0, (140, 156, 186)), (1, (222, 228, 238))], fog=(220, 225, 235), dens=0.028, light=(0.35, 0.8, -0.45),
                lcol=(0.96, 0.98, 1.03), amb=0.6, dif=0.42, skyamb=(0.04, 0.04, 0.07), under=(232, 236, 242))
GOLDEN = dict(fur=np.array((214, 150, 72)), ear=np.array((150, 92, 42)))
BLACK = dict(fur=np.array((48, 42, 42)), ear=np.array((36, 32, 32)), snout=np.array((70, 62, 60)))
BROWN = dict(fur=np.array((140, 88, 48)), ear=np.array((96, 60, 34)))
def puppy(fr, root, tm, **k):
    return dog(fr, C(root, S(0.55)), tm, fur=np.array((236, 212, 172)), ear=np.array((200, 156, 106)), snout=np.array((250, 238, 214)), head=1.38, **k)
WALTER = dict(shirt=(120, 70, 55), pants=(60, 60, 70), hair=(205, 205, 210), cap=(150, 45, 45))

# ================= scenes =================
def g_route(tm):
    t0 = 0.0; z = 8.2 - 1.0 * (tm - t0); return np.array((3.85, 0, z)), 1.0 * (tm - t0)
def sc_hook(fr, tm, lt, f):
    street(fr, tm, 45); house_lights(fr, tm, 45)
    p, d = g_route(tm)
    shadow(fr, p[0], p[2], 0.3, 0.45, WALK)
    carry(fr, dog(fr, C(T(*p), Ry(math.pi)), tm, sit=False, run=0.55, phase=d * 4.6, wag=1.0, hpitch=-0.05, **GOLDEN))
    xb = 3.0 - 1.2 * lt; q = np.array((xb, 0, 6.6))
    shadow(fr, q[0], q[2], 0.3, 0.45, ROAD, yaw=-math.pi / 2)
    carry(fr, dog(fr, C(T(*q), Ry(-math.pi / 2)), tm, sit=False, run=0.6, phase=1.3 * lt * 4.6, wag=1.0, seed=1.3, **BLACK), col=(60, 140, 80), rib=(240, 240, 240))
    p_ = ease(lt / (SC['hook'][1] - SC['hook'][0]))
    cam = dict(pos=(2.3, 1.05, 0.4 + 0.5 * p_), tgt=(3.3, 0.68, 6.0), fov=50)
    return cam, env_snow(), None

def sc_route(fr, tm, lt, f):
    street(fr, tm, 45); house_lights(fr, tm, 45)
    p, d = g_route(tm)
    shadow(fr, p[0], p[2], 0.3, 0.45, WALK)
    carry(fr, dog(fr, C(T(*p), Ry(math.pi)), tm, sit=False, run=0.55, phase=d * 4.6, wag=1.0, hpitch=-0.05, **GOLDEN))
    cam = dict(pos=(2.3, 0.8, p[2] - 2.1), tgt=(3.95, 0.7, p[2] - 0.15), fov=50)
    return cam, env_snow(), None

LAB = np.array((7.72, 0, 19.6))
def bark_times(): return [word_t(2, 'ring'), word_t(2, 'doorbell'), L[2]['end'] + 0.15, L[2]['end'] + 0.5]
def sc_bark(fr, tm, lt, f):
    street(fr, tm, 45); house_lights(fr, tm, 45)
    h = 0.0; mo_ = 0.0
    for tb in bark_times():
        x = (tm - tb + 0.05) / 0.26
        if 0 < x < 1: h = max(h, 0.07 * math.sin(math.pi * x)); mo_ = max(mo_, math.sin(math.pi * x))
    shadow(fr, LAB[0], LAB[2], 0.3, 0.45, WALK)
    dog(fr, C(T(LAB[0], h, LAB[2]), Ry(math.pi / 2)), tm, sit=False, mo=mo_, hpitch=-0.25, wag=1.2, seed=1.3, **BLACK)
    present(fr, C(T(LAB[0] + 0.5, 0.085, LAB[2] - 0.35)), col=(60, 140, 80), rib=(240, 240, 240))
    cam = dict(pos=(8.35, 1.05, 17.15), tgt=(7.9, 0.72, 19.6), fov=52)
    return cam, env_snow(), None

KEEP = np.array((-5.8, 0, 9.0))
PAPER = [(RNG.uniform(-0.7, 0.7), RNG.uniform(-0.6, 0.6), RNG.uniform(0, 3), [(210, 45, 55), (250, 210, 80), (60, 130, 190)][i % 3]) for i in range(14)]
def sc_keep(fr, tm, lt, f):
    street(fr, tm, 45); house_lights(fr, tm, 45)
    for dx, dz, r, col in PAPER:
        fr.mesh(BOX, C(T(KEEP[0] + 0.6 + dx, 0.004, KEEP[2] + 0.4 + dz), Ry(r), S(0.12, 0.004, 0.09)), col, layer=1, jit=0.05)
    B = C(T(KEEP[0] + 0.75, 0, KEEP[2] + 0.55), Ry(0.4))
    fr.mesh(BOX, C(B, T(0, 0.1, 0), S(0.36, 0.2, 0.3)), (230, 215, 190), jit=0.02)
    fr.mesh(BOX, C(B, T(0.22, 0.03, 0.05), Rz(0.25), S(0.38, 0.03, 0.32)), (210, 45, 55), jit=0.02)
    chew = 0.5 + 0.5 * math.sin(tm * 11)
    shadow(fr, KEEP[0], KEEP[2], 0.3, 0.5, LAWN, yaw=0.9)
    dog(fr, C(T(*KEEP), Ry(0.9)), tm, lie=True, mo=0.6 * chew, hpitch=0.2 + 0.08 * chew, wag=1.3, seed=2.1, **BROWN)
    fr.mesh(BOX, C(T(KEEP[0] + 0.42, 0.33, KEEP[2] + 0.32), Ry(0.9), Rx(0.6 * chew), S(0.14, 0.01, 0.1)), (210, 45, 55), jit=0)
    cam = dict(pos=(-4.25, 0.62, 7.55), tgt=(-5.7, 0.3, 9.1), fov=48)
    return cam, env_snow(), None

PUP0 = np.array((3.9, 0, 8.2))
def sc_big(fr, tm, lt, f):
    street(fr, tm, 45); house_lights(fr, tm, 45)
    tug = max(0.0, lt - 0.2)
    d = 0.34 * tug - 0.03 * math.sin(tug * 7)
    p = PUP0 + np.array((0, 0, -d)); boxp = p + np.array((0, 0.32, 0.95))
    shadow(fr, p[0], p[2], 0.17, 0.25, WALK)
    Hm = puppy(fr, C(T(*p), Ry(math.pi)), tm, sit=False, run=0.45, phase=d * 9, hpitch=0.12 + 0.08 * math.sin(tug * 7), wag=1.4, seed=0.7)
    shadow(fr, boxp[0], boxp[2], 0.4, 0.4, WALK)
    fr.mesh(BOX, C(T(*boxp), S(0.64, 0.64, 0.64)), (200, 40, 50), jit=0.02)
    fr.mesh(BOX, C(T(*boxp), S(0.1, 0.645, 0.645)), (250, 210, 80), jit=0)
    fr.mesh(BOX, C(T(*boxp), S(0.645, 0.645, 0.1)), (250, 210, 80), jit=0)
    for sx in (-1, 1): fr.mesh(ICO0, C(T(boxp[0] + sx * 0.08, boxp[1] + 0.36, boxp[2]), S(0.1, 0.07, 0.07)), (250, 210, 80), jit=0)
    mouth = (Hm @ np.array((0, -0.06, 0.32, 1.0)))[:3]
    rod(fr, mouth, boxp + np.array((0, -0.12, -0.33)), 0.012, (250, 210, 80))
    cam = dict(pos=(3.0, 0.55, p[2] - 1.7), tgt=(3.9, 0.38, p[2] + 0.35), fov=50)
    return cam, env_snow(), None

W_P = np.array((BENCH[0] + 0.03, 0.46, BENCH[2] - 0.35))
SEAT = np.array((BENCH[0] - 0.02, 0.46, BENCH[2] + 0.42))
G_A = np.array((3.95, 0, 10.6)); G_B = np.array((4.45, 0, 8.05))
def twist_state(tm):
    lt = tm - SC['twist'][0]; full = np.linalg.norm(G_B - G_A)
    s = min(max(0.0, lt) * 1.0, full); p = G_A + (G_B - G_A) * s / full
    yaw = math.atan2(*(G_B - G_A)[[0, 2]])
    t_drop = full / 1.0 + 0.2; t_hop = t_drop + 0.55
    return lt, s, full, p, yaw, t_drop, t_hop
def walter(fr, tm, look=0.0):
    person(fr, C(T(*W_P), Ry(-math.pi / 2)), tm, sit=True, bench=True, lean=0.3 - 0.2 * look, headdown=0.55 - 0.4 * look, hturn=0.75 * look, reach=0.3 * look, brow=0.2, **WALTER)
def sc_old(fr, tm, lt, f):
    street(fr, tm, 45); house_lights(fr, tm, 45); bench(fr)
    walter(fr, tm)
    p_ = ease(lt / (SC['old'][1] - SC['old'][0]))
    cam = dict(pos=(2.55 + 0.25 * p_, 1.1, 5.7 + 0.3 * p_), tgt=(5.2, 0.85, 8.1), fov=48)
    return cam, env_snow(), None

def golden_at_bench(fr, tm, f):
    lt, s, full, p, yaw, t_drop, t_hop = twist_state(tm)
    if lt < t_drop:
        shadow(fr, p[0], p[2], 0.3, 0.45, LAWN, yaw=yaw)
        Hm = dog(fr, C(T(*p), Ry(yaw)), tm, sit=False, run=0.5 if s < full else 0.0, phase=s * 4.6, wag=1.0, hpitch=0.4 * ease((lt - full + 0.1) / 0.3), **GOLDEN)
        carry(fr, Hm)
    else:
        gp = G_B + np.array((math.sin(yaw), 0, math.cos(yaw))) * 0.62
        present(fr, C(T(gp[0], 0.085, gp[2]), Ry(0.3)))
        x = (lt - t_hop) / 0.45
        if x <= 0:
            shadow(fr, G_B[0], G_B[2], 0.3, 0.45, LAWN, yaw=yaw)
            tg = -math.pi / 2
            while tg - yaw < -math.pi: tg += 2 * math.pi
            while tg - yaw > math.pi: tg -= 2 * math.pi
            y0 = yaw + (tg - yaw) * ease((lt - t_drop) / 0.5)
            dog(fr, C(T(*G_B), Ry(y0)), tm, sit=False, wag=1.2, hpitch=-0.2, **GOLDEN)
        elif x < 1:
            e = ease(x); q = G_B + (SEAT - G_B) * e + np.array((0, 0.35 * math.sin(math.pi * x), 0))
            dog(fr, C(T(*q), Ry(-math.pi / 2)), tm, sit=False, run=0.3, phase=x * 6, wag=1.2, **GOLDEN)
        else:
            lean = 0.16 * ease((lt - t_hop - 0.5) / 0.4)
            dog(fr, C(T(*SEAT), Ry(-math.pi / 2), Rz(-lean)), tm, sit=True, hyaw=-0.45 * ease((lt - t_hop - 0.4) / 0.4), wag=0.7, sad=0.0, **GOLDEN)
    return lt, t_hop
def sc_twist(fr, tm, lt, f):
    street(fr, tm, 45); house_lights(fr, tm, 45); bench(fr)
    l2, t_hop = golden_at_bench(fr, tm, f)
    walter(fr, tm, look=ease((l2 - t_hop - 0.2) / 0.6))
    cam = dict(pos=(2.75, 1.05, 5.95), tgt=(5.0, 0.85, 8.25), fov=48)
    return cam, env_snow(), None
def sc_end(fr, tm, lt, f):
    street(fr, tm, 45); house_lights(fr, tm, 45); bench(fr)
    golden_at_bench(fr, tm, f)
    walter(fr, tm, look=1.0)
    p_ = ease(lt / (SC['end'][1] - SC['end'][0]))
    cam = dict(pos=tuple(lerp((2.75, 1.05, 5.95), (1.2, 1.7, 3.6), p_)), tgt=tuple(lerp((5.0, 0.85, 8.25), (5.0, 1.0, 8.6), p_)), fov=48 + 4 * p_)
    return cam, env_snow(), None

FUN = dict(hook=sc_hook, route=sc_route, bark=sc_bark, keep=sc_keep, big=sc_big, old=sc_old, twist=sc_twist, end=sc_end)


# ================= audio =================
def build_audio():
    import music_xmas as music
    MSR = music.SR
    N = int(TOTAL * SR) + SR
    spk = {'F': np.zeros(N), 'M': np.zeros(N)}; vo = np.zeros(int(TOTAL * MSR) + MSR)
    for m in meta:
        a, _ = sf.read(f"{BASE}/vo/{m['i']:02d}.wav"); s0 = int(m['start'] * SR)
        if m['sp'] in spk: spk[m['sp']][s0:s0 + len(a)] += a
        n2 = int(round(len(a) * MSR / SR)); a2 = np.fft.irfft(np.fft.rfft(a), n2) * (n2 / len(a))
        i0 = int(m['start'] * MSR); vo[i0:i0 + n2] += a2[:len(vo) - i0]
    lt0, s0, full0, p0, yaw0, t_drop0, t_hop0 = twist_state(SC['twist'][0])
    M = dict(face=SC['old'][0], end=SC['twist'][0] + 0.2, loop=L[7]['end'] + 0.4, pages=[],
             barks=[t - 0.08 for t in bark_times()], drag=(SC['big'][0], SC['old'][0]),
             orn=SC['twist'][0] + t_drop0 - 0.38, sniffs=[SC['keep'][0] + 0.3 + 0.4 * k for k in range(5)],
             tilt=SC['twist'][0] + t_hop0 + 0.45, cuts=[SC[s][0] for s in ORDER[1:]])
    mus, sfx = music.make(TOTAL, M)
    n = mus.shape[1]; v = vo[:n]
    k = int(0.3 * MSR)
    act = np.convolve((np.abs(v) > 0.015).astype(float), np.ones(k) / k, 'same')
    duck_ = 1 - 0.55 * np.clip(act * 4, 0, 1)
    rms = lambda x: np.sqrt(np.mean(x[np.abs(x) > 1e-4] ** 2))
    mus *= 0.034 / rms(mus)
    mix = v[None] * 1.05 + mus * duck_ + sfx * (1 - 0.35 * np.clip(act * 4, 0, 1))
    mix *= 0.9 / np.percentile(np.abs(mix), 99.98)
    ax = np.abs(mix); mix = np.sign(mix) * np.where(ax < 0.8, ax, 0.8 + 0.18 * np.tanh((ax - 0.8) / 0.18))
    fi = int(0.02 * MSR); mix[:, :fi] *= np.linspace(0, 1, fi); mix[:, -fi:] *= np.linspace(1, 0, fi)
    print('rms voice/music/sfx', round(rms(v), 4), round(rms(mus * duck_), 4), round(rms(sfx), 4))
    sf.write(f'{BASE}/mix.wav', mix.T.astype(np.float32), MSR)
    spf = SR // FPS; out = {}
    for sp, x in spk.items():
        mo_ = np.array([np.sqrt(np.mean(x[f * spf:(f + 1) * spf] ** 2)) for f in range(NF + 2)])
        out[sp] = np.convolve(np.clip(mo_ / 0.06, 0, 1), [0.25, 0.5, 0.25], 'same')
    np.savez(f'{BASE}/mouth.npz', **out)

# ================= 2D overlays =================
FB = '/usr/share/fonts/opentype/inter/Inter-Black.otf'
if not os.path.exists(FB): FB = '/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf'
_fc = {}
def font(sz):
    if sz not in _fc: _fc[sz] = ImageFont.truetype(FB, sz)
    return _fc[sz]

caps = []
for m in meta:
    if m['i'] == 0: continue
    words = m['text'].split(); wts = []
    for w in words:
        wt = len(re.sub(r'\W', '', w)) + 2.5
        if w.endswith('...'): wt += 7
        elif w[-1] in '.?!': wt += 4
        elif w[-1] == ',': wt += 2.5
        wts.append(wt)
    tot = sum(wts); tc = m['start']; wl = []
    for w, wt in zip(words, wts):
        dt = m['dur'] * wt / tot; wl.append((w, tc, tc + dt)); tc += dt
    ch = []
    for j, wi in enumerate(wl):
        ch.append(wi)
        if len(ch) == 3 or re.search(r'[.?!,]$', wi[0]) or j == len(wl) - 1:
            caps.append(dict(sp=m['sp'], words=ch, t0=ch[0][1], t1=ch[-1][2])); ch = []
for i, c in enumerate(caps):
    c['end'] = min(c['t1'] + 0.35, caps[i + 1]['t0']) if i + 1 < len(caps) else c['t1'] + 0.5

def caption(img, tm):
    c = next((c for c in caps if c['t0'] <= tm < c['end']), None)
    if not c: return
    d = ImageDraw.Draw(img); sz = 94; f = font(sz)
    words = [w[0].upper().replace('...', '…') for w in c['words']]
    sp = f.getlength(' ') * 1.3; widths = [f.getlength(w) * 1.09 for w in words]
    lines = [[]]; lw = 0
    for k, wv in enumerate(widths):
        if lines[-1] and lw + sp + wv > 920: lines.append([]); lw = 0
        lw += (sp if lines[-1] else 0) + wv; lines[-1].append(k)
    pop = 1 + 0.12 * max(0, 1 - (tm - c['t0']) / 0.12)
    y0 = 1330 - (len(lines) - 1) * 56
    if c['sp'] in ('F', 'M'):
        tag = 'HER' if c['sp'] == 'F' else 'THE GOOD BOY'; tw = font(38).getlength(tag) / 2 + 34
        d.rounded_rectangle((540 - tw, y0 - 125, 540 + tw, y0 - 70), 28, fill=(215, 70, 130) if c['sp'] == 'F' else (225, 150, 40))
        d.text((540, y0 - 97), tag, font=font(38), fill=(255, 255, 255), anchor='mm')
    for li, line in enumerate(lines):
        tw = sum(widths[k] for k in line) + sp * (len(line) - 1); x = 540 - tw / 2; y = y0 + li * 114
        for k in line:
            w, a, b = c['words'][k]
            act = a <= tm < b or (k == len(words) - 1 and tm >= b)
            col = ((255, 222, 0) if c['sp'] == 'N' else (120, 235, 255)) if act else (255, 255, 255)
            s2 = int(sz * (1.08 * pop if act else 1))
            d.text((x + widths[k] / 2, y), words[k], font=font(s2), fill=col, stroke_width=10, stroke_fill=(0, 0, 0), anchor='mm')
            x += widths[k] + sp

def card(img, txt, age):
    d = ImageDraw.Draw(img); p = ease(age / 0.3); y = 250 - (1 - p) * 140
    w = font(56).getlength(txt) / 2 + 50
    d.rounded_rectangle((540 - w, y - 48, 540 + w, y + 48), 48, fill=(20, 20, 30), outline=(255, 255, 255), width=5)
    d.text((540, y), txt, font=font(56), fill=(255, 255, 255), anchor='mm')

def clock_txt(h):
    hh = int(h) % 24; mm = int((h % 1) * 60)
    return f"{(hh - 1) % 12 + 1}:{mm:02d} {'AM' if hh < 12 else 'PM'}"

def fit(txt, sz):
    while sz > 40 and font(sz).getlength(txt) > 960: sz -= 2
    return sz

def big(d, y, txt, sz, col=(255, 255, 255)):
    d.text((540, y), txt, font=font(sz), fill=col, stroke_width=13, stroke_fill=(0, 0, 0), anchor='mm')

def name_tag(d, cam):
    pos = np.array(cam['pos'], float); fw = np.array(cam['tgt'], float) - pos; fw /= np.linalg.norm(fw)
    rt = np.cross([0, 1, 0], fw); rt /= np.linalg.norm(rt); up = np.cross(fw, rt)
    fpx = (H / 2) / math.tan(math.radians(cam.get('fov', 50)) / 2)
    v = NAME_P - pos; z = v @ fw
    if z < 0.2: return
    x = W / 2 + fpx * (v @ rt) / z; y = H / 2 - fpx * (v @ up) / z
    w = fpx * 0.17 / z; sz = max(8, int(w / 3.4))
    d.text((x, y), 'PEPPER', font=font(sz), fill=(200, 40, 48), anchor='mm')

def _grade():
    x = np.arange(256) / 255.0
    sc = np.clip(x - 0.05 * np.sin(2 * np.pi * x), 0, 1)
    r = np.clip(sc * 1.02 + 0.005, 0, 1); g = sc; b = np.clip(sc * 0.96 + 0.03 * (1 - sc), 0, 1)
    lut = np.concatenate([r, g, b]) * 255
    yy, xx = np.mgrid[0:H, 0:W]; dx = (xx - W / 2) / (W / 2); dy = (yy - H / 2) / (H / 2)
    rr = np.sqrt(dx ** 2 * 0.85 + dy ** 2 * 0.65)
    v = np.clip(1 - 0.45 * np.clip(rr - 0.5, 0, None) ** 1.5, 0.5, 1)
    return [int(c) for c in lut], Image.fromarray((np.dstack([v] * 3) * 255).astype(np.uint8))
LUT, VIG = _grade()

CARDS = {'route': 'CHRISTMAS EVE'}

LAST_CAM = [None]
def shot(s, tm, lt, f):
    fr = Frame()
    cam, env, dof = FUN[s](fr, tm, lt, f)
    hh = 0.008
    cam['pos'] = tuple(np.array(cam['pos']) + hh * np.array((math.sin(tm * 1.1), 0.8 * math.sin(tm * 1.6 + 1), 0.5 * math.sin(tm * 0.8 + 2))))
    cam['tgt'] = tuple(np.array(cam['tgt']) + 1.6 * hh * np.array((math.sin(tm * 0.7 + 2), math.sin(tm * 0.9), 0)))
    snowfall(fr, cam, tm)
    LAST_CAM[0] = cam
    return render(fr, cam, env, W, H, ss=2, dof=dof)

def frame(f):
    tm = f / FPS
    s = scene_at(tm); lt = tm - SC[s][0]
    img = shot(s, tm, lt, f)
    cam = LAST_CAM[0]
    if False:
        prev = ORDER[ORDER.index(s) - 1]
        img = Image.blend(shot(prev, tm, tm - SC[prev][0], f), img, ease(lt / 0.5))
    img = ImageChops.multiply(img.point(LUT), VIG)
    d = ImageDraw.Draw(img)
    if s == 'hook':
        sc = 1 + 0.18 * max(0, 1 - (tm - 0.05) / 0.2) if tm > 0.05 else 1.18
        big(d, 250, 'IN THIS TOWN,', fit('IN THIS TOWN,', int(90 * sc))); big(d, 352, 'DOGS DELIVER THE PRESENTS', fit('DOGS DELIVER THE PRESENTS', int(90 * sc)), (255, 222, 0))
    elif s in CARDS:
        card(img, CARDS[s], lt)
    caption(img, tm)
    return img

def init():
    z = np.load(f'{BASE}/mouth.npz')
    for k in z.files: MOUTHS[k] = z[k]
def frame_bytes(f): return frame(f).tobytes()

if __name__ == '__main__':
    print('total', round(TOTAL, 2), {k: [round(a, 2) for a in v] for k, v in SC.items()})
    if not os.path.exists(f'{BASE}/mouth.npz') or 'audio' in sys.argv or (len(sys.argv) > 1 and sys.argv[1] != 'preview'):
        build_audio()
    init()
    if len(sys.argv) > 1 and sys.argv[1] == 'preview':
        for tp in [float(x) for x in sys.argv[2].split(',')]:
            frame(int(tp * FPS)).resize((360, 640)).save(f'{BASE}/p_{tp:05.1f}.png')
        sys.exit()
    out = sys.argv[1]
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                           '-i', f'{BASE}/mix.wav', '-c:v', 'libx264', '-preset', 'medium', '-crf', '19', '-pix_fmt', 'yuv420p',
                           '-c:a', 'aac', '-b:a', '256k', '-ar', '48000', '-shortest', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
    with Pool(4, initializer=init) as pool:
        for i, b in enumerate(pool.imap(frame_bytes, range(NF), chunksize=4)):
            ff.stdin.write(b)
            if i % 300 == 0: print('frame', i, '/', NF, flush=True)
    ff.stdin.close(); ff.wait(); print('done', out)
