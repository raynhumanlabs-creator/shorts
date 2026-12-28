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
GAP = {0: 0.6, 1: 0.35, 2: 0.6, 3: 1.2, 4: 0.35, 5: 0.8, 6: 1.8, 7: 1.0, 8: 2.4}
t = 0.5
for m in meta:
    m['start'] = t; m['end'] = t + m['dur']; t = m['end'] + GAP.get(m['i'], 0.35)
TOTAL = t; NF = int(TOTAL * FPS)
L = {m['i']: m for m in meta}
ORDER = ['hook', 'hide', 'drag', 'tub', 'shake', 'towel', 'end']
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

# ================= the bathroom =================
TILE_A = (238, 240, 242); TILE_B = (214, 222, 228); WALL_T = (150, 200, 206); WALL_P = (238, 234, 226); FLOOR_C = (226, 230, 234)
def floor_tris():
    xs = np.linspace(-2, 2, 17); zs = np.linspace(-0.5, 4.2, 20)
    def cf(c):
        i = np.floor((c[:, 0] + 2) / 0.25).astype(int) + np.floor((c[:, 2] + 0.5) / 0.25).astype(int)
        return np.where((i % 2 == 0)[:, None], np.array(TILE_A)[None], np.array(TILE_B)[None]).astype(float)
    return grid(xs, zs, np.zeros((len(zs), len(xs))), cf)
TUB = (-1.7, 0.3, 3.4, 4.15); TUB_H = 0.55; TUB_IN = 0.12
def bathroom(fr, tm, towel_on_tub=False, foam=False):
    tr, cl = cache('bfloor', floor_tris); fr.tris(tr, cl, 0)
    for k in range(4):
        x0 = -2 + k
        bx(fr, x0, x0 + 1, 0, 1.2, 4.2, 4.3, WALL_T); bx(fr, x0, x0 + 1, 1.2, 2.6, 4.2, 4.3, WALL_P)
        bx(fr, x0, x0 + 1, 1.18, 1.24, 4.17, 4.2, (250, 250, 250), jit=0)
    for k in range(5):
        z0 = -0.5 + k * 0.94
        for sx in (-1, 1):
            xa, xb = (2.0, 2.1) if sx > 0 else (-2.1, -2.0)
            bx(fr, xa, xb, 0, 1.2, z0, z0 + 0.94, WALL_T); bx(fr, xa, xb, 1.2, 2.6, z0, z0 + 0.94, WALL_P)
    x0, x1, z0, z1 = TUB
    bx(fr, x0, x1, 0, TUB_H, z1 - 0.06, z1, (250, 250, 252)); bx(fr, x0, x1, 0, TUB_H, z0, z0 + 0.08, (250, 250, 252))
    bx(fr, x0, x0 + 0.08, 0, TUB_H, z0, z1, (250, 250, 252)); bx(fr, x1 - 0.08, x1, 0, TUB_H, z0, z1, (250, 250, 252))
    bx(fr, x0 + 0.08, x1 - 0.08, 0, TUB_IN, z0 + 0.08, z1 - 0.06, (232, 236, 240))
    fr.mesh(CYL6, C(T(-0.8, 0.55, 4.12), S(0.035, 0.25, 0.035)), (200, 205, 212), jit=0)
    fr.mesh(BOX, C(T(-0.8, 0.8, 4.02), S(0.05, 0.05, 0.22)), (200, 205, 212), jit=0)
    dk = C(T(0.05, TUB_H + 0.04, z0 + 0.04), Ry(-0.6))
    fr.mesh(ICO1, C(dk, S(0.07, 0.055, 0.085)), (250, 215, 50), jit=0.03)
    fr.mesh(ICO1, C(dk, T(0, 0.07, 0.04), S(0.045)), (250, 215, 50), jit=0.03)
    fr.mesh(BOX, C(dk, T(0, 0.065, 0.085), S(0.035, 0.015, 0.03)), (240, 130, 40), jit=0)
    fr.mesh(SHM, C(T(0.2, 0.003, 2.6), S(0.55, 0.002, 0.38)), (110, 160, 200), layer=1, jit=0.03, cull=False)
    bx(fr, 1.85, 1.9, 1.05, 1.09, 1.6, 2.6, (200, 205, 212), jit=0)
    bx(fr, 1.8, 1.86, 0.45, 1.08, 1.7, 2.5, (240, 150, 130), jit=0.02)
    bx(fr, -1.95, -1.9, 0.3, 2.0, 1.2, 1.9, (250, 250, 250), jit=0)
    bx(fr, -1.9, -1.86, 0.9, 1.7, 1.3, 1.8, (205, 225, 240), jit=0)
    if towel_on_tub:
        bx(fr, -1.0, -0.3, 0.0, TUB_H + 0.02, z0 - 0.06, z0 - 0.01, (90, 150, 210), jit=0.03)
        bx(fr, -1.0, -0.3, TUB_H - 0.01, TUB_H + 0.03, z0 - 0.06, z0 + 0.25, (90, 150, 210), jit=0.03)
    if foam:
        for i, (fx, fz, fs) in enumerate(FOAM):
            fr.mesh(ICO0, C(T(fx, 0.42 + 0.03 * math.sin(tm * 2 + i) + 0.1 * fs, fz), S(0.09 + 0.09 * fs)), (252, 252, 255), jit=0.03)
FOAM = [(RNG.uniform(-1.55, 0.15), RNG.uniform(3.5, 4.05), RNG.uniform(0, 1)) for _ in range(26)]

def env_bath():
    return dict(bg=(205, 212, 216), light=(0.3, 0.85, -0.45), lcol=(1.0, 0.98, 0.95), amb=0.62, dif=0.42, skyamb=(0.02, 0.02, 0.03))
CHOC = dict(fur=np.array((122, 80, 46)), ear=np.array((90, 58, 34)), snout=np.array((152, 106, 70)))
OWN = dict(shirt=(90, 150, 120), pants=(60, 60, 80), hair=(92, 60, 40))
def lab(fr, root, tm, **k):
    k.setdefault('seed', 0.9)
    return dog(fr, root, tm, **CHOC, **k)

# ================= scenes =================
MAT = np.array((0.2, 0, 2.55))
def sc_hook(fr, tm, lt, f):
    bathroom(fr, tm)
    tb = word_t(0, 'bath'); fz = ease((tm - tb + 0.05) / 0.12)
    shadow(fr, MAT[0], MAT[2], 0.3, 0.45, FLOOR_C, y=0.008)
    lab(fr, C(T(*MAT), Ry(math.pi)), tm, sit=False, wag=1.3 * (1 - fz), perk=0.5 - 1.3 * fz, sad=1.0 * fz, hpitch=-0.1)
    z = ease((tm - tb) / 0.2)
    cam = dict(pos=(0.25, 0.95 + 0.03 * z, 0.35 + 0.6 * z), tgt=(0.2, 0.72, 2.6), fov=50 - 6 * z)
    return cam, env_bath(), None

HIDE = np.array((-0.45, 0, 2.7))
def sc_hide(fr, tm, lt, f):
    bathroom(fr, tm)
    memo = tm >= L[2]['start'] - 0.2
    shadow(fr, HIDE[0], HIDE[2], 0.28, 0.4, FLOOR_C, y=0.008)
    Hm = lab(fr, C(T(*HIDE), Ry(math.pi)), tm, sit=True, hpitch=0.1, wag=2.2, perk=-0.3)
    fr.mesh(BOX, C(Hm, T(0, 0.03, 0.12), S(0.46, 0.36, 0.48)), (240, 150, 130), jit=0.03)
    fr.mesh(BOX, C(Hm, T(0, -0.2, 0.12), S(0.54, 0.08, 0.56)), (232, 140, 122), jit=0.03)
    if not memo:
        cam = dict(pos=(-0.35, 0.95, 1.05 + 0.15 * ease(lt / 2.0)), tgt=(-0.45, 0.72, 2.7), fov=50)
    else:
        cam = dict(pos=(0.55, 0.42, 1.65), tgt=(-0.42, 0.2, 2.95), fov=46)
    return cam, env_bath(), None

D_A = np.array((1.2, 0, 1.4)); D_B = np.array((0.1, 0, 2.75))
def sc_drag(fr, tm, lt, f):
    bathroom(fr, tm)
    full = np.linalg.norm(D_B - D_A); s = min(max(0.0, lt - 0.3) * 0.5, full)
    p = D_A + (D_B - D_A) * s / full; dirv = (D_B - D_A) / full
    yaw_d = math.atan2(*(-dirv)[[0, 2]])
    shadow(fr, p[0], p[2], 0.32, 0.5, FLOOR_C, y=0.008, yaw=yaw_d)
    lab(fr, C(T(*p), Ry(yaw_d + math.pi)), tm, lie=True, sad=1.0, hroll=0.25, hpitch=0.25, wag=0.0, perk=-0.6)
    o = p + dirv * 1.0
    shadow(fr, o[0], o[2], 0.3, 0.25, FLOOR_C, y=0.008)
    person(fr, C(T(*o), Ry(yaw_d)), tm, walk=1.0 if s < full else 0.0, phase=-s * 3.4, lean=-0.25, reach=0.55, reach2=0.55, headdown=0.2, **OWN)
    cam = dict(pos=(-1.6, 1.25, 0.55), tgt=(0.4, 0.7, 2.35), fov=54)
    return cam, env_bath(), None

TUBDOG = np.array((-0.72, TUB_IN, 3.78))
def sc_tub(fr, tm, lt, f):
    bathroom(fr, tm, foam=True)
    ts = L[5]['start']; k = ease((tm - ts) / 1.2)
    lab(fr, C(T(*TUBDOG), Ry(math.pi)), tm, sit=True, sad=1.0, perk=-0.7, hroll=0.15 * k, hpitch=0.05, wag=0.0)
    for i in range(3):
        y = 0.6 + ((tm * 0.35 + i * 0.33) % 1.0) * 0.8
        fr.mesh(ICO0, C(T(-0.95 + 0.4 * i, y, 3.6), S(0.035)), (235, 240, 250), jit=0)
    cam = dict(pos=(-0.62, 1.0, 1.95 + 0.25 * k), tgt=(-0.72, 0.98, 3.75), fov=46 - 3 * k)
    return cam, env_bath(), None

DROPS = np.random.RandomState(3).uniform(-1, 1, (60, 3))
OWN_S = np.array((0.45, 0, 3.15))
def sc_shake(fr, tm, lt, f):
    bathroom(fr, tm, foam=True)
    t0 = word_t(6, 'shares'); sh = 1.0 if t0 - 0.1 < tm < L[6]['end'] + 1.3 else 0.0
    rz = 0.32 * math.sin(tm * 34) * sh
    root = C(T(*TUBDOG), Ry(math.pi), T(0, 0.0, 0), Rz(rz))
    lab(fr, root, tm, sit=False, hyaw=0.25 * math.sin(tm * 34 + 1) * sh, perk=0.3, wag=1.0, sad=0.0)
    if sh:
        for i, (a, b, c) in enumerate(DROPS):
            age = ((tm - t0) * 2.2 + i / 60.0) % 1.0
            v = np.array((a * 2.2, 1.2 + abs(b) * 1.2, c * 1.4)); p0 = TUBDOG + np.array((0, 0.55, 0))
            p = p0 + v * age * 0.55 + np.array((0, -4.9 * (age * 0.55) ** 2, 0))
            if p[1] > 0.02: fr.mesh(ICO0, C(T(*p), S(0.022)), (170, 215, 245), jit=0, emit=True)
    wet = ease((tm - t0 - 0.2) / 0.3)
    shadow(fr, OWN_S[0], OWN_S[2], 0.3, 0.25, FLOOR_C, y=0.008)
    person(fr, C(T(*OWN_S), Ry(math.atan2(TUBDOG[0] - OWN_S[0], TUBDOG[2] - OWN_S[2]))), tm, reach=0.9 * wet, reach2=0.9 * wet, lean=-0.18 * wet, headdown=-0.15 * wet, **OWN)
    cam = dict(pos=(-0.32, 1.15, 0.6), tgt=(-0.28, 0.85, 3.55), fov=58)
    return cam, env_bath(), None

OWN_T = np.array((0.15, 0, 2.3)); TD = np.array((0.68, 0, 2.38))
def towel_dog(fr, tm, closed=False, look=0.0, sus=0.0, lean=0.0):
    root = C(T(*TD), Ry(math.pi), Rz(lean))
    Hm = lab(fr, root, tm, sit=True, closed=closed, hyaw=look, sad=0.5 * sus, wag=0.2)
    fr.mesh(BOX, C(root, T(0, 0.55, -0.06), Rx(-0.35), S(0.56, 0.62, 0.62)), (90, 150, 210), jit=0.04)
    fr.mesh(BOX, C(Hm, T(0, 0.14, -0.08), S(0.5, 0.26, 0.42)), (90, 150, 210), jit=0.04)
    fr.mesh(BOX, C(Hm, T(0, 0.27, -0.06), S(0.44, 0.06, 0.36)), (100, 160, 220), jit=0.04)
def sc_towel(fr, tm, lt, f):
    bathroom(fr, tm)
    tf = word_t(7, 'forgives'); cl = tm > tf
    shadow(fr, OWN_T[0], OWN_T[2] - 0.3, 0.4, 0.5, FLOOR_C, y=0.008)
    person(fr, C(T(*OWN_T), Ry(math.pi)), tm, sit=True, lean=0.1, headdown=0.2, hturn=-0.6, reach2=0.45, **OWN)
    shadow(fr, TD[0], TD[2], 0.3, 0.42, FLOOR_C, y=0.008)
    towel_dog(fr, tm, closed=cl, look=0.5 * ease((tm - tf + 0.2) / 0.4), lean=0.12 * ease((tm - tf) / 0.4))
    p_ = ease(lt / (SC['towel'][1] - SC['towel'][0]))
    cam = dict(pos=(0.42, 0.95, 0.0 + 0.3 * p_), tgt=(0.42, 0.6, 2.35), fov=50)
    return cam, env_bath(), None

def sc_end(fr, tm, lt, f):
    bathroom(fr, tm)
    person(fr, C(T(*OWN_T), Ry(math.pi)), tm, sit=True, lean=0.1, headdown=0.2, hturn=-0.6, reach2=0.45, **OWN)
    tu = word_t(8, 'until'); se = ease((tm - tu + 0.1) / 0.3)
    towel_dog(fr, tm, closed=False, look=-0.7 * se, sus=se, lean=0.12 * (1 - se))
    cam = dict(pos=(0.7, 0.95, 0.85), tgt=(0.66, 0.88, 2.35), fov=44)
    return cam, env_bath(), None

FUN = dict(hook=sc_hook, hide=sc_hide, drag=sc_drag, tub=sc_tub, shake=sc_shake, towel=sc_towel, end=sc_end)


# ================= audio =================
def build_audio():
    import music_bath as music
    MSR = music.SR
    N = int(TOTAL * SR) + SR
    spk = {'F': np.zeros(N), 'M': np.zeros(N)}; vo = np.zeros(int(TOTAL * MSR) + MSR)
    for m in meta:
        a, _ = sf.read(f"{BASE}/vo/{m['i']:02d}.wav"); s0 = int(m['start'] * SR)
        if m['sp'] in spk: spk[m['sp']][s0:s0 + len(a)] += a
        n2 = int(round(len(a) * MSR / SR)); a2 = np.fft.irfft(np.fft.rfft(a), n2) * (n2 / len(a))
        i0 = int(m['start'] * MSR); vo[i0:i0 + n2] += a2[:len(vo) - i0]
    M = dict(scratch=word_t(0, 'bath'), tub=SC['tub'][0], shake=SC['shake'][0], towel=SC['towel'][0], loop=L[8]['end'] + 0.3,
             wag=L[2]['start'] + 0.2, drag=(SC['drag'][0] + 0.3, SC['tub'][0] - 0.2), spray=(word_t(6, 'shares') - 0.1, L[6]['end'] + 1.3),
             squeak=L[5]['end'] + 0.2, cuts=[SC[s][0] for s in ORDER[1:]])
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

CARDS = {}

LAST_CAM = [None]
def shot(s, tm, lt, f):
    fr = Frame()
    cam, env, dof = FUN[s](fr, tm, lt, f)
    hh = 0.008
    cam['pos'] = tuple(np.array(cam['pos']) + hh * np.array((math.sin(tm * 1.1), 0.8 * math.sin(tm * 1.6 + 1), 0.5 * math.sin(tm * 0.8 + 2))))
    cam['tgt'] = tuple(np.array(cam['tgt']) + 1.6 * hh * np.array((math.sin(tm * 0.7 + 2), math.sin(tm * 0.9), 0)))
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
        big(d, 250, 'YOUR DOG VS.', fit('YOUR DOG VS.', int(92 * sc))); big(d, 362, 'THE BATH', fit('THE BATH', int(118 * sc)), (255, 222, 0))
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
