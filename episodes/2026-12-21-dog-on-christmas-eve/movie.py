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
GAP = {0: 0.45, 1: 0.45, 2: 0.9, 3: 0.3, 4: 1.15, 5: 0.9, 6: 1.4, 7: 2.9}
t = 0.5
for m in meta:
    m['start'] = t; m['end'] = t + m['dur']; t = m['end'] + GAP.get(m['i'], 0.35)
TOTAL = t; NF = int(TOTAL * FPS)
L = {m['i']: m for m in meta}
ORDER = ['hook', 'guard', 'sock', 'cookie', 'toy', 'end']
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

T_CHOMP = [L[4]['end'] + 0.12 + 0.26 * k for k in range(4)]
T_MILK = word_t(5, 'milk') + 0.1

# ================= helpers =================
SHM = _cyl(16)
FLOOR = (176, 124, 84)
def shadow(fr, x, z, rx, rz, gcol, y=0.006, yaw=0.0, scale=1.0):
    g = np.array(gcol, float); sc = max(0.4, scale)
    fr.mesh(SHM, C(T(x, y, z), Ry(yaw), S(rx * 1.35 * sc, 0.002, rz * 1.35 * sc)), g * 0.8, layer=2, jit=0, cull=False)
    fr.mesh(SHM, C(T(x, y + 0.002, z), Ry(yaw), S(rx * sc, 0.002, rz * sc)), g * (0.58 + 0.2 * (1 - scale)), layer=3, jit=0, cull=False)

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

def car(fr, x, z, col, d=1):
    R = C(T(x, 0, z), Ry(0 if d > 0 else math.pi))
    fr.mesh(BOX, C(R, T(0, 0.55, 0), S(3.8, 0.6, 1.7)), col, jit=0.02)
    fr.mesh(BOX, C(R, T(-0.2, 1.05, 0), S(2.0, 0.5, 1.5)), np.array(col) * 0.9, jit=0.02)
    fr.mesh(BOX, C(R, T(-0.2, 1.05, 0), S(1.9, 0.38, 1.52)), (60, 80, 100), jit=0)
    for wx in (-1.2, 1.2):
        for wz in (-0.8, 0.8): fr.mesh(CYL8, C(R, T(wx, 0.33, wz - 0.1 * np.sign(wz)), Rx(math.pi / 2), S(0.33, 0.2, 0.33)), (30, 30, 32))

# --------- the living room ---------
def floor_tris():
    xs = np.linspace(-4, 4, 41); zs = np.linspace(-3, 4.9, 33)
    def cf(c):
        col = np.floor((c[:, 0] + 4) / 0.2).astype(int)
        base = np.array(FLOOR)[None] * (1 + 0.06 * np.sin(col * 2.3)[:, None] + np.random.RandomState(1).uniform(-0.03, 0.03, (len(c), 1)))
        return base
    return grid(xs, zs, np.zeros((len(zs), len(xs))), cf)
def outside_tris(col=(95, 165, 70)):
    xs = np.linspace(-30, 30, 25); zs = np.linspace(5.1, 30, 14)
    return grid(xs, zs, np.random.RandomState(2).uniform(-0.03, 0.03, (len(zs), len(xs))), lambda c: np.array(col)[None] * (1 + np.random.RandomState(3).uniform(-0.05, 0.05, (len(c), 1))))
_cache2 = {}
def cache(k, fn):
    if k not in _cache2: _cache2[k] = fn()
    return _cache2[k]

WALL = (236, 222, 200)
def wallbox(fr, x0, x1, y0, y1, z0=4.9, z1=5.1, col=WALL):
    fr.mesh(BOX, C(T((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), S(x1 - x0, y1 - y0, z1 - z0)), col, jit=0.01)

def sun_patch(fr, sdir, inten, warm):
    if inten <= 0.01: return
    s = np.array(sdir, float); s /= np.linalg.norm(s)
    pts = []
    for x, y in ((-3.0, 0.9), (-1.6, 0.9), (-1.6, 2.2), (-3.0, 2.2)):
        tt = y / -s[1]; p = np.array((x, y, 4.9)) + tt * s; pts.append((p[0], 0.004, p[2]))
    pts = np.array(pts)
    col = np.array(FLOOR) * (1 + 0.45 * inten) * np.array(warm)
    fr.tris(np.array([[pts[0], pts[1], pts[2]], [pts[0], pts[2], pts[3]]]), np.array([col, col]), layer=1)

def room(fr, tm, door=0.0, lamp=False, clock_h=8.0, sun=((0.2, -0.85, -0.45), 0.8, (1.0, 0.95, 0.85)), mailman_x=None, cars=(), closet=None, mirror=False, stairs=False, xmas=False, snow=False):
    tr, cl = cache('floor', floor_tris); fr.tris(tr, cl, 0)
    tr, cl = cache('snow', lambda: outside_tris((236, 240, 248))) if snow else cache('out', outside_tris); fr.tris(tr, cl, 0)
    fr.mesh(BOX, C(T(0, 0.01, 7.0), S(60, 0.04, 1.6)), (205, 200, 195), layer=0, jit=0.02)
    fr.mesh(BOX, C(T(0, 0.0, 9.6), S(60, 0.04, 3.6)), (70, 72, 80), layer=0, jit=0.02)
    fr.mesh(BOX, C(T(0, 0.01, 12.2), S(60, 0.04, 1.6)), (205, 200, 195), layer=0, jit=0.02)
    for x, wc, rc in ((-6, (240, 210, 170), (150, 70, 60)), (0.5, (200, 215, 235), (80, 90, 120)), (7, (235, 225, 190), (130, 80, 60))):
        house2(fr, x, 15.5, wc, rc, math.pi)
    for x, z, s in ((-3, 13.2, 1.2), (4, 13.4, 1.3), (-9, 6.5, 1.4), (9, 6.5, 1.5)): tree2(fr, x, z, s)
    for cx, ccol in cars: car(fr, cx, 9.0, ccol)
    if mailman_x is not None:
        person(fr, C(T(mailman_x, 0, 7.0), Ry(math.pi / 2)), tm, shirt=(70, 100, 170), pants=(45, 60, 110), walk=1.0, phase=mailman_x * 3.6,
               cap=(40, 65, 140), bag=True, hturn=MAIL_TURN[0])
    # back wall with window (x -3..-1.6) and door (x 0.9..1.9)
    wallbox(fr, -4.0, -3.0, 0, 2.85); wallbox(fr, -3.0, -1.6, 0, 0.9); wallbox(fr, -3.0, -1.6, 2.2, 2.85)
    wallbox(fr, -1.6, 0.9, 0, 2.85); wallbox(fr, 0.9, 1.9, 2.1, 2.85)
    if mirror:
        wallbox(fr, 1.9, 2.4, 0, 2.85); wallbox(fr, 3.4, 4.0, 0, 2.85); wallbox(fr, 2.4, 3.4, 1.45, 2.85)
    else:
        wallbox(fr, 1.9, 4.0, 0, 2.85)
    for x0, x1, y0, y1 in ((-3.05, -1.55, 0.86, 0.92), (-3.05, -1.55, 2.18, 2.24), (-3.05, -2.99, 0.9, 2.2), (-1.61, -1.55, 0.9, 2.2), (-2.33, -2.27, 0.9, 2.2), (-3.0, -1.6, 1.52, 1.58)):
        wallbox(fr, x0, x1, y0, y1, 4.86, 4.95, (250, 250, 248))
    fr.mesh(BOX, C(T(-2.3, 0.88, 4.78), S(1.6, 0.05, 0.28)), (250, 250, 248), jit=0)
    for x0, x1, y0, y1 in ((0.84, 0.9, 0, 2.15), (1.9, 1.96, 0, 2.15), (0.84, 1.96, 2.1, 2.16)):
        wallbox(fr, x0, x1, y0, y1, 4.86, 4.95, (250, 250, 248))
    dm = C(T(1.9, 0, 4.97), Ry(door), T(-0.5, 1.05, 0))
    fr.mesh(BOX, C(dm, S(1.0, 2.1, 0.06)), (150, 95, 60), jit=0.02)
    for yy in (0.55, 1.5): fr.mesh(BOX, C(dm, T(0, yy - 1.05, -0.035), S(0.75, 0.7, 0.02)), (138, 86, 54), jit=0)
    fr.mesh(ICO0, C(dm, T(-0.4, 0.0, -0.06), S(0.04)), GOLD, jit=0)
    for k in range(8):
        z0 = -3.0 + k * 1.0; z1 = z0 + 1.0
        wallbox(fr, -4.1, -3.9, 0, 2.85, z0, z1, (230, 214, 192))
        if closet is None or z0 != 1.0: wallbox(fr, 3.9, 4.1, 0, 2.85, z0, z1, (230, 214, 192))
    if closet is not None:
        wallbox(fr, 3.9, 4.1, 2.1, 2.85, 1.0, 2.0, (230, 214, 192)); wallbox(fr, 3.9, 4.1, 0, 2.1, 1.0, 1.1, (230, 214, 192)); wallbox(fr, 3.9, 4.1, 0, 2.1, 1.9, 2.0, (230, 214, 192))
        wallbox(fr, 4.1, 4.9, 0, 2.85, 0.95, 1.05, (55, 48, 45)); wallbox(fr, 4.1, 4.9, 0, 2.85, 1.95, 2.05, (55, 48, 45))
        wallbox(fr, 4.75, 4.85, 0, 2.85, 1.0, 2.0, (45, 40, 38)); wallbox(fr, 4.1, 4.85, 2.2, 2.3, 1.0, 2.0, (60, 52, 48))
        for zz in (1.02, 1.98): wallbox(fr, 3.85, 3.92, 0, 2.15, zz - 0.04, zz + 0.04, (250, 250, 248))
        wallbox(fr, 3.85, 3.92, 2.1, 2.16, 1.0, 2.0, (250, 250, 248))
        dm2 = C(T(3.95, 0, 1.9), Ry(closet), T(0, 1.05, -0.4))
        fr.mesh(BOX, C(dm2, S(0.05, 2.08, 0.8)), (245, 240, 232), jit=0.02)
        for yy in (0.55, 1.5): fr.mesh(BOX, C(dm2, T(-0.03, yy - 1.05, 0), S(0.02, 0.7, 0.6)), (232, 226, 218), jit=0)
        fr.mesh(ICO0, C(dm2, T(-0.05, 0.0, -0.32), S(0.035)), (190, 190, 195), jit=0)
    for cx in range(-4, 4):
        for cz in range(-3, 5):
            fr.mesh(BOX, C(T(cx + 0.5, 2.88, cz + 0.55), S(1.02, 0.06, 1.12)), (245, 240, 232), jit=0)
    segs = [(-3.9 + k, -2.9 + k, 4.84, 4.9) for k in range(8)]
    segs += [(-3.9, -3.84, -3.0 + k, -2.0 + k) for k in range(8)] + [(3.84, 3.9, -3.0 + k, -2.0 + k) for k in range(8)]
    for x0, x1, z0, z1 in segs:
        fr.mesh(BOX, C(T((x0 + x1) / 2, 0.06, (z0 + z1) / 2), S(x1 - x0, 0.12, z1 - z0)), (250, 248, 244), jit=0)
    # rug + sunlight on the floor
    fr.mesh(SHM, C(T(0.2, 0.002, 2.3), S(1.7, 0.002, 1.15)), (165, 85, 80), layer=1, jit=0.04, cull=False)
    sun_patch(fr, *sun)
    # couch against the left wall
    teal = (62, 118, 128)
    fr.mesh(BOX, C(T(-3.4, 0.22, 2.2), S(0.95, 0.44, 2.3)), teal, jit=0.03)
    for zc in (1.65, 2.75): fr.mesh(BOX, C(T(-3.32, 0.5, zc), S(0.82, 0.16, 1.08)), np.array(teal) * 1.08, jit=0.04)
    fr.mesh(BOX, C(T(-3.78, 0.78, 2.2), S(0.25, 0.8, 2.3)), np.array(teal) * 0.95, jit=0.03)
    for zc in (0.98, 3.42): fr.mesh(BOX, C(T(-3.4, 0.6, zc), S(0.95, 0.36, 0.22)), np.array(teal) * 0.9, jit=0.03)
    fr.mesh(BOX, C(T(-3.55, 0.78, 1.3), Rz(-0.2), S(0.12, 0.38, 0.38)), (240, 200, 90), jit=0.03)
    # wall art above the couch
    for zc, ac in ((1.6, (90, 140, 200)), (2.8, (230, 140, 90))):
        fr.mesh(BOX, C(T(-3.88, 1.75, zc), S(0.04, 0.6, 0.8)), (60, 50, 45), jit=0)
        fr.mesh(BOX, C(T(-3.86, 1.75, zc), S(0.04, 0.5, 0.7)), ac, jit=0.05)
    # ottoman under the window, plant, lamp, shoes
    fr.mesh(BOX, C(T(-2.3, 0.25, 4.3), S(0.7, 0.5, 1.0)), (150, 110, 160), jit=0.03)
    px = 0.0 if mirror else 3.3
    if not xmas:
        fr.mesh(CYL8, C(T(px, 0, 4.4), S(0.22, 0.38, 0.22)), (200, 110, 80))
        for k in range(5): fr.mesh(ICO0, C(T(px + 0.12 * math.cos(k * 1.3), 0.6 + 0.12 * k, 4.4 + 0.12 * math.sin(k * 1.3)), S(0.18, 0.22, 0.18)), (70, 140, 70))
    lx = -1.0 if mirror else (3.2 if xmas else 2.6)
    fr.mesh(CYL6, C(T(lx, 0, 4.4), S(0.03, 1.6, 0.03)), (50, 50, 55))
    fr.mesh(CONE6, C(T(lx, 1.45, 4.4), S(0.25, 0.32, 0.25)), (255, 214, 150) if lamp else (235, 225, 205), jit=0, emit=lamp)
    fr.mesh(BOX, C(T(0.6, 0.04, 4.6), S(0.12, 0.08, 0.28)), (60, 60, 70)); fr.mesh(BOX, C(T(0.4, 0.04, 4.55), S(0.12, 0.08, 0.28)), (60, 60, 70))
    # bowl
    if not stairs and not xmas:
        fr.mesh(CYL8, C(T(2.9, 0, 1.0), S(0.18, 0.08, 0.18)), (230, 80, 80)); fr.mesh(CYL8, C(T(2.9, 0.08, 1.0), S(0.14, 0.004, 0.14)), (120, 70, 40), jit=0)
    # wall clock between window and door
    if xmas: return
    cz = 4.86
    fr.mesh(SHM, C(T(-0.35, 1.95, cz), Rx(math.pi / 2), S(0.33, 0.04, 0.33)), (40, 40, 45), jit=0)
    fr.mesh(SHM, C(T(-0.35, 1.95, cz - 0.02), Rx(math.pi / 2), S(0.29, 0.04, 0.29)), (252, 250, 245), jit=0)
    for k in range(12):
        a = k / 12 * 2 * math.pi
        fr.mesh(BOX, C(T(-0.35 + 0.24 * math.sin(a), 1.95 + 0.24 * math.cos(a), cz - 0.045), Rz(-a), S(0.012, 0.04, 0.005)), (40, 40, 45), jit=0)
    ah = (clock_h % 12) / 12 * 2 * math.pi; am = (clock_h % 1) * 2 * math.pi
    for a, ln, w in ((ah, 0.15, 0.025), (am, 0.23, 0.016)):
        fr.mesh(BOX, C(T(-0.35, 1.95, cz - 0.055), Rz(-a), T(0, ln / 2, 0), S(w, ln, 0.006)), (30, 30, 35), jit=0)

MAIL_TURN = [0.0]
OWNER = dict(shirt=(70, 110, 190), pants=(55, 60, 85), hair=(60, 40, 28))

def env_room(name):
    if name == 'day':
        return dict(sky=[(0, (70, 150, 230)), (1, (200, 230, 250))], fog=(205, 228, 245), dens=0.012, light=(0.4, 0.8, -0.45),
                    lcol=(1.0, 0.98, 0.94), amb=0.56, dif=0.5, skyamb=(0.04, 0.04, 0.06), under=(160, 112, 76))
    if name == 'gold':
        return dict(sky=[(0, (70, 80, 150)), (0.6, (235, 140, 100)), (1, (255, 200, 130))], fog=(240, 170, 120), dens=0.014, light=(0.4, 0.7, -0.45),
                    lcol=(1.0, 0.85, 0.66), amb=0.52, dif=0.5, skyamb=(0.08, 0.05, 0.08), under=(160, 112, 76))
    if name == 'eve':
        return dict(sky=[(0, (20, 22, 50)), (0.6, (70, 60, 100)), (1, (150, 100, 110))], fog=(90, 75, 100), dens=0.02, light=(0.5, 0.6, -0.5),
                    lcol=(1.0, 0.78, 0.55), amb=0.5, dif=0.48, skyamb=(0.06, 0.04, 0.06), under=(150, 104, 70))
def mix_env(a, b, p):
    A, B = env_room(a), env_room(b); out = dict(A)
    for k in ('fog', 'light', 'lcol', 'skyamb', 'under'): out[k] = tuple(lerp(A[k], B[k], p))
    for k in ('dens', 'amb', 'dif'): out[k] = A[k] + (B[k] - A[k]) * p
    sa, sb = A['sky'], B['sky']
    if len(sa) != len(sb): sa = [sa[0], (0.6, tuple(lerp(sa[0][1], sa[1][1], 0.6))), sa[1]]
    if len(sb) != len(sa): sb = [sb[0], (0.6, tuple(lerp(sb[0][1], sb[1][1], 0.6))), sb[1]]
    out['sky'] = [(x[0], tuple(lerp(x[1], y[1], p))) for x, y in zip(sa, sb)]
    return out




# ================= Christmas props =================
MOUTH = None
def mo(f): return float(MOUTH[min(f, len(MOUTH) - 1)])
PEP_FUR = np.array((132, 124, 120)); PEP_EAR = np.array((78, 70, 68)); PEP_SNOUT = np.array((228, 220, 208))
def pepper(fr, root, tm, f=None, **k):
    if f is not None: k.setdefault('mo', 0.55 * mo(f))
    k.setdefault('seed', 1.1)
    return dog(fr, root, tm, fur=PEP_FUR, ear=PEP_EAR, snout=PEP_SNOUT, head=1.05, **k)

TREE = np.array((-1.3, 0, 3.95))
CONES = [(0.3, 1.0, 0.8), (0.85, 0.85, 0.62), (1.35, 0.75, 0.42)]
def cone_pt(k, a, fh, out=1.04):
    yb, hc, r = CONES[k]; rr = r * (1 - fh) * out
    return np.array((rr * math.sin(a), yb + fh * hc, rr * math.cos(a)))
ORN_COL = [(215, 40, 50), (240, 190, 60), (60, 110, 210), (220, 220, 230)]
ORNS = [(k, a, fh) for k, n in ((0, 9), (1, 7), (2, 5)) for a, fh in [(2 * math.pi * j / n + k * 0.5, 0.35 + 0.25 * (j % 2)) for j in range(n)]]
LIGHTS = [(k, 2 * math.pi * j / 11 + k * 1.1 + 0.3 * j, 0.12 + 0.55 * ((j * 7) % 11) / 11) for k in range(3) for j in range(11)]
LCOL = [(255, 90, 80), (255, 210, 90), (110, 200, 255), (130, 255, 140)]
def xmas_tree(fr, R, tm, deco=True, skip_orn=None):
    fr.mesh(CYL8, C(R, S(0.26, 0.22, 0.26)), (170, 40, 45), jit=0.02)
    fr.mesh(CYL6, C(R, S(0.07, 0.4, 0.07)), (100, 68, 42))
    for k, (yb, hc, r) in enumerate(CONES):
        fr.mesh(CONE6, C(R, T(0, yb, 0), Ry(k * 0.4), S(r, hc, r)), np.array((40, 110, 60)) * (1 + 0.08 * k), jit=0.06)
    if not deco: return
    for i, (k, a, fh) in enumerate(ORNS):
        if i == skip_orn: continue
        fr.mesh(ICO0, C(R, T(*cone_pt(k, a, fh)), S(0.055)), ORN_COL[i % 4], jit=0.05)
    for i, (k, a, fh) in enumerate(LIGHTS):
        on = 0.55 + 0.45 * math.sin(tm * 2.6 + i * 1.7)
        c = np.array(LCOL[i % 4]) * (0.45 + 0.55 * on)
        fr.mesh(BOX, C(R, T(*cone_pt(k, a, fh, 1.07)), S(0.035)), c, jit=0, emit=True)
    for rot in (0, math.pi / 4):
        fr.mesh(BOX, C(R, T(0, 2.17, 0), Rz(rot), S(0.15, 0.15, 0.03)), (255, 215, 90), jit=0, emit=True)

ORN_I = 2
ORN_P = TREE + cone_pt(*ORNS[ORN_I])
def env_day():
    e = env_room('day'); e['under'] = FLOOR; return e
def env_cozy():
    e = env_room('eve'); e['under'] = FLOOR
    e.update(lcol=(1.0, 0.94, 0.86), amb=0.54, dif=0.45, fog=(120, 110, 120))
    e['sky'] = [(0, (14, 16, 40)), (0.6, (34, 38, 75)), (1, (60, 62, 100))]
    return e
def env_xmas_morning():
    e = env_room('day'); e['under'] = FLOOR
    e.update(sky=[(0, (150, 175, 210)), (1, (225, 232, 242))], fog=(225, 230, 240), lcol=(1.0, 0.96, 0.92), amb=0.58)
    return e
SUN_DAY = ((0.2, -0.85, -0.45), 0.8, (1.0, 0.95, 0.85)); NO_SUN = ((0.3, -0.6, -0.7), 0.0, (1, 1, 1))

# ================= Christmas Eve props =================
def mantel3(fr):
    bx_ = lambda x0, x1, y0, y1, z0, z1, col, **k: fr.mesh(BOX, C(T((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), S(x1 - x0, y1 - y0, z1 - z0)), col, **k)
    bx_(-0.3, 0.55, 1.33, 1.39, 4.7, 4.9, (120, 82, 56), jit=0)
    for k in range(8): fr.mesh(ICO0, C(T(-0.26 + 0.11 * k, 1.43, 4.8), S(0.07, 0.05, 0.06)), (50, 120, 60), jit=0.1)
    for x in (-0.22, 0.48):
        bx_(x - 0.025, x + 0.025, 1.39, 1.53, 4.78, 4.83, (245, 240, 230), jit=0)
        fr.mesh(ICO0, C(T(x, 1.56, 4.805), S(0.018, 0.03, 0.018)), (255, 200, 100), jit=0, emit=True)
    for x, s, col in ((-0.12, 1.1, (200, 40, 48)), (0.15, 0.95, (40, 120, 70)), (0.38, 0.42, (200, 40, 48))):
        top = 1.33
        bx_(x - 0.1 * s, x + 0.1 * s, top - 0.13 * s, top, 4.76, 4.86, (250, 248, 244), jit=0.02)
        bx_(x - 0.085 * s, x + 0.085 * s, top - 0.44 * s, top - 0.13 * s, 4.77, 4.85, col, jit=0.03)
        bx_(x - 0.085 * s, x + 0.16 * s, top - 0.5 * s, top - 0.35 * s, 4.77, 4.85, col, jit=0.03)
        bx_(x + 0.12 * s, x + 0.18 * s, top - 0.5 * s, top - 0.35 * s, 4.765, 4.855, (250, 248, 244), jit=0)
        bx_(x - 0.01, x + 0.01, top, top + 0.03, 4.8, 4.82, (240, 200, 80), jit=0)

BOXP = np.array((-0.75, 0, 3.5))
GIFTS = [((-0.75, 3.5), (0.42, 0.28, 0.36), (60, 130, 190), (250, 210, 80)), ((-0.28, 3.62), (0.3, 0.22, 0.3), (60, 150, 90), (220, 50, 60)),
         ((-1.12, 3.15), (0.34, 0.26, 0.3), (210, 60, 70), (250, 240, 235))]
def gifts(fr):
    for (x, z), (w, h, d), col, rib in GIFTS:
        fr.mesh(BOX, C(T(x, h / 2, z), S(w, h, d)), col, jit=0.02)
        fr.mesh(BOX, C(T(x, h / 2, z), S(0.05, h + 0.005, d + 0.005)), rib, jit=0)
        fr.mesh(BOX, C(T(x, h / 2, z), S(w + 0.005, h + 0.005, 0.05)), rib, jit=0)
        for sx in (-1, 1): fr.mesh(ICO0, C(T(x + sx * 0.045, h + 0.02, z), S(0.05, 0.035, 0.035)), rib, jit=0)

TBL = np.array((0.55, 0, 3.55))
COOK = [(-0.06, -0.05), (0.05, -0.06), (0.0, 0.05), (-0.07, 0.04)]
def cookie_table(fr, tm):
    fr.mesh(CYL6, C(T(TBL[0], 0, TBL[2]), S(0.04, 0.3, 0.04)), (120, 82, 56))
    fr.mesh(CYL8, C(T(TBL[0], 0.0, TBL[2]), S(0.16, 0.02, 0.16)), (110, 75, 50), jit=0)
    fr.mesh(CYL8, C(T(TBL[0], 0.3, TBL[2]), S(0.27, 0.03, 0.27)), (150, 104, 70), jit=0.02)
    fr.mesh(CYL8, C(T(TBL[0] - 0.04, 0.33, TBL[2]), S(0.15, 0.012, 0.15)), (250, 250, 248), jit=0)
    for k, (dx, dz) in enumerate(COOK):
        if tm >= T_CHOMP[k]: continue
        fr.mesh(CYL8, C(T(TBL[0] - 0.04 + dx, 0.342, TBL[2] + dz), S(0.045, 0.012, 0.045)), (190, 140, 80), jit=0.03)
        fr.mesh(BOX, C(T(TBL[0] - 0.04 + dx + 0.01, 0.356, TBL[2] + dz), S(0.012, 0.004, 0.012)), (70, 40, 25), jit=0)
    tip = ease((tm - T_MILK) / 0.25)
    G = C(T(TBL[0] + 0.13, 0.33, TBL[2] - 0.05), Rz(tip * 1.45), T(0, 0.06, 0))
    fr.mesh(CYL8, C(G, T(0, -0.06, 0), S(0.04, 0.12, 0.04)), (245, 245, 250), jit=0)
    if tm > T_MILK + 0.1:
        r = 0.05 + 0.08 * ease((tm - T_MILK - 0.1) / 0.6)
        fr.mesh(CYL8, C(T(TBL[0] + 0.03, 0.332, TBL[2] - 0.05), S(r, 0.004, r * 0.8)), (250, 250, 252), jit=0)

def bone(fr, M):
    fr.mesh(BOX, C(M, S(0.17, 0.045, 0.045)), (210, 45, 55), jit=0.02)
    for sx in (-1, 1):
        for sz in (-1, 1): fr.mesh(ICO0, C(M, T(sx * 0.085, 0, sz * 0.022), S(0.034)), (210, 45, 55), jit=0.02)

def xroom(fr, tm):
    room(fr, tm, lamp=True, clock_h=23.9, sun=NO_SUN, xmas=True, snow=True)
    mantel3(fr); xmas_tree(fr, C(T(*TREE)), tm); gifts(fr); cookie_table(fr, tm)
def env_eve():
    e = env_cozy(); e['sky'] = [(0, (10, 12, 34)), (0.6, (26, 30, 62)), (1, (44, 48, 86))]; return e

# ================= scenes =================
G_P = np.array((-0.45, 0, 2.85))
def corg(fr, root, tm, f, **k):
    k.setdefault('seed', 0.4)
    return corgi(fr, root, tm, **k)
def guard_shot(fr, tm, f, look=0.0, scheme=0.5, perk=0.0):
    xroom(fr, tm)
    yaw = math.atan2(0.6, -1.5)
    shadow(fr, G_P[0], G_P[2], 0.24, 0.36, FLOOR)
    corg(fr, C(T(*G_P), Ry(yaw)), tm, f, pose='sit', hyaw=look, scheme=scheme, ears_back=-0.2 * perk, wag=0.15)

def sc_hook(fr, tm, lt, f):
    guard_shot(fr, tm, f, look=0.35 * math.sin(tm * 1.6), scheme=0.45)
    p = ease(lt / (SC['hook'][1] - SC['hook'][0]))
    cam = dict(pos=(0.15 - 0.1 * p, 0.66, 1.1 + 0.25 * p), tgt=(-0.48, 0.62, 3.4), fov=50)
    return cam, env_eve(), None

def sc_guard(fr, tm, lt, f):
    sv = ease((tm - word_t(1, 'very') + 0.1) / 0.3)
    guard_shot(fr, tm, f, look=0.45 * math.sin(tm * 2.4) * (1 - sv), scheme=0.5 + 0.4 * sv, perk=sv)
    p = ease(lt / (SC['guard'][1] - SC['guard'][0]))
    cam = dict(pos=(-0.08, 0.74, 1.55 + 0.15 * p), tgt=(-0.45, 0.7, 2.85), fov=44)
    return cam, env_eve(), None

S_DOG = np.array((0.12, 0, 4.18))
def sc_sock(fr, tm, lt, f):
    xroom(fr, tm)
    tr = word_t(2, 'rude') - 0.15
    if tm < tr:
        shadow(fr, S_DOG[0], S_DOG[2], 0.24, 0.36, FLOOR)
        corg(fr, C(T(*S_DOG)), tm, f, pose='sit', hpitch=-0.75, hyaw=0.25 * math.sin(tm * 1.3), wag=0.4)
        p = ease(lt / (tr - SC['sock'][0]))
        cam = dict(pos=(0.45 + 0.05 * p, 1.0, 2.95), tgt=(-0.14 + 0.5 * p, 1.02, 4.8), fov=40)
    else:
        shadow(fr, S_DOG[0], S_DOG[2], 0.24, 0.36, FLOOR)
        corg(fr, C(T(*S_DOG), Ry(math.pi + 0.15)), tm, f, pose='sit', scheme=-0.7, ears_back=0.7, hpitch=0.12, wag=0.0)
        cam = dict(pos=(0.32, 0.6, 3.05), tgt=(0.13, 0.66, 4.25), fov=44)
    return cam, env_eve(), None

C_A = np.array((1.6, 0, 3.4)); C_B = np.array((0.98, 0, 3.55))
def sc_cookie(fr, tm, lt, f):
    xroom(fr, tm)
    full = np.linalg.norm(C_B - C_A); s = min(max(0.0, lt - 0.2) * 0.7, full); p = C_A + (C_B - C_A) * s / full; moving = 0 < s < full
    chomp = 0.0
    for t in T_CHOMP:
        x = (tm - t + 0.12) / 0.3
        if 0 < x < 1: chomp = max(chomp, math.sin(math.pi * x))
    lick = 0.5 + 0.5 * math.sin(tm * 18) if tm > T_MILK + 0.3 else 0.0
    sniff = 0.04 * math.sin(tm * 20) if (not moving and tm < T_CHOMP[0] - 0.2) else 0.0
    down = ease((tm - L[3]['end'] + 0.2) / 0.3)
    shadow(fr, p[0], p[2], 0.24, 0.4, FLOOR, yaw=-math.pi / 2)
    corg(fr, C(T(*p), Ry(-math.pi / 2)), tm, f, pose='stand', run=0.6 if moving else 0.0, phase=s * 9,
         hpitch=0.35 * down + 0.15 * chomp + sniff + 0.25 * (tm > T_MILK + 0.3), mo=0.6 * chomp + 0.5 * lick, wag=1.2, scheme=0.6 * (tm < L[4]['start']))
    if tm < L[4]['start'] - 0.2:
        cam = dict(pos=(-0.35, 0.72, 2.85), tgt=(0.8, 0.4, 3.55), fov=50)
    else:
        cam = dict(pos=(-0.32, 0.7, 2.86), tgt=(0.62, 0.42, 3.55), fov=36)
    return cam, env_eve(), None

T_A = np.array((1.6, 0, 2.55)); T_B = np.array((0.15, 0, 3.0))
def toy_state(tm):
    lt = tm - SC['toy'][0]; full = np.linalg.norm(T_B - T_A); s = min(lt * 0.8, full)
    p = T_A + (T_B - T_A) * s / full; yaw = math.atan2(*(T_B - T_A)[[0, 2]])
    return p, yaw, s, s < full, lt - full / 0.8
def toy_drop_pos():
    p, yaw, s, mv, after = T_B, math.atan2(*(T_B - T_A)[[0, 2]]), 0, False, 0
    fwd = np.array((math.sin(yaw), 0, math.cos(yaw)))
    return p + fwd * 0.62 + np.array((0, 0.025, 0)), yaw
def sc_toy(fr, tm, lt, f):
    xroom(fr, tm)
    p, yaw, s, moving, after = toy_state(tm)
    dropt = 0.35
    nod = ease(after / 0.3) * (1 - ease((after - 0.5) / 0.3)) if after > 0 else 0.0
    shadow(fr, p[0], p[2], 0.24, 0.4, FLOOR, yaw=yaw)
    Hm = corg(fr, C(T(*p), Ry(yaw)), tm, f, pose='stand', run=0.55 if moving else 0.0, phase=s * 9, hpitch=0.7 * nod, wag=1.3, happy=0.0)
    if after < dropt:
        bone(fr, C(Hm, T(0, -0.06, 0.2)))
    else:
        dp, dy = toy_drop_pos(); bone(fr, C(T(*dp), Ry(dy + math.pi / 2)))
    k = ease(min(1.0, s / np.linalg.norm(T_B - T_A)))
    cam = dict(pos=(-0.85, 0.62, 1.45), tgt=tuple(lerp((0.95, 0.35, 2.75), (-0.2, 0.3, 3.1), k)), fov=46)
    return cam, env_eve(), None

E_DOG = np.array((0.05, 0, 3.4))
def sc_end(fr, tm, lt, f):
    xroom(fr, tm)
    dp, dy = toy_drop_pos(); bone(fr, C(T(*dp), Ry(dy + math.pi / 2)))
    tf = word_t(7, 'you'); g = ease((tm - tf + 0.3) / 0.3) * (1 - ease((tm - tf - 0.9) / 0.4))
    sleep = ease((tm - tf - 1.0) / 0.4)
    shadow(fr, E_DOG[0], E_DOG[2], 0.26, 0.42, FLOOR, yaw=math.pi + 0.5)
    corg(fr, C(T(*E_DOG), Ry(math.pi + 0.5)), tm, f, pose='lie', hyaw=-0.35 * g, hpitch=0.25 * sleep, happy=sleep, wag=0.35 * (1 - sleep))
    p = ease(lt / (SC['end'][1] - SC['end'][0]))
    cam = dict(pos=(-0.38, 0.62, 1.5 + 0.25 * p), tgt=(-0.2, 0.3, 3.2), fov=46)
    return cam, env_eve(), None

FUN = dict(hook=sc_hook, guard=sc_guard, sock=sc_sock, cookie=sc_cookie, toy=sc_toy, end=sc_end)

# ================= audio =================
def build_audio():
    import music_eve as music
    MSR = music.SR
    N = int(TOTAL * SR) + SR
    dogv = np.zeros(N); vo = np.zeros(int(TOTAL * MSR) + MSR)
    for m in meta:
        a, _ = sf.read(f"{BASE}/vo/{m['i']:02d}.wav"); s0 = int(m['start'] * SR)
        n2 = int(round(len(a) * MSR / SR)); a2 = np.fft.irfft(np.fft.rfft(a), n2) * (n2 / len(a))
        i0 = int(m['start'] * MSR); vo[i0:i0 + n2] += a2[:len(vo) - i0]
    M = dict(soft=SC['toy'][0], end=SC['end'][0], loop=L[7]['end'] + 0.5, rude=word_t(2, 'rude'),
             chomps=T_CHOMP, milk=T_MILK, sniffs=[L[3]['end'] - 0.6 + 0.12 * k for k in range(4)],
             squeak=SC['toy'][0] + np.linalg.norm(T_B - T_A) / 0.8 + 0.35, steps=[SC['toy'][0] + 0.2 * k for k in range(9)],
             cuts=[SC[s][0] for s in ORDER[1:]] + [word_t(2, 'rude') - 0.15, L[4]['start'] - 0.2])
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
    spf = SR // FPS
    mo_ = np.zeros(NF + 2)
    np.save(f'{BASE}/mouth.npy', np.convolve(np.clip(mo_ / 0.06, 0, 1), [0.25, 0.5, 0.25], 'same'))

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
    if c['sp'] == 'D':
        tag = "PEPPER'S DIARY"; tw = font(38).getlength(tag) / 2 + 34
        d.rounded_rectangle((540 - tw, y0 - 125, 540 + tw, y0 - 70), 28, fill=(190, 40, 50))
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

CARDS = {'guard': 'DEC 24, 11:58 PM'}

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
        big(d, 250, 'WHAT YOUR DOG DOES', int(78 * sc)); big(d, 350, 'ON CHRISTMAS EVE', int(90 * sc), (255, 222, 0))
    elif s in CARDS:
        card(img, CARDS[s], lt)
    caption(img, tm)
    return img

def init():
    global MOUTH
    MOUTH = np.load(f'{BASE}/mouth.npy')
def frame_bytes(f): return frame(f).tobytes()

if __name__ == '__main__':
    print('total', round(TOTAL, 2), {k: [round(a, 2) for a in v] for k, v in SC.items()})
    if not os.path.exists(f'{BASE}/mouth.npy') or 'audio' in sys.argv or (len(sys.argv) > 1 and sys.argv[1] != 'preview'):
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
