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
GAP = {0: 0.35, 1: 0.25, 2: 0.45, 3: 0.9, 4: 0.35, 5: 0.9, 6: 0.3, 7: 0.25, 8: 0.6, 9: 0.6}
t = 0.45
for m in meta:
    m['start'] = t; m['end'] = t + m['dur']; t = m['end'] + GAP.get(m['i'], 0.35)
TOTAL = t; NF = int(TOTAL * FPS)
L = {m['i']: m for m in meta}
ORDER = ['hook', 'tilt', 'spin', 'bath', 'sad', 'loop']
SC = {}
for s in ORDER:
    ls = [m for m in meta if m['scene'] == s]; SC[s] = [ls[0]['start'], ls[-1]['end']]
for a, b in zip(ORDER, ORDER[1:]):
    cut = SC[b][0] - 0.22; SC[a][1] = cut; SC[b][0] = cut
SC['hook'][0] = 0; SC['loop'][1] = TOTAL
def scene_at(tm): return next((s for s in ORDER if SC[s][0] <= tm < SC[s][1]), 'loop')

def word_t(i, word):
    """start time of the first occurrence of `word` in line i (proportional to characters, like the captions)"""
    m = L[i]; words = m['text'].split(); wts = []
    for w in words:
        wt = len(re.sub(r'\W', '', w)) + 2.5
        if w.endswith('...'): wt += 7
        elif w[-1] in '.?!': wt += 4
        elif w[-1] == ',': wt += 2.5
        wts.append(wt)
    tot = sum(wts); tc = m['start']
    for w, wt in zip(words, wts):
        if re.sub(r'\W', '', w).lower() == word.lower(): return tc
        tc += m['dur'] * wt / tot
    return m['start']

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
def outside_tris():
    xs = np.linspace(-30, 30, 25); zs = np.linspace(5.1, 30, 14)
    return grid(xs, zs, np.random.RandomState(2).uniform(-0.03, 0.03, (len(zs), len(xs))), lambda c: np.array((95, 165, 70))[None] * (1 + np.random.RandomState(3).uniform(-0.07, 0.07, (len(c), 1))))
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

def room(fr, tm, door=0.0, lamp=False, clock_h=8.0, sun=((0.2, -0.85, -0.45), 0.8, (1.0, 0.95, 0.85)), mailman_x=None, cars=(), closet=0.0):
    tr, cl = cache('floor', floor_tris); fr.tris(tr, cl, 0)
    tr, cl = cache('out', outside_tris); fr.tris(tr, cl, 0)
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
    wallbox(fr, -1.6, 0.9, 0, 2.85); wallbox(fr, 0.9, 1.9, 2.1, 2.85); wallbox(fr, 1.9, 4.0, 0, 2.85)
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
    fr.mesh(BOX, C(T(0, 2.88, 1.0), S(8.2, 0.06, 8.2)), (245, 240, 232), jit=0)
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
    fr.mesh(CYL8, C(T(3.3, 0, 4.4), S(0.22, 0.38, 0.22)), (200, 110, 80))
    for k in range(5): fr.mesh(ICO0, C(T(3.3 + 0.12 * math.cos(k * 1.3), 0.6 + 0.12 * k, 4.4 + 0.12 * math.sin(k * 1.3)), S(0.18, 0.22, 0.18)), (70, 140, 70))
    fr.mesh(CYL6, C(T(2.6, 0, 4.4), S(0.03, 1.6, 0.03)), (50, 50, 55))
    fr.mesh(CONE6, C(T(2.6, 1.45, 4.4), S(0.25, 0.32, 0.25)), (255, 214, 150) if lamp else (235, 225, 205), jit=0, emit=lamp)
    fr.mesh(BOX, C(T(0.6, 0.04, 4.6), S(0.12, 0.08, 0.28)), (60, 60, 70)); fr.mesh(BOX, C(T(0.4, 0.04, 4.55), S(0.12, 0.08, 0.28)), (60, 60, 70))
    # bowl
    fr.mesh(CYL8, C(T(2.9, 0, 1.0), S(0.18, 0.08, 0.18)), (230, 80, 80)); fr.mesh(CYL8, C(T(2.9, 0.08, 1.0), S(0.14, 0.004, 0.14)), (120, 70, 40), jit=0)
    # wall clock between window and door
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



# ================= the bedroom =================
CARPET = (198, 186, 170)
def carpet_tris():
    xs = np.linspace(-3, 3, 31); zs = np.linspace(-2, 3.98, 31)
    rr = np.random.RandomState(4)
    return grid(xs, zs, np.zeros((len(zs), len(xs))), lambda c: np.array(CARPET)[None] * (1 + rr.uniform(-0.03, 0.03, (len(c), 1))))
BWALL = (214, 226, 236)
def bwall(fr, x0, x1, y0, y1, z0, z1, col=BWALL, step=1.0):
    if abs(x1 - x0) > abs(z1 - z0):
        n = max(1, int(round((x1 - x0) / step)))
        for k in range(n): wallbox(fr, x0 + (x1 - x0) * k / n, x0 + (x1 - x0) * (k + 1) / n, y0, y1, z0, z1, col)
    else:
        n = max(1, int(round((z1 - z0) / step)))
        for k in range(n): wallbox(fr, x0, x1, y0, y1, z0 + (z1 - z0) * k / n, z0 + (z1 - z0) * (k + 1) / n, col)

def bedroom(fr, tm, evening=0.0, bath_door=0.0, lamp=False):
    tr, cl = cache('carpet', carpet_tris); fr.tris(tr, cl, 0)
    # back wall (z 4..4.2) with a window x 0.3..1.7, y 1.0..2.1
    bwall(fr, -3.2, 0.3, 0, 2.8, 4.0, 4.2); bwall(fr, 1.7, 3.2, 0, 2.8, 4.0, 4.2)
    bwall(fr, 0.3, 1.7, 0, 1.0, 4.0, 4.2); bwall(fr, 0.3, 1.7, 2.1, 2.8, 4.0, 4.2)
    sky = lerp((175, 215, 245), (70, 70, 130), evening)
    fr.mesh(BOX, C(T(1.0, 1.55, 4.18), S(1.4, 1.1, 0.02)), sky, jit=0, emit=True)
    fr.mesh(BOX, C(T(1.0, 1.25, 4.17), S(1.4, 0.5, 0.02)), lerp((120, 175, 110), (40, 50, 70), evening), jit=0, emit=True)
    for x0, x1, y0, y1 in ((0.25, 1.75, 0.95, 1.02), (0.25, 1.75, 2.08, 2.15), (0.25, 0.32, 1.0, 2.1), (1.68, 1.75, 1.0, 2.1), (0.97, 1.03, 1.0, 2.1)):
        wallbox(fr, x0, x1, y0, y1, 3.94, 4.02, (252, 252, 250))
    # left wall, right wall with the bathroom door (z 1.0..1.9)
    bwall(fr, -3.2, -3.0, 0, 2.8, -2.0, 4.0)
    bwall(fr, 3.0, 3.2, 0, 2.8, -2.0, 1.0); bwall(fr, 3.0, 3.2, 0, 2.8, 1.9, 4.0); bwall(fr, 3.0, 3.2, 2.1, 2.8, 1.0, 1.9)
    for zz in (0.97, 1.93): wallbox(fr, 2.94, 3.02, 0, 2.15, zz - 0.035, zz + 0.035, (252, 252, 250))
    wallbox(fr, 2.94, 3.02, 2.1, 2.16, 0.95, 1.95, (252, 252, 250))
    # bathroom behind the door
    wallbox(fr, 3.2, 4.4, -0.01, 0.0, 0.9, 2.0, (200, 225, 232)); wallbox(fr, 4.4, 4.5, 0, 2.8, 0.9, 2.0, (190, 220, 228))
    wallbox(fr, 3.2, 4.4, 0, 2.8, 0.85, 0.9, (190, 220, 228)); wallbox(fr, 3.2, 4.4, 0, 2.8, 2.0, 2.05, (190, 220, 228))
    dm = C(T(3.0, 0, 1.9), Ry(bath_door), T(0, 1.05, -0.45))
    fr.mesh(BOX, C(dm, S(0.05, 2.08, 0.9)), (248, 244, 236), jit=0.02)
    for yy in (0.55, 1.5): fr.mesh(BOX, C(dm, T(-0.03, yy - 1.05, 0), S(0.02, 0.7, 0.66)), (236, 230, 222), jit=0)
    fr.mesh(ICO0, C(dm, T(-0.06, 0.0, -0.36), S(0.035)), (200, 200, 205), jit=0)
    fr.mesh(BOX, C(T(0, 2.85, 1.0), S(6.4, 0.06, 6.4)), (246, 244, 240), jit=0)
    # bed against the back wall
    wood = (150, 105, 70)
    fr.mesh(BOX, C(T(-1.8, 0.2, 2.95), S(1.8, 0.4, 2.1)), wood, jit=0.03)
    fr.mesh(BOX, C(T(-1.8, 0.48, 2.95), S(1.72, 0.18, 2.02)), (248, 248, 246), jit=0.02)
    fr.mesh(BOX, C(T(-1.8, 0.6, 2.5), S(1.8, 0.1, 1.25)), (72, 96, 150), jit=0.04)
    fr.mesh(BOX, C(T(-1.8, 0.62, 3.15), S(1.8, 0.08, 0.2)), (240, 240, 245), jit=0.02)
    for xx in (-2.3, -1.3): fr.mesh(BOX, C(T(xx, 0.68, 3.65), S(0.7, 0.16, 0.42)), (255, 255, 252), jit=0.03)
    fr.mesh(BOX, C(T(-1.8, 0.65, 4.0), S(1.9, 1.3, 0.12)), np.array(wood) * 0.9, jit=0.03)
    # nightstand + lamp
    fr.mesh(BOX, C(T(-0.5, 0.28, 3.7), S(0.5, 0.56, 0.45)), wood, jit=0.03)
    fr.mesh(CYL6, C(T(-0.5, 0.56, 3.7), S(0.04, 0.3, 0.04)), (60, 60, 64))
    fr.mesh(CONE6, C(T(-0.5, 0.8, 3.7), S(0.18, 0.25, 0.18)), (255, 214, 150) if lamp else (240, 230, 210), jit=0, emit=lamp)
    # wardrobe, rug, art, a ball
    fr.mesh(BOX, C(T(-2.68, 1.0, -0.6), S(0.6, 2.0, 1.5)), (180, 140, 100), jit=0.03)
    fr.mesh(SHM, C(T(0.4, 0.002, 1.1), S(1.5, 0.002, 1.05)), (126, 156, 128), layer=1, jit=0.04, cull=False)
    for xx, ac in ((-2.3, (230, 150, 90)), (-1.3, (100, 150, 210))):
        fr.mesh(BOX, C(T(xx, 1.75, 3.98), S(0.6, 0.45, 0.04)), (60, 50, 45), jit=0)
        fr.mesh(BOX, C(T(xx, 1.75, 3.955), S(0.5, 0.36, 0.02)), ac, jit=0.05)
    fr.mesh(ICO1, C(T(-0.3, 0.1, 0.25), S(0.1)), (220, 60, 60))
    # dog bed
    fr.mesh(SHM, C(T(1.6, 0, 2.55), S(0.56, 0.17, 0.56)), (160, 70, 60), jit=0.03)
    fr.mesh(SHM, C(T(1.6, 0.0, 2.55), S(0.43, 0.11, 0.43)), (238, 222, 196), jit=0.02)

def env_bed(evening=0.0):
    e = mix_env('day', 'eve', evening)
    e['under'] = CARPET; e['dens'] = 0.0
    e['lcol'] = tuple(lerp((1.0, 0.97, 0.92), (0.95, 0.8, 0.65), evening)); e['amb'] = 0.58 - 0.06 * evening
    return e

# ================= Max =================
MOUTH = None
def mo(f): return float(MOUTH[min(f, len(MOUTH) - 1)])
GOLD_FUR = np.array((222, 164, 86)); GOLD_EAR = np.array((196, 132, 60)); GOLD_SNOUT = np.array((246, 222, 178))
def max_dog(fr, root, tm, **k):
    k.setdefault('seed', 1.0)
    return dog(fr, root, tm, fur=GOLD_FUR, ear=GOLD_EAR, snout=GOLD_SNOUT, **k)
HOOK_POS = np.array((0.5, 0, 0.8))

def eased_track(tm, events, default=0.0, dur=0.16):
    """events: [(t, value)] -> eased value following the latest event"""
    v = default; prev = default
    for t0, val in events:
        if tm >= t0:
            p = ease((tm - t0) / dur); v = prev + (val - prev) * p; prev = val
    return v

def tilt_hook(tm, loop=False):
    if not loop: return eased_track(tm, [(0.12, 0.5), (2.0, 0.0)], dur=0.22)
    return eased_track(tm, [(L[9]['start'] + 0.35, 0.5), (TOTAL - 0.35, 0.0)], dur=0.22)

def sc_hook(fr, tm, lt, f, loop=False):
    bedroom(fr, tm)
    shadow(fr, HOOK_POS[0], HOOK_POS[2] - 0.05, 0.28, 0.33, CARPET)
    roll = tilt_hook(tm, loop)
    max_dog(fr, C(T(*HOOK_POS), Ry(math.pi)), tm, sit=True, mo=mo(f), hroll=roll, perk=min(1, roll * 2), hpitch=-0.08, wag=0.6 + roll)
    cam = dict(pos=(0.5, 1.0, -0.85), tgt=(0.5, 0.86, 0.8), fov=46)
    return cam, env_bed(0), (1.7, 3.0)

MAX_TILT = (0.6, 0, 0.95); OWN_TILT = (-0.35, 0, 1.95)
def sc_tilt(fr, tm, lt, f):
    bedroom(fr, tm)
    ev = [(word_t(1, 'tilt'), 0.45), (word_t(2, 'walk'), -0.45), (word_t(2, 'treat'), 0.45), (word_t(2, 'good'), -0.4), (L[2]['end'] + 0.1, 0.0)]
    roll = eased_track(tm, ev)
    happy = ease((tm - word_t(2, 'good')) / 0.3)
    yaw = math.atan2(OWN_TILT[0] - MAX_TILT[0], OWN_TILT[2] - MAX_TILT[2])
    shadow(fr, MAX_TILT[0], MAX_TILT[2], 0.28, 0.33, CARPET)
    max_dog(fr, C(T(*MAX_TILT), Ry(yaw)), tm, sit=True, mo=mo(f), hroll=roll, perk=abs(roll) * 2, hpitch=-0.3, wag=0.5 + 1.2 * happy)
    oy = math.atan2(MAX_TILT[0] - OWN_TILT[0], MAX_TILT[2] - OWN_TILT[2])
    shadow(fr, OWN_TILT[0], OWN_TILT[2], 0.3, 0.25, CARPET)
    person(fr, C(T(*OWN_TILT), Ry(oy)), tm, headdown=0.45, reach=0.35 + 0.1 * math.sin(tm * 3), lean=0.08, **OWNER)
    cam = dict(pos=(0.0, 1.45, 2.75), tgt=(0.6, 0.82, 0.95), fov=46)
    return cam, env_bed(0), None

BEDC = np.array((1.6, 0.11, 2.55))
def spin_state(lt):
    s0, s1 = 0.55, 2.75
    if lt < s0: return BEDC, 0.0, 'stand', 0.0, 0.0, 0.0
    if lt < s1:
        u = (lt - s0) / (s1 - s0); a = 6 * math.pi * (u * u * (3 - 2 * u) * 0.4 + u * 0.6)
        p = BEDC + 0.1 * np.array((math.sin(a), 0, math.cos(a)))
        return p, a + math.pi / 2, 'stand', 0.6, a * 1.6, 0.0
    hu = (lt - s1) / 0.4
    hop = 0.08 * math.sin(math.pi * min(1, hu)) if hu < 1 else 0.0
    return BEDC + np.array((0, hop, 0)), 6 * math.pi + math.pi / 2, 'lie' if hu >= 0.5 else 'stand', 0.0, 0.0, hop

def sc_spin(fr, tm, lt, f):
    bedroom(fr, tm)
    p, yaw, pose, run, ph, hop = spin_state(lt)
    count = min(3, int((lt - 0.55) / (2.2 / 3)) + 1) if lt > 0.55 else 0
    max_dog(fr, C(T(*p), Ry(yaw)), tm, sit=False, lie=(pose == 'lie'), run=run, phase=ph, mo=mo(f), hpitch=0.05, wag=1.0)
    cam = dict(pos=(0.15, 1.65, 0.55), tgt=(1.6, 0.3, 2.55), fov=52)
    return cam, env_bed(0), None, count

def bath_state(tm):
    lt = tm - SC['bath'][0]
    # owner: walks to the door, goes in, door closes
    a = np.array((0.7, 0, 1.55)); b = np.array((2.75, 0, 1.45)); c = np.array((3.7, 0, 1.45))
    if lt < 1.3: u = ease(lt / 1.3); op = a + (b - a) * u; owalk = 1.0 if 0 < u < 1 else 0.0; dist = np.linalg.norm(b - a) * u
    else: u = ease((lt - 1.3) / 0.6); op = b + (c - b) * u; owalk = 1.0 if u < 1 else 0.0; dist = np.linalg.norm(b - a) + np.linalg.norm(c - b) * u
    door = -1.3 * ease((lt - 0.95) / 0.35) * (1 - ease((lt - 2.0) / 0.35))
    # Max follows and sits at the door
    ma = np.array((1.0, 0, 0.9)); mb = np.array((2.42, 0, 1.45))
    mu = ease((lt - 0.6) / 1.7); mp = ma + (mb - ma) * mu
    mdist = np.linalg.norm(mb - ma) * mu
    myaw = math.atan2(*(mb - ma)[[0, 2]]) * (1 - ease((lt - 2.1) / 0.4)) + (math.pi / 2) * ease((lt - 2.1) / 0.4)
    msit = lt > 2.45
    return op, owalk, dist, door, mp, mdist, myaw, msit, mu

def sc_bath(fr, tm, lt, f):
    op, owalk, dist, door, mp, mdist, myaw, msit, mu = bath_state(tm)
    bedroom(fr, tm, bath_door=door)
    if op[0] < 3.35 or door < -0.15:
        shadow(fr, op[0], op[2], 0.3, 0.25, CARPET, yaw=math.pi / 2)
        person(fr, C(T(*op), Ry(math.pi / 2)), tm, walk=owalk, phase=dist * 3.6, **OWNER)
    sadv = ease((tm - L[5]['start'] + 0.1) / 0.4)
    scratch = (L[5]['end'] + 0.15 < tm < L[5]['end'] + 0.75)
    shadow(fr, mp[0], mp[2], 0.28, 0.38, CARPET, yaw=myaw)
    max_dog(fr, C(T(*mp), Ry(myaw)), tm, sit=msit, run=0.35 * (0 < mu < 1), phase=mdist * 12, mo=mo(f), sad=sadv,
            hpitch=0.15 * sadv + (0.25 * math.sin(tm * 18) if scratch else 0), hroll=0.18 * sadv, hyaw=0.85 * sadv * (0 if scratch else 1), wag=0.3 * (1 - sadv))
    cam = dict(pos=(0.85, 1.0, -0.05), tgt=(2.85, 0.75, 1.5), fov=50)
    return cam, env_bed(0), None

OWN_SAD = np.array((-1.6, 0, 1.55)); MAX_LIE = np.array((-0.92, 0, 0.68)); MAX_IN = np.array((0.45, 0, 1.75))
def sc_sad(fr, tm, lt, f):
    bedroom(fr, tm, evening=1.0, lamp=True)
    comfort = ease((tm - L[7]['start'] + 0.2) / 0.6)
    shadow(fr, OWN_SAD[0], OWN_SAD[2] - 0.35, 0.32, 0.45, CARPET)
    person(fr, C(T(*OWN_SAD), Ry(math.pi)), tm, sit=True, lean=-0.05 + 0.15 * comfort, headdown=0.75 - 0.2 * comfort, hturn=-0.5 * comfort,
           reach2=0.55 * comfort, **OWNER)
    walk_u = ease((lt - 0.4) / 1.8)
    yaw_lie = math.atan2(-0.53, 0.32)
    if walk_u < 1:
        p = MAX_IN + (MAX_LIE - MAX_IN) * walk_u
        yaw = math.atan2(*(MAX_LIE - MAX_IN)[[0, 2]]) * (1 - ease((walk_u - 0.8) / 0.2)) + yaw_lie * ease((walk_u - 0.8) / 0.2)
        shadow(fr, p[0], p[2], 0.28, 0.4, CARPET, yaw=yaw)
        max_dog(fr, C(T(*p), Ry(yaw)), tm, sit=False, run=0.35 * (0 < walk_u < 1), phase=np.linalg.norm(MAX_LIE - MAX_IN) * walk_u * 12,
                mo=mo(f), sad=0.6, hpitch=0.1, wag=0.2)
    else:
        shadow(fr, MAX_LIE[0], MAX_LIE[2], 0.3, 0.48, CARPET, yaw=yaw_lie)
        max_dog(fr, C(T(*MAX_LIE), Ry(yaw_lie)), tm, lie=True, mo=mo(f), sad=0.5 * (1 - comfort), hpitch=0.22, wag=0.25 + 0.4 * comfort)
    p_ = lt / (SC['sad'][1] - SC['sad'][0])
    cam = dict(pos=(-0.35 - 0.1 * p_, 1.0, -1.15 + 0.2 * p_), tgt=(-1.25, 0.5, 1.05), fov=46)
    return cam, env_bed(1.0), (2.6, 3.0)

def sc_loop(fr, tm, lt, f): return sc_hook(fr, tm, lt, f, loop=True)
FUN = dict(hook=sc_hook, tilt=sc_tilt, spin=sc_spin, bath=sc_bath, sad=sc_sad, loop=sc_loop)

# ================= audio =================
def build_audio():
    import music_habits as music
    MSR = music.SR
    N = int(TOTAL * SR) + SR
    dogv = np.zeros(N); vo = np.zeros(int(TOTAL * MSR) + MSR)
    for m in meta:
        a, _ = sf.read(f"{BASE}/vo/{m['i']:02d}.wav"); s0 = int(m['start'] * SR)
        if m['sp'] == 'D': dogv[s0:s0 + len(a)] += a
        n2 = int(round(len(a) * MSR / SR)); a2 = np.fft.irfft(np.fft.rfft(a), n2) * (n2 / len(a))
        i0 = int(m['start'] * MSR); vo[i0:i0 + n2] += a2[:len(vo) - i0]
    M = dict(sad=SC['sad'][0], warm=L[8]['start'] - 0.25, loop=SC['loop'][0],
             tilts=[0.12, word_t(1, 'tilt'), word_t(2, 'walk'), word_t(2, 'treat'), word_t(2, 'good'), L[9]['start'] + 0.35],
             spin=SC['spin'][0] + 0.55, flop=SC['spin'][0] + 2.95, door_open=SC['bath'][0] + 0.95, door_close=SC['bath'][0] + 2.3,
             scratches=[L[5]['end'] + 0.2, L[5]['end'] + 0.5], cuts=[SC[s][0] for s in ('tilt', 'spin', 'bath', 'sad', 'loop')])
    mus, sfx = music.make(TOTAL, M)
    n = mus.shape[1]; v = vo[:n]
    k = int(0.3 * MSR)
    act = np.convolve((np.abs(v) > 0.015).astype(float), np.ones(k) / k, 'same')
    duck_ = 1 - 0.55 * np.clip(act * 4, 0, 1)
    rms = lambda x: np.sqrt(np.mean(x[np.abs(x) > 1e-4] ** 2))
    mus *= 0.036 / rms(mus)
    mix = v[None] * 1.05 + mus * duck_ + sfx * (1 - 0.35 * np.clip(act * 4, 0, 1))
    mix *= 0.9 / np.percentile(np.abs(mix), 99.98)
    ax = np.abs(mix); mix = np.sign(mix) * np.where(ax < 0.8, ax, 0.8 + 0.18 * np.tanh((ax - 0.8) / 0.18))
    fi = int(0.02 * MSR); mix[:, :fi] *= np.linspace(0, 1, fi); mix[:, -fi:] *= np.linspace(1, 0, fi)
    print('rms voice/music/sfx', round(rms(v), 4), round(rms(mus * duck_), 4), round(rms(sfx), 4))
    sf.write(f'{BASE}/mix.wav', mix.T.astype(np.float32), MSR)
    spf = SR // FPS
    mo_ = np.array([np.sqrt(np.mean(dogv[f * spf:(f + 1) * spf] ** 2)) for f in range(NF + 2)])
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
    if c['sp'] in ('C', 'D'):
        tag = 'MAX'; tw = font(38).getlength(tag) / 2 + 34
        d.rounded_rectangle((540 - tw, y0 - 125, 540 + tw, y0 - 70), 28, fill=(240, 130, 40))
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
CARDS = {'couch': '10:24 AM', 'mail': '1:15 PM', 'back': '6:12 PM', 'loop': 'NEXT DAY  8:01 AM'}

def big(d, y, txt, sz, col=(255, 255, 255)):
    d.text((540, y), txt, font=font(sz), fill=col, stroke_width=13, stroke_fill=(0, 0, 0), anchor='mm')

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

CARDS = {'tilt': 'HABIT #1', 'spin': 'HABIT #2', 'bath': 'HABIT #3', 'sad': 'THE SECRET ONE'}

def shot(s, tm, lt, f):
    fr = Frame()
    out = FUN[s](fr, tm, lt, f)
    cam, env, dof = out[:3]
    hh = 0.01
    cam['pos'] = tuple(np.array(cam['pos']) + hh * np.array((math.sin(tm * 1.1), 0.8 * math.sin(tm * 1.6 + 1), 0.5 * math.sin(tm * 0.8 + 2))))
    cam['tgt'] = tuple(np.array(cam['tgt']) + 1.6 * hh * np.array((math.sin(tm * 0.7 + 2), math.sin(tm * 0.9), 0)))
    return render(fr, cam, env, W, H, ss=2, dof=dof), (out[3] if len(out) > 3 else None)

def frame(f):
    tm = f / FPS
    s = scene_at(tm); lt = tm - SC[s][0]
    img, extra = shot(s, tm, lt, f)
    if s == 'sad' and lt < 0.5:
        img = Image.blend(shot('bath', tm, tm - SC['bath'][0], f)[0], img, ease(lt / 0.5))
    img = ImageChops.multiply(img.point(LUT), VIG)
    d = ImageDraw.Draw(img)
    if s in ('hook', 'loop'):
        roll = tilt_hook(tm, s == 'loop')
        if roll > 0.25:
            a = min(1, (roll - 0.25) / 0.2)
            d.text((790, 560 - 30 * a), '?', font=font(int(150 * (0.6 + 0.4 * a))), fill=(255, 222, 0), stroke_width=10, stroke_fill=(0, 0, 0), anchor='mm')
    if s == 'hook':
        sc = 1 + 0.18 * max(0, 1 - (tm - 0.05) / 0.2) if tm > 0.05 else 1.18
        big(d, 250, 'YOUR DOG EXPLAINS', int(80 * sc)); big(d, 355, 'HIS WEIRD HABITS', int(96 * sc), (255, 222, 0))
    elif s in CARDS:
        card(img, CARDS[s], lt)
    if s == 'spin' and extra:
        d.text((540, 470), f'SPIN {extra}', font=font(110), fill=(255, 255, 255), stroke_width=11, stroke_fill=(0, 0, 0), anchor='mm')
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
