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
GAP = {0: 0.45, 1: 0.3, 2: 0.35, 3: 0.2, 4: 0.8, 5: 0.9, 6: 0.5, 7: 0.2, 8: 0.6, 9: 0.35, 10: 0.9}
t = 0.6
for m in meta:
    m['start'] = t; m['end'] = t + m['dur']; t = m['end'] + GAP.get(m['i'], 0.35)
TOTAL = t; NF = int(TOTAL * FPS)
L = {m['i']: m for m in meta}
ORDER = ['hook', 'talk', 'pov', 'guard', 'squeak', 'sad', 'rescue', 'end', 'loop']
SC = {}
for s in ORDER:
    ls = [m for m in meta if m['scene'] == s]; SC[s] = [ls[0]['start'], ls[-1]['end']]
for a, b in zip(ORDER, ORDER[1:]):
    cut = SC[b][0] - 0.22; SC[a][1] = cut; SC[b][0] = cut
SC['hook'][0] = 0; SC['loop'][1] = TOTAL
def scene_at(tm): return next((s for s in ORDER if SC[s][0] <= tm < SC[s][1]), 'loop')
T_SUCK = L[5]['start'] + 0.95          # Mister Squeaks disappears
T_VAC_OFF = L[5]['end'] + 0.45          # owner switches it off
T_POP = L[7]['start'] + 0.35            # toy pops out of the bag
T_LAND = T_POP + 0.55
T_GRAB = L[8]['start'] - 0.15
VAC_ON = [(0.6, T_VAC_OFF)]
DOOR_W = 2.1                            # closet door angular speed (rad/s)
def closet_angle(tm):
    if tm < SC['loop'][0]: return min(1.3, 0.25 + DOOR_W * tm)
    return max(0.0, 0.25 - DOOR_W * (TOTAL - tm))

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


# ================= the monster & Mister Squeaks =================
VAC_COL = np.array((170, 40, 75))
def vacuum(fr, root, tm, on=True, bag=0.0):
    jit = 0.012 * math.sin(tm * 61) if on else 0.0
    R = C(root, Rz(jit))
    fr.mesh(BOX, C(R, T(0, 0.065, 0.02), S(0.46, 0.11, 0.28)), (55, 55, 62), jit=0.03)
    fr.mesh(BOX, C(R, T(0, 0.04, 0.165), S(0.4, 0.045, 0.02)), (15, 15, 18), jit=0)
    fr.mesh(BOX, C(R, T(0, 0.105, 0.16), S(0.14, 0.03, 0.02)), (255, 45, 45) if on else (90, 30, 30), jit=0, emit=on)
    for sx in (-1, 1): fr.mesh(CYL8, C(R, T(sx * 0.2, 0.06, -0.1), Rz(math.pi / 2), S(0.06, 0.05, 0.06)), (25, 25, 28), jit=0)
    B = C(R, T(0, 0.12, -0.08), Rx(-0.38))
    fr.mesh(ICO1, C(B, T(0, 0.2, 0), S(0.17, 0.2, 0.14)), VAC_COL)
    pulse = 1 + (0.03 * math.sin(tm * 23) if on else 0) + 0.12 * bag
    fr.mesh(ICO1, C(B, T(0, 0.6, -0.01), S(0.13 * pulse, 0.3, 0.115 * pulse)), (150, 150, 162))
    fr.mesh(CYL6, C(B, T(0, 0.85, 0), S(0.022, 0.32, 0.022)), (30, 30, 34))
    fr.mesh(BOX, C(B, T(0, 1.2, 0.0), S(0.2, 0.05, 0.05)), (30, 30, 34))
    return C(B, T(0, 1.2, 0))

def duck(fr, M):
    Y = (250, 214, 40)
    fr.mesh(ICO1, C(M, T(0, 0.06, 0), S(0.075, 0.06, 0.095)), Y)
    fr.mesh(ICO1, C(M, T(0, 0.135, 0.055), S(0.05)), Y)
    fr.mesh(CONE5, C(M, T(0, 0.13, 0.1), Rx(math.pi / 2), S(0.022, 0.05, 0.016)), (245, 130, 30))
    for sx in (-1, 1): fr.mesh(BOX, C(M, T(sx * 0.03, 0.15, 0.093), S(0.012, 0.014, 0.006)), (20, 20, 20), jit=0)
    fr.mesh(ICO0, C(M, T(0, 0.09, -0.09), S(0.03, 0.03, 0.03)), Y)

def owner_push(fr, vroot_xz, yaw, tm, walk=0.0, phase=0.0, lean=0.12, reach=0.62):
    vx, vz = vroot_xz
    ox, oz = vx - 0.78 * math.sin(yaw), vz - 0.78 * math.cos(yaw)
    shadow(fr, ox, oz, 0.3, 0.25, FLOOR, yaw=yaw)
    person(fr, C(T(ox, 0, oz), Ry(yaw)), tm, walk=walk, phase=phase, lean=lean, reach=reach, reach2=reach, headdown=0.35, **OWNER)


MOUTH = None
def mo(f): return float(MOUTH[min(f, len(MOUTH) - 1)])
DOG = np.array((2.2, 0, 0.6))
CLOSET_POS = np.array((4.35, 0, 1.5))

def vac_hook(tm):
    """vacuum rolls out of the closet on its own (the owner is pulling it out of view)"""
    u = ease((tm - 0.45) / 1.6)
    p = CLOSET_POS + (np.array((3.25, 0, 1.45)) - CLOSET_POS) * u
    return p, -math.pi / 2

def sc_hook(fr, tm, lt, f, loop=False):
    room(fr, tm, closet=closet_angle(tm), clock_h=9.5, sun=((0.25, -0.8, -0.5), 0.9, (1, 0.97, 0.9)))
    if loop: p, y = CLOSET_POS, -math.pi / 2
    else: p, y = vac_hook(tm)
    on = (not loop) and tm > 0.6
    vacuum(fr, C(T(*p), Ry(y)), tm, on=on)
    shadow(fr, DOG[0], DOG[2], 0.25, 0.42, FLOOR, yaw=math.pi / 2)
    growl = 0.02 * math.sin(tm * 30) if on else 0
    corgi(fr, C(T(*DOG), Ry(math.pi / 2 + 0.25), T(growl, 0, 0)), tm, pose='stand', hpitch=0.12, ears_back=0.9, wag=0.0, scheme=1.0)
    cam = dict(pos=(0.75, 1.45, -0.75), tgt=(3.2, 0.32, 1.45), fov=50)
    return cam, env_room('day'), None

def sc_talk(fr, tm, lt, f):
    room(fr, tm, closet=1.3, clock_h=9.5, sun=((0.25, -0.8, -0.5), 0.9, (1, 0.97, 0.9)))
    p, y = vac_hook(tm); vacuum(fr, C(T(*p), Ry(y)), tm, on=True)
    shadow(fr, DOG[0], DOG[2], 0.25, 0.42, FLOOR, yaw=math.pi)
    turn = ease(lt / 0.3)
    corgi(fr, C(T(*DOG), Ry(math.pi / 2 + 0.25 + (math.pi / 2 - 0.25) * turn)), tm, pose='stand', mo=mo(f), scheme=1.0, hpitch=0.05, ears_back=0.3, wag=0.2)
    p_ = lt / (SC['talk'][1] - SC['talk'][0])
    cam = dict(pos=(2.05, 0.62, -0.75 - 0.15 * p_), tgt=(2.25, 0.58, 0.65), fov=48)
    return cam, env_room('day'), (1.5, 3.0)

def vac_pov(tm):
    u = ease((tm - SC['pov'][0]) / (SC['pov'][1] - SC['pov'][0]))
    a = np.array((3.25, 0, 1.45)); b = np.array((2.7, 0, 1.15))
    p = a + (b - a) * u
    return p, math.atan2(DOG[0] - p[0], DOG[2] - p[2])

def sc_pov(fr, tm, lt, f):
    room(fr, tm, closet=1.3, clock_h=9.5, sun=((0.25, -0.8, -0.5), 0.9, (1, 0.97, 0.9)))
    p, y = vac_pov(tm)
    vacuum(fr, C(T(*p), Ry(y)), tm, on=True)
    owner_push(fr, (p[0], p[2]), y, tm, walk=0.0)
    sh = 0.02 * math.sin(tm * 47)
    cam = dict(pos=(DOG[0] - 0.05, 0.28 + sh * 0.3, DOG[2] - 0.05), tgt=(p[0] + 0.05, 0.8, p[2] + 0.2), fov=66)
    return cam, env_room('day'), None

def vac_guard(tm):
    lt = tm - SC['guard'][0]
    vz = 1.75 + 0.32 * math.sin(lt * 2.1)
    return np.array((0.9, 0, vz)), math.pi
def dog_guard(tm):
    p, _ = vac_guard(tm)
    lunge = 0.12 * max(0, math.sin((tm - L[4]['start']) * 9)) if tm > L[4]['start'] else 0
    return np.array((0.9, 0, p[2] - 0.95 + lunge)), lunge

def sc_guard(fr, tm, lt, f):
    room(fr, tm, closet=1.3, clock_h=10.0, sun=((0.3, -0.75, -0.55), 0.95, (1, 0.97, 0.9)))
    p, y = vac_guard(tm)
    vacuum(fr, C(T(*p), Ry(y)), tm, on=True)
    owner_push(fr, (p[0], p[2]), y, tm, walk=0.35, phase=p[2] * 6)
    d, lunge = dog_guard(tm)
    m = mo(f)
    shadow(fr, d[0], d[2], 0.25, 0.42, FLOOR)
    corgi(fr, C(T(d[0], 0.05 * m, d[2]), Rx(-0.15 * m)), tm, pose='stand', mo=m, ears_back=0.8, scheme=1.0, hpitch=-0.1, wag=0.3,
          run=0.4 * abs(math.cos((tm - SC['guard'][0]) * 2.1)), phase=d[2] * 25)
    cam = dict(pos=(-2.2, 1.0, 0.55), tgt=(0.9, 0.6, 1.45), fov=54)
    return cam, env_room('day'), None

TOY0 = np.array((0.9, 0, 1.05))
def vac_squeak(tm):
    lt = tm - SC['squeak'][0]
    u = ease(lt / 1.1)
    return np.array((0.9, 0, 1.85 - 0.62 * u)), math.pi

def sc_squeak(fr, tm, lt, f):
    room(fr, tm, closet=1.3, clock_h=10.1, sun=((0.3, -0.75, -0.55), 0.95, (1, 0.97, 0.9)))
    p, y = vac_squeak(tm)
    on = tm < T_VAC_OFF
    vacuum(fr, C(T(*p), Ry(y)), tm, on=on)
    owner_push(fr, (p[0], p[2]), y, tm)
    k = (tm - T_SUCK + 0.35) / 0.35
    if k < 1:
        mouth = np.array((p[0], 0.02, p[2] - 0.17))
        e = ease(k)
        pos = TOY0 + (mouth - TOY0) * e
        sc = 1 - 0.85 * max(0, (k - 0.6) / 0.4)
        shadow(fr, pos[0], pos[2], 0.07 * sc, 0.09 * sc, (165, 85, 80), y=0.004)
        duck(fr, C(T(*pos), Ry(math.pi + 0.4 * e), Rx(0.6 * e), S(1.3 * sc)))
    cam = dict(pos=(0.38, 0.24, 0.35), tgt=(0.95, 0.12, 1.25), fov=48)
    return cam, env_room('day'), None

def sc_sad(fr, tm, lt, f):
    room(fr, tm, closet=1.3, clock_h=10.1, sun=((0.3, -0.75, -0.55), 0.95, (1, 0.97, 0.9)))
    vacuum(fr, C(T(0.9, 0, 1.23), Ry(math.pi)), tm, on=False)
    shadow(fr, 0.9, 0.45, 0.25, 0.42, FLOOR)
    corgi(fr, C(T(0.9, 0, 0.45), Ry(0.35)), tm, pose='sit', mo=mo(f), ears_back=1.0, scheme=-1.0, hroll=0.12, hpitch=0.45 + 0.05 * math.sin(tm * 1.3), wag=0.0)
    p_ = lt / (SC['sad'][1] - SC['sad'][0])
    cam = dict(pos=(1.25, 0.5, 1.6 - 0.12 * p_), tgt=(0.9, 0.5, 0.45), fov=46)
    return cam, env_room('day'), (1.7, 3.0)

def toy_rescue(tm):
    if tm < T_POP: return None
    if tm < T_LAND:
        u = (tm - T_POP) / (T_LAND - T_POP)
        a = np.array((0.9, 0.8, 1.6)); b = np.array((0.9, 0.0, 0.95))
        p = a + (b - a) * u; p[1] = a[1] * (1 - u) + 0.45 * math.sin(math.pi * u)
        return p, 7 * u
    bt = tm - T_LAND
    return np.array((0.9, 0.12 * abs(math.sin(bt * 9)) * math.exp(-bt * 6), 0.95)), 0.0

def sc_rescue(fr, tm, lt, f):
    room(fr, tm, closet=1.3, clock_h=10.2, sun=((0.3, -0.75, -0.55), 0.95, (1, 0.97, 0.9)))
    bend = ease((lt - 0.0) / 0.4) * (1 - ease((tm - T_POP - 0.4) / 0.5))
    vacuum(fr, C(T(0.9, 0, 1.75), Ry(math.pi)), tm, on=False, bag=bend)
    ox, oz = 0.9, 2.5
    shadow(fr, ox, oz, 0.3, 0.25, FLOOR)
    person(fr, C(T(ox, 0, oz), Ry(math.pi)), tm, lean=0.5 * bend + 0.1, headdown=0.5, reach=0.9 * bend + 0.2, reach2=0.9 * bend + 0.2, **OWNER)
    grab = ease((tm - T_GRAB) / 0.35)
    dz = 0.55 + 0.25 * grab
    shadow(fr, 0.9, dz, 0.25, 0.42, FLOOR)
    look = -0.35 * (1 - grab) + 0.35 * ease((tm - T_GRAB - 0.6) / 0.4)
    Hm = corgi(fr, C(T(0.9, 0, dz)), tm, pose='stand', mo=mo(f), hpitch=0.35 * math.sin(math.pi * min(1, max(0, (tm - T_GRAB) / 0.35))) - 0.25 * ease((tm - T_GRAB - 0.6) / 0.4),
               ears_back=0.4 * (1 - grab), wag=0.4 + 1.2 * grab, run=0.3 * math.sin(math.pi * grab), phase=dz * 25)
    tr = toy_rescue(tm)
    if tr is not None and grab < 0.5:
        p, rot = tr
        shadow(fr, p[0], p[2], 0.08, 0.1, (165, 85, 80), y=0.004, scale=1 - min(0.6, p[1]))
        duck(fr, C(T(*p), Ry(math.pi), Rx(rot), S(1.3)))
    elif grab >= 0.5:
        duck(fr, C(Hm, T(0, -0.11, 0.2), Ry(math.pi / 2), S(0.95)))
    cam = dict(pos=(-1.55, 1.0, 0.05), tgt=(0.95, 0.55, 1.5), fov=52)
    return cam, env_room('day'), None

def sc_end(fr, tm, lt, f):
    room(fr, tm, closet=1.3, clock_h=11.0, lamp=False, sun=((0.35, -0.7, -0.6), 0.9, (1.0, 0.95, 0.85)))
    vacuum(fr, C(T(0.4, 0, 3.4), Ry(math.pi + 0.5)), tm, on=False)
    shadow(fr, -2.0, 2.0, 0.32, 0.3, FLOOR)
    person(fr, C(T(-2.25, 0, 2.0), Ry(math.pi / 2)), tm, sit=True, lean=0.25, headdown=0.5, reach2=0.55, **OWNER)
    shadow(fr, -1.3, 2.47, 0.42, 0.26, FLOOR, yaw=math.pi / 2)
    Hm = corgi(fr, C(T(-1.3, 0, 2.47), Ry(-math.pi / 2)), tm, pose='lie', hpitch=0.2, happy=1.0, wag=0.6, ears_back=0.2)
    duck(fr, C(Hm, T(0, -0.11, 0.2), Ry(math.pi / 2), S(0.95)))
    p = lt / (SC['end'][1] - SC['end'][0])
    cam = dict(pos=(0.55 - 0.2 * p, 0.95, 0.35 + 0.2 * p), tgt=(-1.8, 0.45, 2.3), fov=46)
    return cam, env_room('day'), (2.6, 3.0)

def sc_loop(fr, tm, lt, f): return sc_hook(fr, tm, lt, f, loop=True)
FUN = dict(hook=sc_hook, talk=sc_talk, pov=sc_pov, guard=sc_guard, squeak=sc_squeak, sad=sc_sad, rescue=sc_rescue, end=sc_end, loop=sc_loop)

# ================= audio =================
def build_audio():
    import music_vac as music
    MSR = music.SR
    N = int(TOTAL * SR) + SR
    dogv = np.zeros(N); vo = np.zeros(int(TOTAL * MSR) + MSR)
    for m in meta:
        a, _ = sf.read(f"{BASE}/vo/{m['i']:02d}.wav"); s0 = int(m['start'] * SR)
        if m['sp'] == 'C': dogv[s0:s0 + len(a)] += a
        n2 = int(round(len(a) * MSR / SR)); a2 = np.fft.irfft(np.fft.rfft(a), n2) * (n2 / len(a))
        i0 = int(m['start'] * MSR); vo[i0:i0 + n2] += a2[:len(vo) - i0]
    M = dict(squeak=T_SUCK - 0.05, rescue=L[7]['start'] - 0.1, end_scene=SC['end'][0], loop=SC['loop'][0],
             doors=[0.0, TOTAL - 0.12], vac=VAC_ON, suck=T_SUCK, land=T_LAND, pop=T_POP,
             cuts=[SC[s][0] for s in ('talk', 'pov', 'guard', 'squeak', 'loop')], barks=[L[4]['start'] + 0.95, L[4]['start'] + 1.45])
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
    if c['sp'] == 'C':
        tag = 'THE DOG'; tw = font(38).getlength(tag) / 2 + 34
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

CARDS = {'guard': 'SATURDAY  10:00 AM', 'loop': 'NEXT SATURDAY'}

def shot(s, tm, lt, f):
    fr = Frame()
    cam, env, dof = FUN[s](fr, tm, lt, f)
    hh = 0.01 if s != 'pov' else 0.02
    cam['pos'] = tuple(np.array(cam['pos']) + hh * np.array((math.sin(tm * 1.1), 0.8 * math.sin(tm * 1.6 + 1), 0.5 * math.sin(tm * 0.8 + 2))))
    cam['tgt'] = tuple(np.array(cam['tgt']) + 1.6 * hh * np.array((math.sin(tm * 0.7 + 2), math.sin(tm * 0.9), 0)))
    return render(fr, cam, env, W, H, ss=2, dof=dof)

def frame(f):
    tm = f / FPS
    s = scene_at(tm); lt = tm - SC[s][0]
    img = shot(s, tm, lt, f)
    if s == 'end' and lt < 0.5:
        img = Image.blend(shot('rescue', tm, tm - SC['rescue'][0], f), img, ease(lt / 0.5))
    img = ImageChops.multiply(img.point(LUT), VIG)
    d = ImageDraw.Draw(img)
    if s == 'hook':
        sc = 1 + 0.18 * max(0, 1 - (tm - 0.05) / 0.2) if tm > 0.05 else 1.18
        big(d, 250, 'WHY YOUR DOG HATES', int(76 * sc)); big(d, 352, 'THE VACUUM', int(108 * sc), (255, 222, 0))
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
