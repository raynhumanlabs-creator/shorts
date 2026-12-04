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
GAP = {0: 0.45, 1: 0.4, 2: 0.6, 3: 0.3, 4: 0.65, 5: 1.1, 6: 0.45, 7: 0.85, 8: 0.8, 9: 0.9, 10: 0.45, 11: 0.9, 12: 1.2}
t = 0.5
for m in meta:
    m['start'] = t; m['end'] = t + m['dur']; t = m['end'] + GAP.get(m['i'], 0.35)
TOTAL = t; NF = int(TOTAL * FPS)
L = {m['i']: m for m in meta}
ORDER = ['hook', 'morning', 'door', 'squirrel', 'leave', 'comfort', 'end']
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
LAWN = (98, 168, 72); DECK = (172, 124, 84); DH = 0.45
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

_cache2 = {}
def cache(k, fn):
    if k not in _cache2: _cache2[k] = fn()
    return _cache2[k]
def bx(fr, x0, x1, y0, y1, z0, z1, col, layer=4, jit=0.01):
    fr.mesh(BOX, C(T((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), S(x1 - x0, y1 - y0, z1 - z0)), col, layer=layer, jit=jit)

# ================= the front yard =================
def lawn_tris():
    xs = np.linspace(-10, 10, 41); zs = np.linspace(-2.6, 6.2, 23); r = np.random.RandomState(5)
    return grid(xs, zs, np.zeros((len(zs), len(xs))), lambda c: np.array(LAWN)[None] * (1 + r.uniform(-0.07, 0.07, (len(c), 1))))
def far_tris():
    xs = np.linspace(-40, 40, 21); zs = np.linspace(-30, -9.4, 7); r = np.random.RandomState(6)
    return grid(xs, zs, np.zeros((len(zs), len(xs))), lambda c: np.array(LAWN)[None] * (1 + r.uniform(-0.07, 0.07, (len(c), 1))))
STONES = [(0.08 * math.sin(k * 2.1), -2.2 + k * 0.56) for k in range(12)]
TREE = np.array((3.6, 0, 1.0)); TS = 1.6; TR = 0.15 * TS
WC = (236, 214, 178); TRIM = (250, 248, 240)
def gate_angle(tm):
    if SC['leave'][0] <= tm < SC['leave'][1]:
        tc = SC['leave'][0] + 2.45
        return 1.5 * (1 - ease((tm - tc) / 0.35))
    return 1.5
def yard(fr, tm, lamp=False, gate=1.5, door=0.0):
    tr, cl = cache('lawn', lawn_tris); fr.tris(tr, cl, 0)
    tr, cl = cache('far', far_tris); fr.tris(tr, cl, 0)
    for k in range(10):
        x0 = -20 + 4 * k
        bx(fr, x0, x0 + 4, -0.03, 0.01, -4.0, -2.6, (205, 200, 195), 0, 0.02)
        bx(fr, x0, x0 + 4, -0.06, -0.02, -8.0, -4.0, (72, 74, 82), 0, 0.02)
        bx(fr, x0, x0 + 4, -0.03, 0.01, -9.4, -8.0, (205, 200, 195), 0, 0.02)
    for k in range(3):
        bx(fr, -12 + 9 * k, -11 + 9 * k, -0.05, -0.02, -6.05, -5.95, (235, 225, 120), 0, 0)
    for x, z in STONES:
        fr.mesh(SHM, C(T(x, 0.003, z), S(0.32, 0.002, 0.22)), (176, 172, 165), layer=1, jit=0.05, cull=False)
    # porch deck (ground layer, segmented planks) + step
    for i in range(4):
        for j in range(7):
            x0 = -2 + i; z0 = 4.6 + 0.2 * j
            bx(fr, x0, x0 + 1, DH - 0.04, DH, z0, z0 + 0.2, np.array(DECK) * (1 + 0.05 * ((i + j) % 2)), 0, 0.02)
    for i in range(4): bx(fr, -2 + i, -1 + i, 0, DH - 0.04, 4.6, 4.64, np.array(DECK) * 0.8, 0, 0.02)
    bx(fr, -0.8, 0.8, 0, 0.22, 4.3, 4.6, np.array(DECK) * 0.95, 0, 0.02)
    # house facade (starts at deck height behind the porch)
    for x0, x1 in ((-4.5, -2.0), (2.0, 4.5)):
        bx(fr, x0, x1, 0, 0.8, 6.0, 6.2, WC)
    for x0, x1, y0, y1 in ((-4.5, -3.0, 0.8, 3.0), (-1.8, -0.55, 0.8, 3.0), (0.55, 1.8, 0.8, 3.0), (3.0, 4.5, 0.8, 3.0),
                           (-3.0, -1.8, 0.8, 1.25), (-3.0, -1.8, 2.15, 3.0), (1.8, 3.0, 0.8, 1.25), (1.8, 3.0, 2.15, 3.0), (-0.55, 0.55, 2.45, 3.0)):
        bx(fr, x0, x1, y0, y1, 6.0, 6.2, WC)
    for x0, x1 in ((-2.0, -1.8), (1.8, 2.0)): bx(fr, x0, x1, DH, 0.8, 6.0, 6.2, WC)
    bx(fr, -1.8, -0.55, DH, 0.8, 6.0, 6.2, WC); bx(fr, 0.55, 1.8, DH, 0.8, 6.0, 6.2, WC)
    for sx in (-1, 1):
        cx = sx * 2.4
        bx(fr, cx - 0.6, cx + 0.6, 1.25, 2.15, 6.05, 6.15, (200, 225, 240) if not lamp else (255, 214, 150), 4, 0)
        for x0, x1, y0, y1 in ((cx - 0.66, cx + 0.66, 1.19, 1.25), (cx - 0.66, cx + 0.66, 2.15, 2.21), (cx - 0.66, cx - 0.6, 1.25, 2.15), (cx + 0.6, cx + 0.66, 1.25, 2.15), (cx - 0.03, cx + 0.03, 1.25, 2.15)):
            bx(fr, x0, x1, y0, y1, 5.96, 6.02, TRIM, 4, 0)
        bx(fr, cx - 0.7, cx + 0.7, 1.14, 1.2, 5.9, 6.02, TRIM, 4, 0)
    bx(fr, -0.55, 0.55, DH, 2.45, 6.9, 6.95, (120, 92, 70), 4, 0); bx(fr, -0.55, 0.55, DH - 0.02, DH, 6.0, 6.95, (130, 95, 66), 0, 0)
    bx(fr, -0.6, -0.55, DH, 2.45, 6.0, 6.95, (140, 110, 85), 4, 0); bx(fr, 0.55, 0.6, DH, 2.45, 6.0, 6.95, (140, 110, 85), 4, 0)
    bx(fr, -0.55, 0.55, 2.42, 2.47, 6.0, 6.95, (110, 85, 65), 4, 0)
    Dm = C(T(-0.5, 0, 6.0), Ry(-door))
    fr.mesh(BOX, C(Dm, T(0.5, (DH + 2.42) / 2, -0.025), S(1.0, 2.42 - DH, 0.05)), (70, 110, 150), jit=0.02)
    for yy in (1.0, 1.9): fr.mesh(BOX, C(Dm, T(0.5, yy, -0.055), S(0.72, 0.6, 0.012)), (62, 98, 136), jit=0)
    fr.mesh(ICO0, C(Dm, T(0.88, 1.4, -0.07), S(0.04)), GOLD, jit=0)
    for x0, x1, y0, y1 in ((-0.6, -0.5, DH, 2.5), (0.5, 0.6, DH, 2.5), (-0.6, 0.6, 2.42, 2.5)):
        bx(fr, x0, x1, y0, y1, 5.94, 6.01, TRIM, 4, 0)
    for k in range(4): bx(fr, 4.5, 4.6, 0, 3.0, 6.0 + k, 7.0 + k, WC); bx(fr, -4.6, -4.5, 0, 3.0, 6.0 + k, 7.0 + k, WC)
    fr.mesh(PRISM, C(T(0, 3.0, 8.0), Ry(math.pi / 2), S(4.4, 1.6, 9.6)), (120, 70, 60), jit=0.04)
    # porch light, posts, porch roof
    fr.mesh(BOX, C(T(0.85, 2.0, 5.97), S(0.14, 0.22, 0.06)), (255, 220, 150) if lamp else (220, 215, 200), jit=0, emit=lamp)
    for sx in (-1, 1): bx(fr, sx * 1.9 - 0.06, sx * 1.9 + 0.06, DH, 2.6, 4.66, 4.78, TRIM)
    for i in range(4): bx(fr, -2.1 + i * 1.05, -1.05 + i * 1.05, 2.6, 2.7, 4.5, 6.0, (110, 66, 56))
    # bushes
    for x in (-3.4, -2.6, 2.7, 3.5):
        fr.mesh(ICO0, C(T(x, 0.3, 5.55), S(0.45, 0.38, 0.4)), (58, 120, 58), jit=0.08)
    # fence with gate
    for k in range(76):
        x = -9.0 + 0.24 * k
        if abs(x) < 0.62: continue
        bx(fr, x - 0.055, x + 0.055, 0, 0.9, -2.52, -2.48, TRIM, 4, 0.02)
        fr.mesh(BOX, C(T(x, 0.9, -2.5), Rz(math.pi / 4), S(0.078, 0.078, 0.04)), TRIM, jit=0)
    for k in range(14):
        x0 = -9.0 + 1.2 * k + (0 if k < 7 else 0)
        for yy in (0.28, 0.68):
            a, b = max(x0, -9.0), min(x0 + 1.2, 9.0)
            if a < -0.62 < b: b = -0.62
            if a < 0.62 < b: a = 0.62
            if -0.62 <= a and b <= 0.62: continue
            bx(fr, a, b, yy - 0.035, yy + 0.035, -2.47, -2.45, TRIM, 4, 0)
    G = C(T(-0.6, 0, -2.5), Ry(gate))
    for k in range(5):
        xl = 0.14 + 0.235 * k
        fr.mesh(BOX, C(G, T(xl, 0.45, 0), S(0.11, 0.9, 0.04)), TRIM, jit=0.02)
        fr.mesh(BOX, C(G, T(xl, 0.9, 0), Rz(math.pi / 4), S(0.078, 0.078, 0.04)), TRIM, jit=0)
    for yy in (0.28, 0.68): fr.mesh(BOX, C(G, T(0.6, yy, 0.03), S(1.16, 0.07, 0.02)), TRIM, jit=0)
    # mailbox
    bx(fr, 1.15, 1.23, 0, 1.0, -2.85, -2.77, (110, 80, 55))
    fr.mesh(BOX, C(T(1.19, 1.1, -2.8), S(0.26, 0.22, 0.45)), (60, 70, 90), jit=0.02)
    # yard tree, neighbours, street
    tree2(fr, TREE[0], TREE[2], TS)
    tree2(fr, -6.5, 3.5, 1.5); tree2(fr, 7.5, 4.0, 1.4)
    for x, wc, rc in ((-9, (240, 210, 170), (150, 70, 60)), (-2, (200, 215, 235), (80, 90, 120)), (5, (235, 225, 190), (130, 80, 60)), (12, (220, 200, 210), (100, 70, 80))):
        house2(fr, x, -13.5, wc, rc, 0.0)
    for x, z, s in ((-5.5, -10.5, 1.3), (1.5, -10.6, 1.2), (8.5, -10.5, 1.4)): tree2(fr, x, z, s)
    house2(fr, 11.5, 7.0, (235, 225, 190), (130, 80, 60), math.pi / 2)
    house2(fr, -11.5, 7.0, (200, 215, 235), (80, 90, 120), -math.pi / 2)
    car(fr, 4.2, -4.9, (200, 60, 55))

def env_day():
    return dict(sky=[(0, (70, 150, 230)), (1, (200, 230, 250))], fog=(205, 228, 245), dens=0.012, light=(0.45, 0.8, -0.4),
                lcol=(1.0, 0.98, 0.94), amb=0.56, dif=0.5, skyamb=(0.04, 0.04, 0.06), under=(92, 158, 68))
def env_gold():
    return dict(sky=[(0, (70, 80, 150)), (0.6, (235, 140, 100)), (1, (255, 200, 130))], fog=(240, 170, 120), dens=0.014, light=(-0.5, 0.55, -0.6),
                lcol=(1.0, 0.82, 0.62), amb=0.52, dif=0.52, skyamb=(0.08, 0.05, 0.08), under=(96, 130, 70))

# ================= characters =================
MOUTH = None
def mo(f): return float(MOUTH[min(f, len(MOUTH) - 1)])
OWNER = dict(shirt=(200, 90, 80), pants=(55, 60, 85), hair=(60, 40, 28))
DELIV = dict(shirt=(122, 88, 52), pants=(96, 70, 42), hair=(40, 30, 25), cap=(110, 78, 46))
def max_(fr, root, tm, f, glow=None, **k):
    m = mo(f)
    if glow is None: glow = 0.25 + 0.75 * min(1, m * 1.6)
    k.setdefault('mo', 0.75 * m)
    k['hpitch'] = k.get('hpitch', 0.0) - 0.06 * m
    return dog(fr, root, tm, device=glow, seed=0.4, **k)

SQ = np.array((150, 104, 68)); SQB = np.array((228, 204, 172))
def squirrel(fr, root, tm, run=0.0, phase=0.0):
    hop = abs(math.sin(phase)) * 0.07 * run
    R = C(root, T(0, hop, 0)); A = lambda m, M, c, **k: fr.mesh(m, C(R, M), c, **k)
    A(ICO1, C(T(0, 0.1, 0), Rx(-0.5 + 0.4 * run), S(0.07, 0.085, 0.11)), SQ)
    A(ICO1, C(T(0, 0.09, 0.05), S(0.05, 0.055, 0.05)), SQB)
    nib = 0.015 * math.sin(tm * 18) * (1 - run)
    hm = C(R, T(0, 0.19 - 0.05 * run + nib, 0.09 + 0.04 * run))
    fr.mesh(ICO1, C(hm, S(0.052, 0.05, 0.058)), SQ)
    for sx in (-1, 1):
        fr.mesh(BOX, C(hm, T(sx * 0.03, 0.012, 0.042), S(0.014, 0.016, 0.01)), DARK, jit=0)
        fr.mesh(CONE5, C(hm, T(sx * 0.03, 0.04, -0.01), S(0.016, 0.04, 0.016)), SQ)
        A(BOX, C(T(sx * 0.04, 0.02, 0.06 + 0.04 * math.sin(phase) * run), S(0.025, 0.04, 0.03)), SQ * 0.9)
        A(BOX, C(T(sx * 0.05, 0.03, -0.05 - 0.04 * math.sin(phase) * run), S(0.03, 0.05, 0.06)), SQ * 0.9)
    sw = 0.25 * math.sin(tm * 5)
    for k, (y, z, s) in enumerate(((0.12, -0.11, 0.06), (0.22, -0.15, 0.075), (0.32, -0.12, 0.07), (0.38, -0.06, 0.05))):
        A(ICO0, C(Rz(sw * k * 0.3), T(0, y * (1 - 0.6 * run), z - 0.08 * run * k), S(s * 0.8, s, s * 0.9)), SQ * (1.05 + 0.05 * k))

def delivery(fr, p, yaw, tm, walk, d):
    pph = d * 3.6
    person(fr, C(T(*p), Ry(yaw)), tm, walk=walk, phase=pph, reach=0.6, reach2=0.6, **DELIV)
    bob = -0.9 * (1 - math.cos(abs(math.sin(pph)) * 0.5 * walk))
    fr.mesh(BOX, C(T(*p), Ry(yaw), T(0, 1.02 + bob, 0.45), S(0.5, 0.34, 0.4)), (196, 156, 104), jit=0.02)
    fr.mesh(BOX, C(T(*p), Ry(yaw), T(0, 1.192 + bob, 0.45), S(0.1, 0.006, 0.405)), (225, 205, 160), jit=0)

# ================= scenes =================
DOG_P = np.array((-0.72, DH, 5.05)); OWN_P = np.array((-1.3, 0.46, 4.9))
def owner_sit(fr, tm, head=0.6, turn=0.0, lean=0.35):
    shadow(fr, OWN_P[0], OWN_P[2] - 0.45, 0.25, 0.2, LAWN)
    person(fr, C(T(*OWN_P), Ry(math.pi)), tm, sit=True, bench=True, lean=lean, headdown=head, hturn=turn, brow=0.22, **OWNER)

def porch_pair(fr, tm, f, look=0.6, roll=0.0, perk=0.0, lean=-0.14, oh=0.15, ot=-0.45, ol=0.1, sad=0.0, closed=False, glow=None):
    yard(fr, tm, lamp=True, door=1.3)
    owner_sit(fr, tm, head=oh, turn=ot, lean=ol)
    shadow(fr, DOG_P[0], DOG_P[2], 0.28, 0.4, DECK, y=DH + 0.006)
    max_(fr, C(T(*DOG_P), Ry(math.pi), Rz(lean)), tm, f, glow=glow, sit=True, hyaw=look, hroll=roll, perk=perk, sad=sad, wag=0.5, closed=closed)

CU_TWO = dict(pos=(-0.35, 1.28, 2.2), tgt=(-1.0, 1.12, 5.0), fov=44)
CU_PUNCH = dict(pos=(-0.58, 1.4, 2.8), tgt=(-0.86, 1.28, 5.0), fov=41)
def camlerp(a, b, p):
    return dict(pos=tuple(lerp(a['pos'], b['pos'], p)), tgt=tuple(lerp(a['tgt'], b['tgt'], p)), fov=a['fov'] + (b['fov'] - a['fov']) * p)

def sc_hook(fr, tm, lt, f):
    glow = 1.0 if (tm < 0.12 or 0.2 < tm < 0.3) else 0.55 + 0.25 * math.sin(tm * 6)
    porch_pair(fr, tm, f, look=0.0, roll=0.28, perk=0.6, oh=0.05, ot=-0.5, ol=0.05, glow=glow)
    p = ease(lt / (SC['hook'][1] - SC['hook'][0]))
    cam = camlerp(CU_PUNCH, dict(pos=(-0.6, 1.4, 3.0), tgt=(-0.86, 1.29, 5.0), fov=41), p)
    return cam, env_gold(), (2.6, 2.2)

def sc_end(fr, tm, lt, f):
    t_also = L[12]['start']; u = ease((tm - t_also + 0.05) / 0.3)
    t_bf = word_t(12, 'breakfast'); r = ease((tm - t_bf) / 0.25)
    porch_pair(fr, tm, f, look=0.65 * (1 - u), roll=0.28 * r, perk=0.6 * u, oh=0.05 + 0.1 * (1 - u), ot=-0.5, ol=0.05)
    cam = camlerp(CU_TWO, CU_PUNCH, ease((tm - t_also) / 0.25))
    return cam, env_gold(), (2.6, 2.2)

def sc_morning(fr, tm, lt, f):
    yard(fr, tm)
    p = np.array((0.95, DH, 5.35))
    tb, ta = word_t(1, 'breakfast'), word_t(1, 'ago')
    down = ease((tm - tb + 0.1) / 0.25) * (1 - ease((tm - ta + 0.15) / 0.25))
    tilt = 0.3 * ease((tm - ta + 0.1) / 0.2)
    shadow(fr, p[0], p[2], 0.28, 0.4, DECK, y=DH + 0.006)
    fr.mesh(CYL8, C(T(p[0], DH, p[2] - 0.62), S(0.19, 0.08, 0.19)), (215, 60, 60), jit=0.02)
    fr.mesh(CYL8, C(T(p[0], DH + 0.081, p[2] - 0.62), S(0.15, 0.004, 0.15)), (150, 40, 44), jit=0)
    max_(fr, C(T(*p), Ry(math.pi)), tm, f, sit=True, hroll=tilt, hpitch=-0.15 + 0.6 * down, wag=1.2, perk=0.3)
    cam = dict(pos=(0.5, 1.3, 2.55), tgt=(0.9, 1.0, 5.3), fov=46)
    return cam, env_day(), None

BARK_P = np.array((0.35, DH, 4.85))
def deliv_state(tm):
    t0 = SC['door'][0]; zstop = 1.5; z = -3.2 + 1.15 * (tm - t0)
    walk = 1.0 if z < zstop else 0.0; z = min(z, zstop)
    return np.array((0.0, 0, z)), z + 3.2
def bark_hop(tm, times):
    h = 0.0
    for tb in times:
        x = (tm - tb + 0.05) / 0.28
        if 0 < x < 1: h = max(h, 0.09 * math.sin(math.pi * x))
    return h
def sc_door(fr, tm, lt, f):
    yard(fr, tm)
    p, d = deliv_state(tm)
    delivery(fr, p, 0.0, tm, ease((1.5 - p[2]) / 0.45), d)
    shadow(fr, p[0], p[2], 0.3, 0.25, LAWN)
    shadow(fr, BARK_P[0], BARK_P[2], 0.3, 0.45, DECK, y=DH + 0.006)
    if tm < L[3]['start'] - 0.25 or tm >= L[4]['start'] - 0.2:
        times = [word_t(2, 'intruder', 0), word_t(2, 'intruder', 1), word_t(4, 'intruder')]
        h = bark_hop(tm, times)
        max_(fr, C(T(BARK_P[0], BARK_P[1] + h, BARK_P[2]), Ry(math.pi)), tm, f, sit=False, hpitch=-0.2, perk=0.5, wag=0.6)
        k = 0.0 if tm < L[3]['start'] else ease((tm - L[4]['start'] + 0.2) / 1.2)
        cam = dict(pos=(0.1, 0.95 + 0.05 * k, 2.45 + 0.3 * k), tgt=(0.35, 1.15, 4.9), fov=48)
    else:
        tilt = 0.3 * ease((tm - L[3]['start']) / 0.2)
        max_(fr, C(T(*BARK_P), Ry(math.pi)), tm, f, sit=True, hroll=tilt, hyaw=-0.15, perk=0.4, wag=1.4)
        cam = dict(pos=(1.05, 1.62, 5.8), tgt=(-0.05, 0.75, 1.2), fov=52)
    return cam, env_day(), None

DOG_SQ0 = np.array((0.3, 0, 3.4)); DOG_SQ1 = np.array((2.75, 0, 0.55))
_d = DOG_SQ1 - DOG_SQ0; DIR_SQ = _d / np.linalg.norm(_d)
FACE_TREE = math.atan2(TREE[0] - DOG_SQ1[0], TREE[2] - DOG_SQ1[2])
SQ_CAM = np.array((4.0, 0.9, -1.4)); SQ0 = np.array((2.2, 0, 2.3)); _c = SQ_CAM - TREE; _c[1] = 0; _c /= np.linalg.norm(_c)
SQ_BASE = TREE + _c * (TR + 0.08); SQ_BASE[1] = 0
def squirrel_state(tm):
    td = word_t(5, 'squirrel', 2)
    dist = np.linalg.norm(SQ_BASE - SQ0)
    s = max(0.0, tm - td) * 3.2
    if s < dist:
        p = SQ0 + (SQ_BASE - SQ0) * s / dist; yaw = math.atan2(*(SQ_BASE - SQ0)[[0, 2]]); return p, yaw, 0.0, s, 1.0 if s > 0 else 0.0
    tc = td + dist / 3.2; c = ease((tm - tc) / 0.12)
    y = max(0.0, tm - tc - 0.08) * 2.4
    yaw = math.atan2(*(-_c)[[0, 2]])
    return np.array((SQ_BASE[0], y, SQ_BASE[2])), yaw, c, dist + y, 1.0
def dog_sq_state(tm):
    t1 = word_t(5, 'squirrel', 1); t2 = word_t(5, 'squirrel', 2)
    full = np.linalg.norm(DOG_SQ1 - DOG_SQ0)
    creep = 0.25 * ease((tm - t1) / 0.6)
    s = creep + max(0.0, tm - t2 - 0.05) * 3.6
    s = min(s, full)
    run = 1.0 if (t2 + 0.05 < tm and s < full) else 0.0
    return DOG_SQ0 + (DOG_SQ1 - DOG_SQ0) * s / full, s, run
def sc_squirrel(fr, tm, lt, f):
    yard(fr, tm)
    yaw = math.atan2(DIR_SQ[0], DIR_SQ[2])
    if tm < L[6]['start'] - 0.25:
        sp, syaw, c, sd, srun = squirrel_state(tm)
        if sp[1] < 1.5:
            if sp[1] == 0: shadow(fr, sp[0], sp[2], 0.07, 0.1, LAWN)
            squirrel(fr, C(T(*sp), Ry(syaw), Rx(-math.pi / 2 * c), S(1.35)), tm, run=srun, phase=sd * 9)
        p, s, run = dog_sq_state(tm)
        up = ease((tm - word_t(5, 'squirrel', 2) - 0.9) / 0.3)
        arr = word_t(5, 'squirrel', 2) + 0.05 + np.linalg.norm(DOG_SQ1 - DOG_SQ0) / 3.6
        tu = ease((tm - arr) / 0.35); yw = yaw + (FACE_TREE - yaw) * tu
        shadow(fr, p[0], p[2], 0.3, 0.45, LAWN, yaw=yw)
        max_(fr, C(T(*p), Ry(yw)), tm, f, sit=False, run=run, phase=s * 4.4, hpitch=-0.75 * up, perk=0.8, wag=0.8)
        cam = dict(pos=tuple(SQ_CAM), tgt=(2.0, 0.75, 1.6), fov=62)
    else:
        p = DOG_SQ1.copy()
        shadow(fr, p[0], p[2], 0.3, 0.45, LAWN, yaw=yaw)
        ly = math.atan2(SQ_CAM[0] - p[0], SQ_CAM[2] - p[2]) + 0.35
        max_(fr, C(T(*p), Ry(ly)), tm, f, lie=True, sad=1.0, hpitch=0.12, wag=0.0, hyaw=-0.2)
        q = p + np.array((math.sin(ly - 0.35), 0, math.cos(ly - 0.35))) * 2.6
        cam = dict(pos=(q[0] - 0.4, 0.85, q[2]), tgt=(p[0], 0.2, p[2]), fov=44)
    return cam, env_day(), None

def owner_leave(tm):
    t0 = SC['leave'][0]; lt = tm - t0
    z = 0.0 - 1.45 * lt
    if z > -3.4:
        return np.array((0.0, 0, z)), math.pi, 1.0, -z
    tz = (0.0 + 3.4) / 1.45; u = ease((lt - tz) / 0.4)
    x = max(0.0, lt - tz - 0.15) * 1.45
    return np.array((x, 0, -3.4)), math.pi - math.pi / 2 * u, 1.0, 3.4 + x + 0.3 * u
def dog_leave(tm):
    t0 = SC['leave'][0]; lt = tm - t0
    z0, z1 = 1.7, -2.05
    s = min(lt * 1.2, z0 - z1)
    return np.array((0.0, 0, z0 - s)), s, s < z0 - z1
def sc_leave(fr, tm, lt, f):
    yard(fr, tm, gate=gate_angle(tm))
    p, yaw, walk, d = owner_leave(tm)
    shadow(fr, p[0], p[2], 0.3, 0.25, LAWN, yaw=yaw)
    person(fr, C(T(*p), Ry(yaw)), tm, walk=walk, phase=d * 3.6, bag=True, **OWNER)
    q, s, moving = dog_leave(tm)
    shadow(fr, q[0], q[2], 0.3, 0.45, LAWN)
    t_ok = L[8]['start']
    sad = ease((tm - t_ok) / 0.5)
    look = math.atan2(p[0] - q[0], -(p[2] - q[2])) * 0.6 * ease((tm - t_ok) / 0.6)
    tstop = SC['leave'][0] + (1.7 + 2.05) / 1.2; x = (tm - tstop) / 0.3
    hop = 0.06 * math.sin(math.pi * x) if 0 < x < 1 else 0.0
    max_(fr, C(T(q[0], hop, q[2]), Ry(math.pi)), tm, f, sit=not moving and x > 0.5, run=0.55 if moving else 0.0, phase=s * 4.4, sad=sad, hyaw=-look, wag=0.8 * (1 - sad), perk=0.4 * (1 - sad))
    k = ease((tm - L[8]['start']) / 2.5)
    cam = dict(pos=tuple(lerp((0.7, 1.2, -5.4), (0.2, 1.05, -4.4), k)), tgt=tuple(lerp((0.0, 0.78, -1.3), (0.0, 0.85, -2.0), k)), fov=50)
    return cam, env_day(), None

DOOR_IN = np.array((0.0, DH, 6.45))
def dog_comfort(tm):
    lt = tm - SC['comfort'][0]
    a = DOOR_IN; b = DOG_P.copy(); full = np.linalg.norm(b - a)
    s = min(max(0.0, lt - 0.5) * 0.85, full); p = a + (b - a) * s / full
    tt = 0.5 + full / 0.85
    u = ease((lt - tt) / 0.45)
    return p, s, s < full, u, tt
def sc_comfort(fr, tm, lt, f):
    if tm < L[10]['start'] - 0.25:
        yard(fr, tm, lamp=True, door=1.3)
        owner_sit(fr, tm, head=0.65, turn=0.0, lean=0.38)
        p, s, moving, u, tt = dog_comfort(tm)
        y0 = math.atan2(*(DOG_P - DOOR_IN)[[0, 2]]); yaw = y0 + (-math.pi - y0) * u
        x = (lt - tt - 0.25) / 0.3
        hop = 0.06 * math.sin(math.pi * x) if 0 < x < 1 else 0.0
        sit = not moving and x > 0.5
        shadow(fr, p[0], p[2], 0.3, 0.45, DECK, y=DH + 0.006, yaw=yaw)
        max_(fr, C(T(p[0], p[1] + hop, p[2]), Ry(yaw)), tm, f, sit=sit, run=0.5 if moving else 0.0, phase=s * 4.4, sad=0.5, wag=0.3, hyaw=0.3 * u)
        cam = dict(pos=(-0.6, 1.3, 1.75), tgt=(-0.82, 0.92, 5.2), fov=50)
        return cam, env_gold(), None
    k = ease((tm - L[11]['start']) / 0.8)
    porch_pair(fr, tm, f, look=0.65, roll=0.0, perk=0.0, lean=-0.14, oh=0.6 - 0.45 * k, ot=-0.5 * k, ol=0.35 - 0.3 * k, sad=0.4 * (1 - k))
    cam = dict(CU_TWO); cam['pos'] = tuple(np.array(cam['pos']) + np.array((0, 0, 0.35 * (1 - ease((tm - L[10]['start']) / 4)))))
    return cam, env_gold(), (2.6, 2.2)

FUN = dict(hook=sc_hook, morning=sc_morning, door=sc_door, squirrel=sc_squirrel, leave=sc_leave, comfort=sc_comfort, end=sc_end)

# ================= audio =================
def build_audio():
    import music_translator as music
    MSR = music.SR
    N = int(TOTAL * SR) + SR
    dogv = np.zeros(N); vo = np.zeros(int(TOTAL * MSR) + MSR)
    for m in meta:
        a, _ = sf.read(f"{BASE}/vo/{m['i']:02d}.wav"); s0 = int(m['start'] * SR)
        if m['sp'] == 'T': dogv[s0:s0 + len(a)] += a
        n2 = int(round(len(a) * MSR / SR)); a2 = np.fft.irfft(np.fft.rfft(a), n2) * (n2 / len(a))
        i0 = int(m['start'] * MSR); vo[i0:i0 + n2] += a2[:len(vo) - i0]
    M = dict(sad=L[8]['start'] - 0.1, warm=L[10]['start'] - 0.15, loop=L[12]['start'] - 0.05,
             tstarts=[m['start'] for m in meta if m['sp'] == 'T'],
             barks=[word_t(2, 'intruder', 0) - 0.12, word_t(2, 'intruder', 1) - 0.12, word_t(4, 'intruder') - 0.12, L[4]['end'] + 0.1],
             chitter=[word_t(5, 'squirrel', 2) - 0.1, L[5]['end'] + 0.2], gate=SC['leave'][0] + 2.8,
             cuts=[SC[s][0] for s in ('morning', 'door', 'squirrel', 'leave')] + [L[3]['start'] - 0.25, L[4]['start'] - 0.2, L[6]['start'] - 0.25],
             crossfade=SC['comfort'][0])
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
    if c['sp'] == 'T':
        tag = 'TRANSLATED'; tw = font(38).getlength(tag) / 2 + 34
        d.rounded_rectangle((540 - tw, y0 - 125, 540 + tw, y0 - 70), 28, fill=(20, 150, 170))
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

CARDS = {'morning': '7:11 AM', 'leave': '8:30 AM', 'comfort': '6:47 PM'}

def shot(s, tm, lt, f):
    fr = Frame()
    cam, env, dof = FUN[s](fr, tm, lt, f)
    hh = 0.008
    cam['pos'] = tuple(np.array(cam['pos']) + hh * np.array((math.sin(tm * 1.1), 0.8 * math.sin(tm * 1.6 + 1), 0.5 * math.sin(tm * 0.8 + 2))))
    cam['tgt'] = tuple(np.array(cam['tgt']) + 1.6 * hh * np.array((math.sin(tm * 0.7 + 2), math.sin(tm * 0.9), 0)))
    return render(fr, cam, env, W, H, ss=2, dof=dof)

def frame(f):
    tm = f / FPS
    s = scene_at(tm); lt = tm - SC[s][0]
    img = shot(s, tm, lt, f)
    if s == 'comfort' and lt < 0.5:
        prev = ORDER[ORDER.index(s) - 1]
        img = Image.blend(shot(prev, tm, tm - SC[prev][0], f), img, ease(lt / 0.5))
    img = ImageChops.multiply(img.point(LUT), VIG)
    d = ImageDraw.Draw(img)
    if s == 'hook':
        sc = 1 + 0.18 * max(0, 1 - (tm - 0.05) / 0.2) if tm > 0.05 else 1.18
        big(d, 250, 'WE PUT A TRANSLATOR', int(70 * sc)); big(d, 350, 'ON OUR DOG', int(100 * sc), (255, 222, 0))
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
