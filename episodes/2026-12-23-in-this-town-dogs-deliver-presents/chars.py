import math
import numpy as np
from engine import *

# ================= characters =================
FUR = np.array((214, 150, 72)); EAR = np.array((150, 92, 42)); CREAM = np.array((245, 222, 182))
DARK = (30, 24, 24); RED = (205, 35, 45); GOLD = (250, 200, 50)

def dog(fr, root, tm, sit=True, mo=0.0, hyaw=0.0, hpitch=0.0, wag=1.0, run=0.0, fur=FUR, ear=EAR, collar=True, sad=0.0, snout=None, phase=None,
        lie=False, hroll=0.0, perk=0.0, seed=0.0, head=1.0, closed=False, device=None, bowl=False):
    gp = tm * 16 if phase is None else phase
    if lie: sit = False
    if not sit and not lie:
        sw_abs = abs(math.sin(gp)) * 0.75 * run
        root = C(root, T(0, -0.5 * (1 - math.cos(sw_abs)), 0))
    CREAM = snout if snout is not None else globals()['CREAM']
    A = lambda m, M, c, **k: fr.mesh(m, C(root, M), c, **k)
    if lie:
        A(ICO1, C(T(0, 0.25, -0.06), S(0.25, 0.2, 0.44)), fur)
        A(ICO1, C(T(0, 0.23, 0.24), S(0.2, 0.17, 0.18)), CREAM * 0.97)
        for sx in (-1, 1):
            A(BOX, C(T(sx * 0.11, 0.06, 0.42), S(0.1, 0.1, 0.34)), fur)
            A(BOX, C(T(sx * 0.11, 0.05, 0.6), S(0.11, 0.08, 0.1)), CREAM)
            A(ICO0, C(T(sx * 0.17, 0.15, -0.26), S(0.12, 0.13, 0.22)), fur)
        A(CONE5, C(T(0, 0.12, -0.46), Ry(math.sin(tm * 7) * 0.5 * wag), Rx(-1.5), S(0.06, 0.42, 0.06)), fur)
        hp = (0, 0.44, 0.42)
    elif sit:
        A(ICO1, C(T(0, 0.42, -0.08), Rx(-0.85), S(0.23, 0.22, 0.36)), fur)
        A(ICO1, C(T(0, 0.66, 0.1), S(0.2, 0.24, 0.19)), CREAM * 0.97)
        for sx in (-1, 1):
            A(ICO0, C(T(sx * 0.15, 0.16, -0.17), S(0.12, 0.16, 0.2)), fur)
            A(BOX, C(T(sx * 0.15, 0.035, 0.05), S(0.1, 0.07, 0.18)), fur * 0.95)
            A(CYL6, C(T(sx * 0.1, 0.0, 0.17), S(0.06, 0.62, 0.06)), fur)
            A(BOX, C(T(sx * 0.1, 0.035, 0.22), S(0.1, 0.07, 0.14)), CREAM)
        A(CONE5, C(T(0, 0.08, -0.36), Ry(math.sin(tm * 9) * 0.6 * wag), Rx(-1.42), S(0.06, 0.42, 0.06)), fur)
        hp = (0, 1.02, 0.14)
    else:
        A(ICO1, C(T(0, 0.58, -0.02), S(0.24, 0.24, 0.42)), fur)
        A(ICO1, C(T(0, 0.64, 0.24), S(0.21, 0.25, 0.2)), CREAM * 0.97)
        for k, (lx, lz) in enumerate(((-0.14, 0.27), (0.14, 0.27), (-0.14, -0.27), (0.14, -0.27))):
            sw = math.sin(gp + (k in (1, 2)) * math.pi) * 0.75 * run
            A(CYL6, C(T(lx, 0.5, lz), Rx(sw), T(0, -0.5, 0), S(0.065, 0.5, 0.065)), fur)
            A(BOX, C(T(lx, 0.5, lz), Rx(sw), T(0, -0.47, 0.04), S(0.1, 0.07, 0.15)), CREAM)
        A(CONE5, C(T(0, 0.7, -0.4), Ry(math.sin(tm * 14) * 0.6 * wag), Rx(-0.9), S(0.06, 0.42, 0.06)), fur)
        hp = (0, 0.9 + abs(math.sin(gp * 0.5)) * 0.04 * run, 0.42)
    Hm = C(root, T(*hp), Ry(hyaw), Rx(hpitch - 0.07 * max(0, min(1, mo))), Rz(hroll), S(head))
    B = lambda m, M, c, **k: fr.mesh(m, C(Hm, M), c, **k)
    B(ICO1, C(T(0, 0.05, 0), S(0.2, 0.19, 0.21)), fur)
    B(BOX, C(T(0, -0.01, 0.2), S(0.17, 0.11, 0.2)), CREAM)
    B(BOX, C(T(0, 0.045, 0.305), S(0.08, 0.06, 0.04)), DARK, jit=0)
    op = max(0, min(1, mo))
    B(BOX, C(T(0, -0.06, 0.12), Rx(op * 0.55), T(0, 0, 0.09), S(0.15, 0.045, 0.17)), CREAM * 0.93)
    if op > 0.08:
        B(BOX, C(T(0, -0.055, 0.16), S(0.12, 0.03 + 0.07 * op, 0.12)), (110, 25, 35), jit=0)
        B(BOX, C(T(0, -0.06, 0.12), Rx(op * 0.55), T(0, 0.03, 0.08), S(0.09, 0.02, 0.1)), (235, 110, 130), jit=0)
    blink = closed or ((tm + seed * 1.3) % 3.4) < 0.11
    for sx in (-1, 1):
        if blink:
            B(BOX, C(T(sx * 0.095, 0.085, 0.185), S(0.04, 0.008, 0.03)), DARK, jit=0)
        else:
            B(BOX, C(T(sx * 0.095, 0.09 - 0.012 * sad, 0.18), Rz(sx * 0.25 * sad), S(0.038, 0.045 - 0.015 * sad, 0.03)), DARK, jit=0)
            B(BOX, C(T(sx * 0.095 + 0.01, 0.1 - 0.01 * sad, 0.196), S(0.013, 0.013, 0.01)), (255, 255, 255), jit=0)
        if sad > 0.3:
            B(BOX, C(T(sx * 0.095, 0.135, 0.19), Rz(-sx * 0.35 * sad), S(0.05, 0.012, 0.01)), np.array(fur) * 0.7, jit=0)
        flap = math.sin(tm * 6 + sx) * 0.06 + 0.12 * run * math.sin(tm * 16)
        B(BOX, C(T(sx * 0.18, 0.15, -0.02), Rz(sx * (0.3 + 0.2 * sad - 0.35 * perk + flap)), T(0, -0.13, 0), S(0.06, 0.28, 0.15)), ear)
    if collar:
        cm = C(root, T(hp[0], hp[1] - 0.2, hp[2] - 0.03), Rx(0.35 if not sit else 0.15)) if not lie else C(root, T(0, 0.3, 0.33), Rx(0.6))
        fr.mesh(CYL8, C(cm, S(0.15, 0.05, 0.15)), RED, jit=0.03)
        if device is None:
            fr.mesh(CYL6, C(cm, T(0, -0.04, 0.16), Rx(1.4), S(0.035, 0.015, 0.035)), GOLD, jit=0)
        else:
            g = max(0.0, min(1.0, device))
            fr.mesh(BOX, C(cm, T(0, -0.07, 0.17), Rx(-0.15), S(0.15, 0.11, 0.06)), (44, 48, 58), jit=0)
            fr.mesh(BOX, C(cm, T(0, -0.055, 0.203), Rx(-0.15), S(0.1, 0.035, 0.01)), tuple(np.array((30, 70, 90)) + np.array((90, 175, 165)) * g), jit=0, emit=True)
            for k in range(3): fr.mesh(BOX, C(cm, T(-0.04 + 0.04 * k, -0.1, 0.2), Rx(-0.15), S(0.022, 0.012, 0.01)), (20, 22, 28), jit=0)
    if bowl:
        fr.mesh(CYL8, C(Hm, T(0, -0.07, 0.36), Rx(1.25), S(0.2, 0.07, 0.2)), (215, 60, 60), jit=0.02)
        fr.mesh(CYL8, C(Hm, T(0, -0.07, 0.36), Rx(1.25), T(0, 0.071, 0), S(0.16, 0.004, 0.16)), (175, 45, 48), jit=0)
    return Hm

SKIN = np.array((226, 180, 145)); HAIR = (70, 45, 30)
def person(fr, root, tm, shirt, pants, hair=HAIR, walk=0.0, sit=False, lean=0.0, headdown=0.0, reach=0.0, cap=None, bag=False, phase=None, reach2=0.0, eyes=True, hturn=0.0, bench=False, brow=-0.12,
           ears=None, perk=0.0, ear_s=1.0, tail=None, wag=0.0, long_hair=False, tail_s=1.0):
    pph = tm * 7 if phase is None else phase
    if not sit and walk:
        root = C(root, T(0, -0.9 * (1 - math.cos(abs(math.sin(pph)) * 0.5 * walk)), 0))
    A = lambda m, M, c, **k: fr.mesh(m, C(root, M), c, **k)
    if sit and bench:
        for sx in (-1, 1):
            A(BOX, C(T(sx * 0.11, 0.1, 0.22), S(0.16, 0.15, 0.46)), pants)
            A(BOX, C(T(sx * 0.11, -0.15, 0.43), S(0.14, 0.52, 0.15)), pants)
            A(BOX, C(T(sx * 0.11, -0.42, 0.5), S(0.12, 0.08, 0.26)), (50, 50, 55))
        tor = C(root, T(0, 0.12, -0.05), Rx(lean))
    elif sit:
        for sx in (-1, 1):
            A(BOX, C(T(sx * 0.11, 0.1, 0.42), S(0.16, 0.15, 0.86)), pants)
            A(BOX, C(T(sx * 0.11, 0.12, 0.9), S(0.12, 0.17, 0.1)), (50, 50, 55))
        tor = C(root, T(0, 0.12, -0.05), Rx(lean))
    else:
        ph = pph
        for k, sx in enumerate((-1, 1)):
            sw = math.sin(ph + k * math.pi) * 0.5 * walk
            A(BOX, C(T(sx * 0.1, 0.9, 0), Rx(sw), T(0, -0.45, 0), S(0.15, 0.9, 0.17)), pants)
            A(BOX, C(T(sx * 0.1, 0.9, 0), Rx(sw), T(0, -0.86, 0.05), S(0.13, 0.08, 0.27)), (50, 50, 55))
        tor = C(root, T(0, 0.88, 0), Rx(lean))
    Tm = lambda m, M, c, **k: fr.mesh(m, C(tor, M), c, **k)
    Tm(CYL6, C(T(0, 0, 0), S(0.2, 0.6, 0.14)), shirt)
    Tm(ICO0, C(T(0, 0.56, 0), S(0.25, 0.09, 0.15)), shirt)
    Tm(CYL6, C(T(0, 0.6, 0), S(0.055, 0.1, 0.055)), SKIN)
    for k, sx in enumerate((-1, 1)):
        if sit: a = -0.75
        else: a = -math.sin(pph + k * math.pi) * 0.5 * walk
        if reach and sx == 1: a = -1.4 * reach
        if reach2 and sx == -1: a = -1.4 * reach2
        am = C(tor, T(sx * 0.27, 0.55, 0), Rz(sx * 0.07), Rx(a))
        fr.mesh(BOX, C(am, T(0, -0.3, 0), S(0.1, 0.6, 0.11)), shirt)
        fr.mesh(ICO0, C(am, T(0, -0.63, 0), S(0.06)), SKIN)
    if bag:
        Tm(BOX, C(T(0.26, 0.05, 0.02), S(0.08, 0.26, 0.3)), (130, 85, 45))
        Tm(BOX, C(T(0, 0.3, 0), Rz(-0.75), S(0.05, 0.75, 0.16)), (110, 70, 35))
    if tail is not None and tail_s > 0.01:
        wa = math.sin(tm * 15) * 0.7 * wag
        fr.mesh(CONE5, C(tor, T(0, 0.04, -0.12), Ry(wa), Rx(-0.95 - 0.9 * (1 - min(1, wag + 0.3))), S(0.055 * tail_s, 0.38 * tail_s, 0.055 * tail_s)), tail)
    hm = C(tor, T(0, 0.72, 0), Ry(hturn), Rx(headdown))
    if long_hair:
        fr.mesh(BOX, C(hm, T(0, 0.06, -0.075), S(0.27, 0.34, 0.12)), hair)
        for sx in (-1, 1): fr.mesh(BOX, C(hm, T(sx * 0.125, 0.06, 0.0), S(0.04, 0.24, 0.12)), hair)
    if ears is not None and ear_s > 0.01:
        for sx in (-1, 1):
            flap = 0.08 * math.sin(tm * 7 + sx)
            ang = 0.55 + 1.95 * perk + flap
            E = C(hm, T(sx * 0.085, 0.25, 0.0), Rz(sx * ang), T(0, -0.11 * ear_s, 0))
            fr.mesh(BOX, C(E, S(0.12 * ear_s, 0.23 * ear_s, 0.035 * ear_s)), ears)
            fr.mesh(BOX, C(E, T(0, 0.01 * ear_s, 0.019 * ear_s), S(0.075 * ear_s, 0.17 * ear_s, 0.01)), np.array(ears) * 0.72, jit=0)
    fr.mesh(ICO1, C(hm, T(0, 0.12, 0), S(0.12, 0.145, 0.13)), SKIN)
    fr.mesh(ICO1, C(hm, T(0, 0.18, -0.025), S(0.13, 0.11, 0.13)), hair)
    if eyes:
        bl = 1.0 if (tm * 1.0 + 0.7) % 3.7 < 0.11 else 0.0
        for sx in (-1, 1):
            fr.mesh(BOX, C(hm, T(sx * 0.045, 0.135, 0.122), S(0.022, 0.03 * (1 - bl) + 0.004, 0.012)), (35, 28, 25), jit=0)
            fr.mesh(BOX, C(hm, T(sx * 0.047, 0.172, 0.118), Rz(sx * brow), S(0.04, 0.009, 0.01)), np.array(hair) * 0.9, jit=0)
    if cap is not None:
        fr.mesh(CYL8, C(hm, T(0, 0.2, 0), S(0.135, 0.07, 0.135)), cap)
        fr.mesh(BOX, C(hm, T(0, 0.21, 0.14), S(0.2, 0.025, 0.14)), cap)

# ================= environments =================
RNG = np.random.RandomState(7)
FURS = [np.array(c) for c in [(214, 150, 72), (140, 88, 48), (48, 42, 42), (236, 230, 220), (150, 148, 150), (240, 205, 150), (200, 110, 50), (95, 60, 35)]]

_cache = {}
def cached(k, fn):
    if k not in _cache: _cache[k] = fn()
    return _cache[k]

def lawn_env():
    xs = np.linspace(-30, 30, 31); zs = np.linspace(-14, 40, 30)
    X, Z = np.meshgrid(xs, zs); Y = RNG.uniform(-0.05, 0.05, X.shape) + np.maximum(0, Z - 18) * 0.12
    def cf(c): return np.array((95, 165, 70))[None] * (1 + RNG.uniform(-0.08, 0.08, (len(c), 1)))
    tr, cl = grid(xs, zs, Y, cf)
    return tr, cl

def house(fr, x, z, wc=(232, 205, 160), rc=(160, 60, 52), rot=0.0, s=1.0):
    R = C(T(x, 0, z), Ry(rot), S(s))
    fr.mesh(BOX, C(R, T(0, 1.4, 0), S(5, 2.8, 4)), wc, jit=0.03)
    fr.mesh(PRISM, C(R, T(0, 2.8, 0), S(5.6, 1.8, 4.6)), rc, jit=0.05)
    fr.mesh(BOX, C(R, T(0.4, 0.95, -2.01), S(1.0, 1.9, 0.05)), (110, 70, 40), jit=0)
    for wx in (-1.5, 1.8):
        fr.mesh(BOX, C(R, T(wx, 1.7, -2.01), S(0.9, 0.8, 0.05)), (250, 240, 200), jit=0)
        fr.mesh(BOX, C(R, T(wx, 1.7, -2.03), S(0.08, 0.8, 0.04)), (255, 255, 255), jit=0)
    fr.mesh(BOX, C(R, T(1.6, 3.4, 0.8), S(0.5, 1.2, 0.5)), (150, 80, 70))

def tree(fr, x, z, s=1.0, col=(60, 130, 60)):
    fr.mesh(CYL5, C(T(x, 0, z), S(0.15 * s, 1.2 * s, 0.15 * s)), (110, 75, 45))
    fr.mesh(CONE6, C(T(x, 0.9 * s, z), S(1.0 * s, 1.6 * s, 1.0 * s)), col)
    fr.mesh(CONE6, C(T(x, 1.8 * s, z), S(0.75 * s, 1.3 * s, 0.75 * s)), np.array(col) * 1.1)

# ================= palettes =================
def pal(name):
    if name == 'dawn':
        return dict(sky=[(0, (110, 150, 215)), (0.65, (235, 190, 190)), (1, (255, 215, 175))], fog=(240, 210, 190), dens=0.022,
                    light=(0.5, 0.6, -0.6), lcol=(1.0, 0.95, 0.88), amb=0.5, dif=0.6, skyamb=(0.05, 0.05, 0.1), sun_disc=((0.8, 0.12, 1), 60, (255, 240, 200)), under=(150, 175, 120))
    if name == 'morning':
        return dict(sky=[(0, (85, 150, 230)), (1, (210, 230, 245))], fog=(210, 228, 240), dens=0.018,
                    light=(0.5, 0.75, -0.5), lcol=(1.0, 0.98, 0.94), amb=0.5, dif=0.62, under=(100, 160, 80))
    if name == 'noon':
        return dict(sky=[(0, (60, 140, 230)), (1, (200, 230, 250))], fog=(200, 228, 248), dens=0.011,
                    light=(-0.3, 0.9, -0.3), lcol=(1, 1, 0.97), amb=0.52, dif=0.6, sun_disc=((-0.4, 0.95, 1), 40, (255, 250, 220)), under=(60, 130, 180))
    if name == 'sunset':
        return dict(sky=[(0, (55, 45, 110)), (0.55, (220, 105, 95)), (1, (255, 185, 110))], fog=(245, 160, 110), dens=0.013,
                    light=(0.0, 0.25, 1.0), lcol=(1.0, 0.75, 0.55), amb=0.42, dif=0.55, skyamb=(0.12, 0.06, 0.18), sun_disc=((0.05, 0.05, 1), 70, (255, 225, 150)), under=(120, 90, 110))
    if name == 'dusk':
        return dict(sky=[(0, (30, 25, 60)), (0.6, (130, 60, 85)), (1, (210, 100, 80))], fog=(170, 95, 90), dens=0.012,
                    light=(0.0, 0.3, 1.0), lcol=(0.9, 0.6, 0.5), amb=0.4, dif=0.5, skyamb=(0.1, 0.05, 0.15), sun_disc=((0.05, -0.005, 1), 70, (255, 160, 90)), under=(80, 60, 80))
    if name == 'blue':
        return dict(sky=[(0, (15, 22, 48)), (0.7, (55, 72, 115)), (1, (120, 135, 170))], fog=(105, 118, 150), dens=0.02,
                    light=(0.2, 0.5, 1.0), lcol=(0.65, 0.72, 0.95), amb=0.42, dif=0.38, skyamb=(0.05, 0.07, 0.14), under=(60, 70, 95))
    if name == 'room':
        return dict(bg=(60, 45, 35), light=(0.4, 0.7, -0.6), lcol=(1.0, 0.9, 0.78), amb=0.55, dif=0.55)

def lerp(a, b, p): return np.array(a, float) + (np.array(b, float) - np.array(a, float)) * p
def ease(p): p = min(1, max(0, p)); return p * p * (3 - 2 * p)
def mixpal(a, b, p):
    A, B = pal(a), pal(b); out = dict(A)
    for k in ('fog', 'light', 'lcol', 'skyamb', 'under'):
        if k in A and k in B: out[k] = tuple(lerp(A[k], B[k], p))
    for k in ('dens', 'amb', 'dif'): out[k] = A[k] + (B[k] - A[k]) * p
    out['sky'] = [(sa[0], tuple(lerp(sa[1], sb[1], p))) for sa, sb in zip(A['sky'], B['sky'])] if len(A['sky']) == len(B['sky']) else (A['sky'] if p < 0.5 else B['sky'])
    if 'sun_disc' in A and 'sun_disc' in B:
        out['sun_disc'] = (tuple(lerp(A['sun_disc'][0], B['sun_disc'][0], p)), A['sun_disc'][1], tuple(lerp(A['sun_disc'][2], B['sun_disc'][2], p)))
    return out



# ================= corgi =================
CO_OR = np.array((224, 134, 52)); CO_WH = np.array((250, 244, 234)); CO_IN = np.array((240, 175, 150))
def corgi(fr, root, tm, pose='sit', mo=0.0, hyaw=0.0, hpitch=0.0, hroll=0.0, wag=1.0, run=0.0, phase=None,
          scheme=0.0, happy=0.0, ears_back=0.0, lean=0.0, seed=0.0, sc=1.15):
    root = C(root, S(sc))
    gp = tm * 18 if phase is None else phase
    if pose == 'stand':
        sw_abs = abs(math.sin(gp)) * 0.9 * run
        root = C(root, T(0, -0.24 * (1 - math.cos(sw_abs)), 0), Rz(lean))
    A = lambda m, M, c, **k: fr.mesh(m, C(root, M), c, **k)
    wagv = math.sin(tm * (16 if wag > 0.8 else 9) + seed) * 0.5 * wag
    if pose == 'stand':
        A(ICO1, C(T(0, 0.36, 0), S(0.2, 0.19, 0.36)), CO_OR)
        A(ICO1, C(T(0, 0.33, 0.19), S(0.165, 0.17, 0.17)), CO_WH)
        A(ICO1, C(T(0, 0.27, 0.02), S(0.15, 0.1, 0.26)), CO_WH * 0.98)
        for k, (lx, lz) in enumerate(((-0.11, 0.22), (0.11, 0.22), (-0.11, -0.22), (0.11, -0.22))):
            sw = math.sin(gp + (k in (1, 2)) * math.pi) * 0.9 * run
            A(CYL6, C(T(lx, 0.24, lz), Rx(sw), T(0, -0.24, 0), S(0.055, 0.24, 0.055)), CO_OR if k < 2 else CO_OR * 0.95)
            A(BOX, C(T(lx, 0.24, lz), Rx(sw), T(0, -0.225, 0.03), S(0.085, 0.05, 0.11)), CO_WH)
        A(ICO0, C(T(0, 0.38, -0.31), S(0.15, 0.14, 0.1)), CO_OR * 1.03)
        A(ICO0, C(T(0, 0.44, -0.37), Ry(wagv), S(0.06, 0.06, 0.07)), CO_WH)
        hp = (0, 0.55 + abs(math.sin(gp * 0.5)) * 0.03 * run, 0.31)
    elif pose == 'sit':
        A(ICO1, C(T(0, 0.29, -0.06), Rx(-0.7), S(0.19, 0.18, 0.29)), CO_OR)
        A(ICO1, C(T(0, 0.41, 0.08), S(0.155, 0.19, 0.14)), CO_WH)
        for sx in (-1, 1):
            A(ICO0, C(T(sx * 0.12, 0.12, -0.13), S(0.1, 0.12, 0.15)), CO_OR)
            A(BOX, C(T(sx * 0.12, 0.03, 0.02), S(0.08, 0.05, 0.13)), CO_WH)
            A(CYL6, C(T(sx * 0.075, 0, 0.13), S(0.048, 0.38, 0.048)), CO_OR)
            A(BOX, C(T(sx * 0.075, 0.025, 0.16), S(0.08, 0.05, 0.1)), CO_WH)
        A(ICO0, C(T(0, 0.06, -0.3), Ry(wagv), S(0.07, 0.06, 0.08)), CO_WH)
        hp = (0, 0.64, 0.11)
    else:  # lie / loaf
        A(ICO1, C(T(0, 0.16, 0), S(0.21, 0.16, 0.37)), CO_OR)
        A(ICO1, C(T(0, 0.14, 0.2), S(0.17, 0.12, 0.15)), CO_WH)
        for sx in (-1, 1):
            A(BOX, C(T(sx * 0.08, 0.035, 0.36), S(0.075, 0.06, 0.15)), CO_WH)
            A(ICO0, C(T(sx * 0.15, 0.08, -0.2), S(0.08, 0.08, 0.12)), CO_OR)
        A(ICO0, C(T(0, 0.2, -0.36), Ry(wagv), S(0.06, 0.06, 0.07)), CO_WH)
        hp = (0, 0.3, 0.36)
    bob = 0.07 * mo
    Hm = C(root, T(*hp), Ry(hyaw), Rx(hpitch - bob), Rz(hroll))
    B = lambda m, M, c, **k: fr.mesh(m, C(Hm, M), c, **k)
    B(ICO1, C(T(0, 0.04, 0), S(0.17, 0.15, 0.16)), CO_OR)
    B(BOX, C(T(0, 0.08, 0.135), Rx(-0.35), S(0.045, 0.12, 0.03)), CO_WH, jit=0)
    for sx in (-1, 1): B(ICO0, C(T(sx * 0.075, -0.04, 0.1), S(0.08, 0.065, 0.07)), CO_WH)
    B(BOX, C(T(0, -0.025, 0.17), S(0.105, 0.075, 0.15)), CO_WH)
    B(BOX, C(T(0, 0.005, 0.25), S(0.05, 0.04, 0.03)), DARK, jit=0)
    op = max(0.0, min(1.0, mo))
    B(BOX, C(T(0, -0.065, 0.11), Rx(op * 0.55), T(0, 0, 0.07), S(0.095, 0.032, 0.13)), CO_WH * 0.96)
    if op > 0.08:
        B(BOX, C(T(0, -0.06, 0.14), S(0.08, 0.02 + 0.05 * op, 0.1)), (110, 25, 35), jit=0)
        B(BOX, C(T(0, -0.065, 0.11), Rx(op * 0.55), T(0, 0.022, 0.07), S(0.06, 0.015, 0.09)), (235, 110, 130), jit=0)
    ph = (tm + seed * 1.7) % 3.1
    blink = 1.0 if ph < 0.12 else 0.0
    shut = max(blink, happy)
    for sx in (-1, 1):
        if shut > 0.5:
            B(BOX, C(T(sx * 0.068, 0.07, 0.137), Rz(sx * 0.2 * happy), S(0.038, 0.009, 0.015)), DARK, jit=0)
        else:
            B(BOX, C(T(sx * 0.068, 0.065, 0.134), S(0.034, 0.042, 0.02)), DARK, jit=0)
            B(BOX, C(T(sx * 0.068 + 0.009, 0.077, 0.145), S(0.011, 0.011, 0.006)), (255, 255, 255), jit=0)
        if scheme != 0:
            B(BOX, C(T(sx * 0.068, 0.108 - 0.012 * abs(scheme), 0.14), Rz(-sx * 0.4 * scheme), S(0.05, 0.012, 0.01)), CO_OR * 0.6, jit=0)
        jig = 0.06 * math.sin(tm * 11 + sx) * run
        em = C(Hm, T(sx * 0.085, 0.12, -0.01), Rz(-sx * (0.32 + 0.25 * ears_back) + jig), Rx(-0.15 - 0.9 * ears_back))
        fr.mesh(CONE5, C(em, S(0.075, 0.21, 0.05)), CO_OR)
        fr.mesh(CONE5, C(em, T(0, 0.01, 0.014), S(0.045, 0.15, 0.02)), CO_IN, jit=0)
    cm = C(root, T(hp[0], hp[1] - 0.15, hp[2] - 0.03), Rx(0.3 if pose == 'stand' else 0.15))
    fr.mesh(CYL8, C(cm, S(0.12, 0.04, 0.12)), (50, 110, 210), jit=0.03)
    fr.mesh(CYL6, C(cm, T(0, -0.03, 0.125), Rx(1.4), S(0.028, 0.012, 0.028)), GOLD, jit=0)
    return Hm
