"""Blocky toy-style characters: box people with painted-on faces, and a box dog."""
import math
import numpy as np
from engine import *

def lerp(a, b, p): return np.array(a, float) + (np.array(b, float) - np.array(a, float)) * p
def ease(p): p = min(1, max(0, p)); return p * p * (3 - 2 * p)

DARK = (28, 26, 30); WHITE = (250, 250, 250)

def blink_amt(tm, seed=0.0):
    """1 = open, 0 = shut; blinks every ~3.1 s with jitter"""
    period = 3.1 + 0.7 * math.sin(seed * 3.7)
    ph = (tm + seed * 1.3) % period
    return 1.0 if ph > 0.14 else abs(ph - 0.07) / 0.07

def face(fr, Hm, tm, half, brow=0.0, mouth=0.4, mo=0.0, seed=0.0, look=(0.0, 0.0), tears=0.0, eye_h=1.0, glasses=None, z_ofs=0.0):
    """paint a face on the +z side of a head whose half size is `half` (decals use depth bias)"""
    z = half + 0.004 + z_ofs
    def A(*a):
        *Ms, c, b = a; fr.mesh(BOX, C(Hm, *Ms), c, jit=0, bias=b)
    bl = blink_amt(tm, seed)
    sc = half / 0.23
    for sx in (-1, 1):
        ex = sx * 0.095 * sc + look[0] * 0.02 * sc; ey = 0.03 * sc + look[1] * 0.015 * sc
        if glasses is not None:
            A(T(sx * 0.095 * sc, 0.03 * sc, z), S(0.135 * sc, 0.115 * sc, 0.008), glasses, 0.02)
            A(T(sx * 0.095 * sc, 0.03 * sc, z + 0.002), S(0.105 * sc, 0.085 * sc, 0.008), (225, 232, 236), 0.025)
        hgt = max(0.01, 0.085 * sc * bl * eye_h)
        A(T(ex, ey, z + 0.004), S(0.058 * sc, hgt, 0.008), DARK, 0.03)
        if bl > 0.6: A(T(ex + 0.012 * sc, ey + 0.02 * sc * eye_h, z + 0.006), S(0.018 * sc, 0.018 * sc, 0.008), WHITE, 0.035)
        # brows: brow>0 sad (inner ends up), brow<0 angry (inner ends down)
        A(C(T(sx * 0.1 * sc, 0.14 * sc + 0.012 * sc * abs(brow), z + 0.004), Rz(-sx * 0.38 * brow), S(0.115 * sc, 0.024 * sc, 0.008)), DARK, 0.03)
        if tears > 0:
            ln = 0.04 + 0.16 * tears
            A(T(ex, ey - 0.05 * sc - ln * sc / 2, z + 0.004), S(0.028 * sc, ln * sc, 0.008), (150, 200, 245), 0.032)
    # mouth: mouth>0 smile, <0 frown; mo opens it
    my = -0.1 * sc
    op = min(1, max(0, mo))
    if op > 0.12:
        A(T(0, my - 0.005 * sc, z + 0.004), S((0.08 + 0.03 * op) * sc, (0.03 + 0.07 * op) * sc, 0.008), (80, 25, 30), 0.03)
        A(T(0, my - (0.02 + 0.025 * op) * sc, z + 0.006), S(0.06 * sc, 0.02 * sc, 0.008), (220, 90, 100), 0.034)
    else:
        cv = mouth * 0.022 * sc
        A(T(0, my - cv * 0.6, z + 0.004), S(0.07 * sc, 0.022 * sc, 0.008), DARK, 0.03)
        for sx in (-1, 1):
            A(C(T(sx * 0.05 * sc, my + cv * 0.3, z + 0.004), Rz(sx * 0.6 * np.sign(mouth) * min(1, abs(mouth) * 2)), S(0.04 * sc, 0.022 * sc, 0.008)), DARK, 0.03)

SKINS = [(236, 196, 160), (198, 140, 100), (140, 94, 66), (244, 214, 176)]

def blocky(fr, root, tm, shirt=(60, 120, 200), pants=(50, 60, 90), skin=SKINS[0], stripes=None, hair=(70, 45, 30), hstyle='short',
           scale=1.0, walk=0.0, phase=0.0, crouch=0.0, lean=0.0, hyaw=0.0, hpitch=0.0, armL=(0.0, 0.0), armR=(0.0, 0.0),
           brow=0.0, mouth=0.4, mo=0.0, seed=0.0, look=(0, 0), tears=0.0, tie=None, glasses=None, backpack=None, hood=None, sleeve=True, swing=None, cap=None, bag=None):
    """local +z is forward, feet at y=0. armX = (raise forward rad, out sideways rad). returns dict of hand/head matrices"""
    R = C(root, S(scale))
    TH, SH = 0.31, 0.31
    sw = math.sin(phase) * 0.55 * walk if swing is None else swing
    # thighs/shins (two-segment legs) – crouch bends the knees, feet stay planted
    a = 1.35 * crouch; b = 2.2 * crouch
    hip_h = TH * math.cos(a) + SH * math.cos(b - a)
    bob = 0.02 * abs(math.sin(phase)) * walk
    P = C(R, T(0, hip_h + bob, -0.08 * crouch))
    for k, sx in enumerate((-1, 1)):
        s = sw * (1 if k == 0 else -1)
        kn = max(0.0, -math.sin(phase + k * math.pi)) * 0.7 * walk
        th = C(P, T(sx * 0.15, 0, 0), Rx(-a + s))
        fr.mesh(BOX, C(th, T(0, -TH / 2, 0), S(0.29, TH + 0.02, 0.3)), pants, jit=0.03)
        sh = C(th, T(0, -TH, 0), Rx(b + kn))
        fr.mesh(BOX, C(sh, T(0, -SH / 2, 0), S(0.285, SH, 0.295)), pants, jit=0.03)
        fr.mesh(BOX, C(sh, T(0, -SH + 0.04, 0.02), S(0.3, 0.08, 0.34)), (40, 36, 40), jit=0.02)
    Bd = C(P, Rx(lean))
    fr.mesh(BOX, C(Bd, T(0, 0.31, 0), S(0.6, 0.62, 0.3)), shirt, jit=0.03)
    if stripes is not None:
        for y in (0.1, 0.24, 0.38, 0.52):
            fr.mesh(BOX, C(Bd, T(0, y, 0), S(0.61, 0.065, 0.31)), stripes, jit=0.02, bias=0.012)
    if tie is not None:
        fr.mesh(BOX, C(Bd, T(0, 0.4, 0.152), S(0.09, 0.4, 0.01)), tie, jit=0, bias=0.02)
        fr.mesh(BOX, C(Bd, T(0, 0.6, 0.152), S(0.24, 0.05, 0.012)), WHITE, jit=0, bias=0.02)
    if backpack is not None:
        fr.mesh(BOX, C(Bd, T(0, 0.33, -0.24), S(0.5, 0.5, 0.2)), backpack, jit=0.03)
        fr.mesh(BOX, C(Bd, T(0, 0.25, -0.35), S(0.36, 0.22, 0.06)), np.array(backpack) * 0.85, jit=0.03)
    hands = {}
    for k, (sx, arm) in enumerate(((-1, armL), (1, armR))):
        s = -sw * (1 if k == 0 else -1) * (0.15 if arm[0] > 0.8 else 0.9)
        A = C(Bd, T(sx * 0.43, 0.56, 0), Rx(-arm[0] + s), Rz(sx * arm[1]))
        if sleeve:
            fr.mesh(BOX, C(A, T(0, -0.13, 0), S(0.26, 0.28, 0.3)), shirt, jit=0.03)
            if stripes is not None: fr.mesh(BOX, C(A, T(0, -0.1, 0), S(0.265, 0.065, 0.305)), stripes, jit=0.02, bias=0.012)
            fr.mesh(BOX, C(A, T(0, -0.42, 0), S(0.25, 0.32, 0.29)), skin, jit=0.03)
        else:
            fr.mesh(BOX, C(A, T(0, -0.29, 0), S(0.26, 0.6, 0.3)), shirt, jit=0.03)
            fr.mesh(BOX, C(A, T(0, -0.56, 0), S(0.25, 0.1, 0.29)), skin, jit=0.03)
        hands['L' if sx < 0 else 'R'] = C(A, T(0, -0.6, 0))
    Hm = C(Bd, T(0, 0.62, 0), Ry(hyaw), Rx(hpitch), T(0, 0.24, 0))
    fr.mesh(BOX, C(Hm, S(0.46, 0.46, 0.46)), skin, jit=0.03)
    if hstyle in ('short', 'long', 'side'):
        fr.mesh(BOX, C(Hm, T(0, 0.2, -0.02), S(0.5, 0.11, 0.5)), hair, jit=0.04)
        fr.mesh(BOX, C(Hm, T(0, 0.05, -0.22), S(0.5, 0.36, 0.08)), hair, jit=0.04)
        for sx in (-1, 1): fr.mesh(BOX, C(Hm, T(sx * 0.235, 0.1, -0.06), S(0.05, 0.22, 0.36)), hair, jit=0.04)
        fr.mesh(BOX, C(Hm, T(-0.08, 0.17, 0.225), Rz(0.25), S(0.3, 0.08, 0.04)), hair, jit=0.03)
        fr.mesh(BOX, C(Hm, T(0.12, 0.175, 0.225), Rz(-0.15), S(0.2, 0.07, 0.04)), hair, jit=0.03)
    if hstyle == 'long':
        for sx in (-1, 1): fr.mesh(BOX, C(Hm, T(sx * 0.25, -0.18, -0.05), S(0.07, 0.55, 0.34)), hair, jit=0.04)
        fr.mesh(BOX, C(Hm, T(0, -0.2, -0.25), S(0.5, 0.55, 0.07)), hair, jit=0.04)
    if hstyle == 'gray':
        for sx in (-1, 1): fr.mesh(BOX, C(Hm, T(sx * 0.235, 0.0, -0.06), S(0.05, 0.2, 0.34)), hair, jit=0.04)
        fr.mesh(BOX, C(Hm, T(0, 0.0, -0.235), S(0.5, 0.2, 0.05)), hair, jit=0.04)
        fr.mesh(BOX, C(Hm, T(0, 0.19, 0.18), S(0.3, 0.05, 0.06)), hair, jit=0.03)
    if hood is not None:
        fr.mesh(BOX, C(Hm, T(0, 0.04, -0.03), S(0.54, 0.56, 0.5)), hood, jit=0.03)
    if cap is not None:
        fr.mesh(BOX, C(Hm, T(0, 0.25, -0.01), S(0.5, 0.14, 0.5)), cap, jit=0.03)
        fr.mesh(BOX, C(Hm, T(0, 0.19, 0.3), S(0.44, 0.03, 0.18)), np.array(cap) * 0.8, jit=0.02)
        fr.mesh(BOX, C(Hm, T(0, 0.26, 0.252), S(0.12, 0.08, 0.01)), (240, 240, 235), jit=0)
    if bag is not None:
        fr.mesh(BOX, C(Bd, T(0.36, 0.12, 0.02), S(0.14, 0.4, 0.42)), bag, jit=0.03)
        fr.mesh(BOX, C(Bd, T(0.42, 0.08, 0.02), S(0.02, 0.06, 0.12)), (220, 200, 90), jit=0)
        for k in range(3): fr.mesh(BOX, C(Bd, T(0.31 - k * 0.1, 0.33 + k * 0.1, 0.16), Rz(0.8), S(0.06, 0.18, 0.02)), np.array(bag) * 0.85, jit=0)
    face(fr, Hm, tm, 0.23, brow=brow, mouth=mouth, mo=mo, seed=seed, look=look, tears=tears, glasses=glasses)
    if hood is not None:   # hood opening rim drawn around the face
        for x, y, w, h in ((0, 0.255, 0.54, 0.05), (0, -0.255, 0.54, 0.05), (-0.255, 0, 0.05, 0.54), (0.255, 0, 0.05, 0.54)):
            fr.mesh(BOX, C(Hm, T(x, y + 0.04, 0.235), S(w, h, 0.04)), np.array(hood) * 0.9, jit=0.02, bias=0.01)
    hands['head'] = Hm
    return hands

# ---------------- props ----------------
def umbrella(fr, M, col, open_=1.0):
    fr.mesh(CYL6, C(M, S(0.025, 1.0, 0.025)), (40, 40, 44), jit=0)
    fr.mesh(BOX, C(M, T(0, 0.02, 0.05), S(0.04, 0.05, 0.12)), (40, 40, 44), jit=0)
    sp = 0.15 + 0.85 * open_
    fr.mesh(CONE6, C(M, T(0, 0.82, 0), S(0.75 * sp, 0.3 + 0.25 * (1 - open_), 0.75 * sp)), col, jit=0.04, cull=False)

def sandwich(fr, M, bite=0.0):
    w = 0.24 * (1 - 0.45 * bite)
    for y, h, c in ((0, 0.04, (225, 180, 115)), (0.035, 0.025, (90, 170, 70)), (0.058, 0.025, (235, 140, 150)), (0.09, 0.04, (225, 180, 115))):
        fr.mesh(BOX, C(M, T(-0.12 + w / 2, y, 0), S(w + (0.015 if 0 < y < 0.08 else 0), h, 0.2 + (0.015 if 0 < y < 0.08 else 0))), c, jit=0.03)

# ---------------- the dog ----------------
FUR = (150, 118, 88); FUR2 = (205, 182, 150)

def bdog(fr, root, tm, sit=0.0, walk=0.0, phase=0.0, hyaw=0.0, hpitch=0.0, wag=0.0, sad=0.0, jaw=0.0, ears=0.0, collar=None, seed=2.0, happy=0.0, wet=0.0,
         fur=FUR, fur2=FUR2, patch=None, earcol=None, lie=0.0, icepack=False, blanket=None):
    """box dog, local +z forward. sit: 0 stand .. 1 sit. returns head matrix"""
    fur = np.array(fur) * (1 - 0.18 * wet); pale = np.array(fur2) * (1 - 0.15 * wet)
    earc = np.array(earcol) if earcol is not None else fur * 0.8
    if lie > 0: return _bdog_lie(fr, root, tm, fur, pale, earc, patch, hyaw, hpitch, jaw, sad, wag, seed, icepack, blanket, collar)
    bob = 0.015 * abs(math.sin(phase)) * walk
    tilt = -0.62 * sit
    Bm = C(root, T(0, 0.42 + bob - 0.06 * sit, -0.12 * sit), Rx(tilt))
    fr.mesh(BOX, C(Bm, S(0.34, 0.3, 0.64)), fur, jit=0.04)
    fr.mesh(BOX, C(Bm, T(0, -0.1, 0.12), S(0.3, 0.12, 0.34)), pale, jit=0.04, bias=0.01)
    fr.mesh(BOX, C(Bm, T(0.09, 0.152, -0.05), S(0.14, 0.02, 0.2)), np.array(patch if patch is not None else np.array(fur) * 0.78), jit=0.03)
    if patch is not None: fr.mesh(BOX, C(Bm, T(-0.172, 0.02, -0.12), S(0.02, 0.18, 0.22)), patch, jit=0.03)
    # legs
    for k, (lx, lz) in enumerate(((-0.11, 0.24), (0.11, 0.24), (-0.11, -0.24), (0.11, -0.24))):
        s = math.sin(phase + (k in (1, 2)) * math.pi) * 0.6 * walk
        if lz > 0:
            M = C(root, T(lx, 0.33 + bob, lz - 0.02 * sit), Rx(s - 0.1 * sit))
            fr.mesh(BOX, C(M, T(0, -0.16, 0), S(0.1, 0.34, 0.11)), fur, jit=0.03)
            fr.mesh(BOX, C(M, T(0, -0.31, 0.03), S(0.11, 0.05, 0.15)), pale, jit=0.03)
        else:
            hs = 1 - sit
            M = C(Bm, T(lx, -0.12, -0.24), Rx(s + 1.5 * sit))
            fr.mesh(BOX, C(M, T(0, -0.15 * hs - 0.06 * sit, 0.05 * sit), S(0.11, 0.3 * hs + 0.14 * sit, 0.12 + 0.12 * sit)), fur, jit=0.03)
            fr.mesh(BOX, C(root, T(lx * 1.25, 0.025, -0.14), S(0.11, 0.05, 0.16)) if sit > 0.5 else C(M, T(0, -0.31 * hs, 0.03), S(0.11, 0.05, 0.15)), pale, jit=0.03)
    # tail
    tw = math.sin(tm * (9 + 7 * happy)) * (0.2 + 0.7 * wag)
    Tm = C(Bm, T(0, 0.1, -0.32), Ry(tw), Rx(-0.6 - 0.5 * wag + 0.9 * sad + 0.5 * sit))
    fr.mesh(BOX, C(Tm, T(0, 0, -0.12), S(0.07, 0.07, 0.26)), fur, jit=0.03)
    fr.mesh(BOX, C(Tm, T(0, 0, -0.27), S(0.06, 0.06, 0.08)), pale, jit=0.03)
    # head
    Hm = C(root, T(0, 0.64 + bob + 0.07 * sit, 0.34 - 0.08 * sit), Ry(hyaw), Rx(hpitch))
    fr.mesh(BOX, C(Hm, S(0.3, 0.28, 0.28)), fur, jit=0.04)
    fr.mesh(BOX, C(Hm, T(0, -0.06, 0.2), S(0.17, 0.1, 0.14)), pale, jit=0.03)
    fr.mesh(BOX, C(Hm, T(0, -0.02, 0.276), S(0.07, 0.05, 0.02)), DARK, jit=0)
    Jm = C(Hm, T(0, -0.11, 0.14), Rx(0.6 * jaw))
    fr.mesh(BOX, C(Jm, T(0, -0.02, 0.07), S(0.15, 0.04, 0.14)), np.array(pale) * 0.93, jit=0.03)
    if jaw > 0.1:
        fr.mesh(BOX, C(Hm, T(0, -0.12, 0.2), S(0.12, 0.03 + 0.05 * jaw, 0.1)), (110, 30, 40), jit=0, bias=0.01)
        fr.mesh(BOX, C(Jm, T(0, 0.005, 0.07), S(0.08, 0.015, 0.1)), (235, 110, 130), jit=0)
    bl = blink_amt(tm, seed)
    for sx in (-1, 1):
        hgt = max(0.008, 0.06 * bl * (1 - 0.25 * sad + 0.1 * happy))
        fr.mesh(BOX, C(Hm, T(sx * 0.075, 0.05, 0.144), S(0.05, hgt, 0.008)), DARK, jit=0, bias=0.03)
        if bl > 0.6: fr.mesh(BOX, C(Hm, T(sx * 0.075 + 0.01, 0.065, 0.148), S(0.016, 0.016, 0.008)), WHITE, jit=0, bias=0.035)
        fr.mesh(BOX, C(Hm, T(sx * 0.08, 0.1 + 0.01 * sad, 0.144), Rz(-sx * 0.45 * (sad - 0.6 * happy)), S(0.07, 0.016, 0.008)), np.array(fur) * 0.55, jit=0, bias=0.03)
        if sad > 0.5 and wet > 0.3:
            fr.mesh(BOX, C(Hm, T(sx * 0.075, -0.0, 0.146), S(0.018, 0.05, 0.008)), (150, 200, 245), jit=0, bias=0.032)
        fl = math.sin(tm * 5 + sx) * 0.05 + 0.25 * ears
        fr.mesh(BOX, C(Hm, T(sx * 0.15, 0.12, -0.02), Rz(sx * (0.35 + 0.35 * sad - 0.3 * ears + fl)), T(0, -0.11, 0), S(0.05, 0.22, 0.13)), earc, jit=0.03)
    if icepack: fr.mesh(BOX, C(Hm, T(0.02, 0.165, 0.0), Rz(0.15), S(0.2, 0.06, 0.18)), (120, 190, 240), jit=0.03)
    if collar is not None:
        Cm = C(root, T(0, 0.56 + bob + 0.05 * sit, 0.27 - 0.08 * sit), Rx(0.3))
        fr.mesh(BOX, C(Cm, S(0.25, 0.06, 0.2)), collar, jit=0.02)
        fr.mesh(BOX, C(Cm, T(0, -0.05, 0.105), S(0.05, 0.05, 0.02)), (250, 200, 50), jit=0, bias=0.01)
    return Hm

def _bdog_lie(fr, root, tm, fur, pale, earc, patch, hyaw, hpitch, jaw, sad, wag, seed, icepack, blanket, collar):
    """lying flat, chin on paws"""
    br = 0.006 * math.sin(tm * 2.2)
    fr.mesh(BOX, C(root, T(0, 0.15 + br, -0.05), S(0.36, 0.28 + 2 * br, 0.64)), fur, jit=0.04)
    if patch is not None: fr.mesh(BOX, C(root, T(0.09, 0.295, -0.1), S(0.16, 0.02, 0.22)), patch, jit=0.03)
    for sx in (-1, 1):
        fr.mesh(BOX, C(root, T(sx * 0.1, 0.05, 0.38), S(0.1, 0.1, 0.34)), fur, jit=0.03)
        fr.mesh(BOX, C(root, T(sx * 0.1, 0.05, 0.56), S(0.11, 0.1, 0.06)), pale, jit=0.03)
        fr.mesh(BOX, C(root, T(sx * 0.2, 0.08, -0.22), S(0.08, 0.16, 0.26)), fur, jit=0.03)
    tw = math.sin(tm * 6) * 0.15 * wag
    fr.mesh(BOX, C(root, T(0, 0.08, -0.37), Ry(0.5 + tw), T(0, 0, -0.13), S(0.07, 0.07, 0.28)), fur, jit=0.03)
    Hm = C(root, T(0, 0.19, 0.42), Ry(hyaw), Rx(hpitch))
    fr.mesh(BOX, C(Hm, S(0.3, 0.26, 0.28)), fur, jit=0.04)
    fr.mesh(BOX, C(Hm, T(0, -0.06, 0.2), S(0.17, 0.1, 0.14)), pale, jit=0.03)
    fr.mesh(BOX, C(Hm, T(0, -0.02, 0.276), S(0.07, 0.05, 0.02)), DARK, jit=0)
    Jm = C(Hm, T(0, -0.11, 0.14), Rx(0.6 * jaw))
    fr.mesh(BOX, C(Jm, T(0, -0.02, 0.07), S(0.15, 0.04, 0.14)), np.array(pale) * 0.93, jit=0.03)
    if jaw > 0.1: fr.mesh(BOX, C(Hm, T(0, -0.12, 0.2), S(0.12, 0.03 + 0.05 * jaw, 0.1)), (110, 30, 40), jit=0)
    bl = blink_amt(tm, seed)
    for sx in (-1, 1):
        hgt = max(0.008, 0.045 * bl * (1 - 0.3 * sad))
        fr.mesh(BOX, C(Hm, T(sx * 0.075, 0.045, 0.144), S(0.05, hgt, 0.008)), DARK, jit=0)
        fr.mesh(BOX, C(Hm, T(sx * 0.08, 0.095, 0.144), Rz(-sx * 0.45 * sad), S(0.07, 0.016, 0.008)), np.array(fur) * 0.55, jit=0)
        fr.mesh(BOX, C(Hm, T(sx * 0.15, 0.1, -0.02), Rz(sx * (0.8 + 0.1 * math.sin(tm + sx))), T(0, -0.11, 0), S(0.05, 0.22, 0.13)), earc, jit=0.03)
    if icepack: fr.mesh(BOX, C(Hm, T(0.02, 0.155, 0.0), Rz(0.12), S(0.2, 0.06, 0.18)), (120, 190, 240), jit=0.03)
    if blanket is not None:
        for k, c in enumerate((blanket, np.array(blanket) * 0.75, blanket)):
            fr.mesh(BOX, C(root, T(0, 0.3 + br, -0.28 + k * 0.13), S(0.46, 0.04, 0.13)), c, jit=0.02)
        for sx in (-1, 1): fr.mesh(BOX, C(root, T(sx * 0.23, 0.17, -0.15), S(0.03, 0.28, 0.4)), blanket, jit=0.02)
    return Hm

def duck_toy(fr, M):
    Y = (250, 210, 40)
    fr.mesh(BOX, C(M, T(0, 0.06, 0), S(0.14, 0.11, 0.18)), Y, jit=0.04)
    fr.mesh(BOX, C(M, T(0, 0.16, 0.06), S(0.1, 0.1, 0.1)), Y, jit=0.04)
    fr.mesh(BOX, C(M, T(0, 0.15, 0.13), S(0.06, 0.03, 0.06)), (245, 130, 30), jit=0)
    for sx in (-1, 1): fr.mesh(BOX, C(M, T(sx * 0.051, 0.18, 0.08), S(0.004, 0.02, 0.02)), DARK, jit=0)
    fr.mesh(BOX, C(M, T(0, 0.1, -0.1), Rx(-0.5), S(0.06, 0.04, 0.06)), Y, jit=0.04)
