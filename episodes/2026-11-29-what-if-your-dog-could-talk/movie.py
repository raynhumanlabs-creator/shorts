import json, math, random, re, subprocess, sys, os
import numpy as np, soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import *

W, H, FPS, SR = 1080, 1920, 30, 24000
BASE = os.path.dirname(os.path.abspath(__file__))
meta = json.load(open(f'{BASE}/vo/meta.json'))

# ================= timeline =================
GAP = {0: 0.45, 6: 1.0, 8: 1.1, 9: 0.5, 10: 2.0, 12: 0.35, 13: 0.2, 14: 2.6, 16: 2.2}
t = 0.3
for m in meta:
    m['start'] = t; m['end'] = t + m['dur']; t = m['end'] + GAP.get(m['i'], 0.26)
TOTAL = t; NF = int(TOTAL * FPS)
L = {m['i']: m for m in meta}
ORDER = ['title', 'bed', 'mail', 'beach', 'sunset', 'shake', 'run', 'after']
SC = {}
for s in ORDER:
    ls = [m for m in meta if m['scene'] == s]; SC[s] = [ls[0]['start'], ls[-1]['end']]
for a, b in zip(ORDER, ORDER[1:]):
    cut = SC[b][0] - 0.2; SC[a][1] = cut; SC[b][0] = cut
SC['title'][0] = 0; SC['after'][1] = TOTAL
# dog-wave choreography (global times)
T_WAVE0 = L[11]['start'] + 0.6          # wave appears on horizon
T_CRASH = L[14]['end'] + 1.7           # wave reaches camera
SC['run'][1] = T_CRASH + 1.0; SC['after'][0] = SC['run'][1]
T_MAXRUN = L[14]['start'] + 0.3
T_REC0 = L[10]['start'] - 0.2
def recede_at(tm): return ease((tm - T_REC0) / 3.6)

def wave_state(tm):
    """front z, height"""
    if tm < T_WAVE0: return None
    p = (tm - T_WAVE0) / (T_CRASH - T_WAVE0)
    zf = 150 - 152 * (p ** 1.6)
    hh = 5 + 7 * min(1, p * 1.3)
    return zf, hh

# ================= audio =================
def build_audio():
    N = int(TOTAL * SR) + SR
    vo = np.zeros(N); dogv = np.zeros(N)
    for m in meta:
        a, _ = sf.read(f"{BASE}/vo/{m['i']:02d}.wav"); s0 = int(m['start'] * SR)
        vo[s0:s0 + len(a)] += a
        if m['sp'] == 'D': dogv[s0:s0 + len(a)] += a
    tt = np.arange(N) / SR
    rs = np.random.RandomState(1)
    def band(x, lo, hi):
        X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR); X[(f < lo) | (f > hi)] = 0; return np.fft.irfft(X, len(x))
    def mtof(n): return 440 * 2 ** ((n - 69) / 12)
    mus = np.zeros(N)
    def note(t0, n, vol, dec=3.0, harm=5, dur=2.5, att=0.004, bright=1.8):
        s0 = int(t0 * SR)
        if s0 >= N or s0 < 0: return
        d = min(int(dur * SR), N - s0); x = np.arange(d) / SR; f = mtof(n); y = np.zeros(d)
        for k in range(1, harm + 1): y += np.sin(2 * np.pi * f * k * x * (1 + 0.0004 * k)) * np.exp(-x * (dec + k * bright)) / k ** 1.4
        mus[s0:s0 + d] += vol * y * np.minimum(1, x / att)
    # --- happy section: soft plucks in C (until sunset)
    beat = 60 / 100; ch = [(60, 64, 67), (57, 60, 64), (53, 57, 60), (55, 59, 62)]
    tb, b = 0.2, 0
    while tb < SC['sunset'][0] - 0.3:
        c = ch[(b // 4) % 4]; arp = [c[0], c[1], c[2], c[1]]
        note(tb, arp[b % 4] + 12, 0.07, dec=4)
        if b % 4 == 0: note(tb, c[0] - 24, 0.16, dec=1.5, harm=2)
        b += 1; tb += beat
    # --- sad piano: A minor, sunset
    def piano_prog(t0, t1, beat, vol, prog):
        tb, b = t0, 0
        while tb < t1:
            c = prog[(b // 4) % len(prog)]
            if b % 4 == 0:
                note(tb, c[0] - 12, vol * 1.3, dec=0.6, harm=6, dur=4, bright=1.2)
                for k, n in enumerate(c): note(tb + 0.03 * k, n, vol * 0.5, dec=0.8, harm=6, dur=4, bright=1.2)
            mel = [c[2] + 12, c[1] + 12, c[0] + 12, c[1] + 12]
            note(tb + beat * 0.5, mel[b % 4], vol * 0.55, dec=1.1, harm=5, dur=3, bright=1.3)
            b += 1; tb += beat
    sad = [(57, 60, 64), (53, 57, 60), (48, 52, 55), (52, 56, 59)]
    piano_prog(SC['sunset'][0] + 0.2, SC['shake'][0] + 0.6, 60 / 66, 0.11, sad)
    # --- ambience: ocean
    ocean = band(rs.randn(N), 80, 1500); ocean /= np.abs(ocean).max()
    oenv = (0.5 + 0.5 * np.sin(2 * np.pi * tt / 6.5)) * 0.05
    beachmask = ((tt > SC['beach'][0]) & (tt < T_CRASH)).astype(float)
    sm = np.convolve(beachmask, np.ones(SR) / SR, 'same')
    mus += ocean * oenv * sm
    # --- rumble from shake to crash
    s0 = L[9]['start'] - 0.3
    renv = np.clip((tt - s0) / (T_CRASH - s0), 0, 1) ** 1.3; renv[tt > T_CRASH] = 0
    rum = band(rs.randn(N), 15, 140); rum /= np.abs(rum).max()
    hush = 1 - 0.75 * np.exp(-((tt - (L[10]['start'] + 1.0)) / 1.4) ** 2)
    renv = renv * hush
    mus += rum * renv * 0.55 + np.sin(2 * np.pi * 41 * tt) * renv * 0.08
    # draining / sucking water as the sea pulls back
    s0 = int(T_REC0 * SR); d = int(4.2 * SR); x = np.arange(d) / SR
    nz = rs.randn(d); X = np.fft.rfft(nz); fq = np.fft.rfftfreq(d, 1 / SR)
    X *= np.exp(-((fq - 700) / 500) ** 2) + 0.4 * np.exp(-((fq - 2500) / 900) ** 2)
    dr = np.fft.irfft(X, d); dr /= np.abs(dr).max()
    gurgle = 1 + 0.5 * np.sin(2 * np.pi * (3 + 2 * x) * x)
    mus[s0:s0 + d] += dr * gurgle * np.sin(np.pi * x / 4.2) ** 1.5 * 0.16
    # --- barking crowd
    def bark(t0, f0, vol):
        dur = rs.uniform(0.11, 0.2); s0 = int(t0 * SR); d = int(dur * SR)
        if s0 + d >= N: return
        x = np.arange(d) / SR
        f = f0 * (1 + 0.5 * np.exp(-x * 30)) * (1 - 0.25 * x / dur)
        ph = np.cumsum(2 * np.pi * f / SR)
        y = sum(np.sin(k * ph) / k ** 0.9 for k in range(1, 9)) + 0.6 * rs.randn(d)
        y = band(np.pad(y, (0, 256)), 250, 3500)[:d]
        env = (1 - np.exp(-x * 300)) * np.exp(-x * 5 / dur)
        mus[s0:s0 + d] += vol * y * env / (np.abs(y).max() + 1e-9)
    tb = L[12]['start'] - 0.2
    while tb < T_CRASH + 0.8:
        p = min(1, (tb - L[12]['start']) / (T_CRASH - L[12]['start']))
        bark(tb, rs.uniform(280, 700), 0.04 + 0.16 * max(0, p) * rs.uniform(0.5, 1))
        tb += max(0.018, 0.22 * (1 - p) ** 2 + 0.02)
    # --- crash
    s0 = int(T_CRASH * SR); d = int(3.0 * SR); x = np.arange(d) / SR
    cr = band(rs.randn(N), 30, 4000)[s0:s0 + d]; cr /= np.abs(cr).max()
    mus[s0:s0 + d] += cr * np.exp(-x * 2.2) * np.minimum(1, x / 0.02) * 0.8 + np.sin(2 * np.pi * 38 * x) * np.exp(-x * 2) * 0.4
    # --- aftermath: lonely piano
    ta = SC['after'][0] + 0.8
    lonely = [(57, 60, 64), (53, 57, 60), (48, 52, 55), (52, 56, 59), (57, 60, 64)]
    for k, c in enumerate(lonely):
        t0 = ta + k * 2.1
        if t0 > TOTAL - 0.5: break
        note(t0, c[0] - 12, 0.12, dec=0.5, harm=6, dur=4, bright=1.1)
        for j, n in enumerate(c): note(t0 + 0.35 * j + 0.2, n + 12, 0.06, dec=0.7, harm=5, dur=3.5, bright=1.2)
    mus += band(rs.randn(N), 100, 900) / 60 * ((tt > SC['after'][0]) * 0.5)  # soft surf
    # duck under voice
    act = np.convolve((np.abs(vo) > 0.02).astype(float), np.ones(int(0.3 * SR)) / int(0.3 * SR), 'same')
    duck = 1 - 0.4 * np.clip(act * 4, 0, 1)
    mix = vo + mus * duck
    fo = np.clip((TOTAL - tt) / 1.2, 0, 1); mix *= fo
    mix = np.tanh(mix * 1.15) * 0.9
    sf.write(f'{BASE}/mix.wav', mix[:int(TOTAL * SR)], SR)
    spf = SR // FPS
    mo = np.array([np.sqrt(np.mean(dogv[f * spf:(f + 1) * spf] ** 2)) for f in range(NF + 2)])
    mo = np.convolve(np.clip(mo / 0.055, 0, 1), [0.25, 0.5, 0.25], 'same')
    np.save(f'{BASE}/mouth.npy', mo)

# ================= characters =================
FUR = np.array((214, 150, 72)); EAR = np.array((150, 92, 42)); CREAM = np.array((245, 222, 182))
DARK = (30, 24, 24); RED = (205, 35, 45); GOLD = (250, 200, 50)

def dog(fr, root, tm, sit=True, mo=0.0, hyaw=0.0, hpitch=0.0, wag=1.0, run=0.0, fur=FUR, ear=EAR, collar=True, sad=0.0):
    A = lambda m, M, c, **k: fr.mesh(m, C(root, M), c, **k)
    if sit:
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
            sw = math.sin(tm * 16 + (k in (1, 2)) * math.pi) * 0.75 * run
            A(CYL6, C(T(lx, 0.5, lz), Rx(sw), T(0, -0.5, 0), S(0.065, 0.5, 0.065)), fur)
            A(BOX, C(T(lx, 0.5, lz), Rx(sw), T(0, -0.47, 0.04), S(0.1, 0.07, 0.15)), CREAM)
        A(CONE5, C(T(0, 0.7, -0.4), Ry(math.sin(tm * 14) * 0.6 * wag), Rx(-0.9), S(0.06, 0.42, 0.06)), fur)
        hp = (0, 0.9 + abs(math.sin(tm * 8)) * 0.06 * run, 0.42)
    Hm = C(root, T(*hp), Ry(hyaw), Rx(hpitch))
    B = lambda m, M, c, **k: fr.mesh(m, C(Hm, M), c, **k)
    B(ICO1, C(T(0, 0.05, 0), S(0.2, 0.19, 0.21)), fur)
    B(BOX, C(T(0, -0.01, 0.2), S(0.17, 0.11, 0.2)), CREAM)
    B(BOX, C(T(0, 0.045, 0.305), S(0.08, 0.06, 0.04)), DARK, jit=0)
    op = max(0, min(1, mo))
    B(BOX, C(T(0, -0.06, 0.12), Rx(op * 0.55), T(0, 0, 0.09), S(0.15, 0.045, 0.17)), CREAM * 0.93)
    if op > 0.08:
        B(BOX, C(T(0, -0.055, 0.16), S(0.12, 0.03 + 0.07 * op, 0.12)), (110, 25, 35), jit=0)
        B(BOX, C(T(0, -0.06, 0.12), Rx(op * 0.55), T(0, 0.03, 0.08), S(0.09, 0.02, 0.1)), (235, 110, 130), jit=0)
    for sx in (-1, 1):
        B(BOX, C(T(sx * 0.095, 0.09 - 0.012 * sad, 0.18), Rz(sx * 0.25 * sad), S(0.038, 0.045 - 0.015 * sad, 0.03)), DARK, jit=0)
        B(BOX, C(T(sx * 0.095 + 0.01, 0.1 - 0.01 * sad, 0.196), S(0.013, 0.013, 0.01)), (255, 255, 255), jit=0)
        flap = math.sin(tm * 6 + sx) * 0.06 + 0.12 * run * math.sin(tm * 16)
        B(BOX, C(T(sx * 0.18, 0.15, -0.02), Rz(sx * (0.3 + 0.2 * sad + flap)), T(0, -0.13, 0), S(0.06, 0.28, 0.15)), ear)
    if collar:
        cm = C(root, T(hp[0], hp[1] - 0.2, hp[2] - 0.03), Rx(0.35 if not sit else 0.15))
        fr.mesh(CYL8, C(cm, S(0.15, 0.05, 0.15)), RED, jit=0.03)
        fr.mesh(CYL6, C(cm, T(0, -0.04, 0.16), Rx(1.4), S(0.035, 0.015, 0.035)), GOLD, jit=0)

SKIN = np.array((226, 180, 145)); HAIR = (70, 45, 30)
def person(fr, root, tm, shirt, pants, hair=HAIR, walk=0.0, sit=False, lean=0.0, headdown=0.0, reach=0.0, cap=None, bag=False):
    A = lambda m, M, c, **k: fr.mesh(m, C(root, M), c, **k)
    if sit:
        for sx in (-1, 1):
            A(BOX, C(T(sx * 0.11, 0.1, 0.42), S(0.16, 0.15, 0.86)), pants)
            A(BOX, C(T(sx * 0.11, 0.12, 0.9), S(0.12, 0.17, 0.1)), (50, 50, 55))
        tor = C(root, T(0, 0.12, -0.05), Rx(lean))
    else:
        ph = tm * 7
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
        else: a = -math.sin(tm * 7 + k * math.pi) * 0.5 * walk
        if reach and sx == 1: a = -1.4 * reach
        am = C(tor, T(sx * 0.27, 0.55, 0), Rz(sx * 0.07), Rx(a))
        fr.mesh(BOX, C(am, T(0, -0.3, 0), S(0.1, 0.6, 0.11)), shirt)
        fr.mesh(ICO0, C(am, T(0, -0.63, 0), S(0.06)), SKIN)
    if bag:
        Tm(BOX, C(T(0.26, 0.05, 0.02), S(0.08, 0.26, 0.3)), (130, 85, 45))
        Tm(BOX, C(T(0, 0.3, 0), Rz(-0.75), S(0.05, 0.75, 0.16)), (110, 70, 35))
    hm = C(tor, T(0, 0.72, 0), Rx(headdown))
    fr.mesh(ICO1, C(hm, T(0, 0.12, 0), S(0.12, 0.145, 0.13)), SKIN)
    fr.mesh(ICO1, C(hm, T(0, 0.18, -0.025), S(0.13, 0.11, 0.13)), hair)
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

def yard(fr, tm):
    tr, cl = cached('lawn', lawn_env)
    fr.tris(tr, cl, 0)
    fr.mesh(BOX, C(T(0, 0.01, 0.3), S(60, 0.04, 2.2)), (205, 200, 195), layer=0, jit=0.02)  # sidewalk
    fr.mesh(BOX, C(T(0, 0.0, -4), S(60, 0.04, 5.6)), (70, 72, 80), layer=0, jit=0.02)       # road
    for k in range(-8, 9):
        fr.mesh(BOX, C(T(k * 3.2, 0.03, -4), S(1.4, 0.02, 0.15)), (240, 230, 180), layer=0, jit=0)
    house(fr, 1.0, 9.5)
    house(fr, -8.5, 12, wc=(180, 200, 230), rc=(70, 80, 110), rot=0.15)
    house(fr, 10.5, 13, wc=(240, 220, 170), rc=(120, 70, 50), rot=-0.2)
    for x, z, s in ((-4.5, 6, 1.1), (5.5, 6.5, 1.3), (-14, 18, 1.6), (14, 20, 1.8), (-3, 22, 2.0), (6, 26, 2.2), (-20, 26, 2.4), (20, 30, 2.4)):
        tree(fr, x, z, s)
    # fence along z=1.9
    for k in range(-40, 41):
        x = k * 0.32
        fr.mesh(BOX, C(T(x, 0.3, 1.9), S(0.16, 0.6, 0.05)), (250, 248, 240), jit=0.03)
        fr.mesh(PRISM, C(T(x, 0.6, 1.9), S(0.16, 0.1, 0.05)), (250, 248, 240), jit=0)
    for y in (0.18, 0.46):
        fr.mesh(BOX, C(T(0, y, 1.95), S(26, 0.08, 0.04)), (225, 222, 215), jit=0)
    # mailbox
    fr.mesh(CYL5, C(T(3.2, 0, 1.4), S(0.05, 0.95, 0.05)), (90, 70, 50))
    fr.mesh(BOX, C(T(3.2, 1.05, 1.4), S(0.28, 0.25, 0.5)), (70, 90, 160))

SEA_X = np.linspace(-110, 110, 40)
SEAJ = np.random.RandomState(3).uniform(-0.05, 0.05, (5000, 1))
SEA_Z = 4.2 + np.linspace(0, 1, 34) ** 2 * 200
FISH = [(RNG.uniform(-5, 6), RNG.uniform(7.5, 17), RNG.uniform(0, 6.28)) for _ in range(12)]
def beach(fr, tm, wet=False, calm=False, dogwave=None, recede=0.0):
    sea_lv = -0.22 - 1.7 * recede
    zshore = 3.5 + (-sea_lv) / 0.12
    def sand():
        xs = np.linspace(-40, 40, 33); zs = np.r_[np.linspace(-16, 7, 22), np.linspace(8.2, 36, 16)]
        X, Z = np.meshgrid(xs, zs)
        Y = RNG.uniform(-0.04, 0.04, X.shape) - np.maximum(0, Z - 3.5) * 0.12 + 0.25 * np.sin(X / 5) * np.clip(-Z / 10, 0, 1)
        def cf(c):
            base = np.array((232, 205, 150))[None] * (1 + RNG.uniform(-0.05, 0.05, (len(c), 1)))
            wetf = np.clip((c[:, 2] - 5.0) / 2.0, 0, 1)[:, None]
            return base * (1 - wetf) + np.array((150, 128, 92))[None] * (1 + RNG.uniform(-0.08, 0.08, (len(c), 1))) * wetf
        return grid(xs, zs, Y, cf)
    tr, cl = cached('sand', sand)
    if wet:
        cl = cl.copy(); z = tr.mean(1)[:, 2]; cl[z > 1] *= 0.78
    keep = tr.mean(1)[:, 1] > sea_lv - 0.12
    fr.tris(tr[keep], cl[keep], 0)
    if recede > 0.3:
        for x, z, ph in FISH:
            if z < zshore - 0.6:
                yb = -(z - 3.5) * 0.12
                hop = abs(math.sin(tm * 7 + ph)) * 0.22
                fm = C(T(x, yb + 0.07 + hop, z), Ry(ph), Rz(math.sin(tm * 11 + ph) * 0.9))
                fr.mesh(ICO0, C(fm, S(0.1, 0.07, 0.22)), (235, 125, 45))
                fr.mesh(CONE5, C(fm, T(0, 0, -0.2), Rx(-1.57), Ry(math.sin(tm * 15 + ph) * 0.6), S(0.08, 0.14, 0.02)), (220, 105, 40))
        for x, z, sc in ((-3, 10, 0.5), (2.5, 12.5, 0.7), (6, 9, 0.4), (-1, 15, 0.6)):
            if z < zshore - 0.5:
                fr.mesh(ICO0, C(T(x, -(z - 3.5) * 0.12, z), S(sc, sc * 0.6, sc)), (85, 95, 80))
    X, Z = np.meshgrid(SEA_X, SEA_Z)
    amp = 0.05 if calm else 0.12
    Y = sea_lv + amp * np.sin(X / 3.1 + tm * 1.3) + amp * np.sin(Z / 2.3 - tm * 1.7) + 0.04 * np.sin(X / 1.3 + Z / 1.7 + tm * 2)
    if dogwave is not None:  # sea draws back in front of the wave
        zf, hh = dogwave
        Y -= 0.6 * np.exp(-np.maximum(0, zf - Z) / 10) * (Z < zf)
    def cf(c):
        base = np.array((40, 120, 170))[None] * np.ones((len(c), 1))
        foam = np.clip((zshore + 1.6 - c[:, 2]) / 1.6, 0, 1)[:, None]
        return base * (1 + SEAJ[:len(c)]) * (1 - foam) + np.array((225, 240, 245))[None] * foam
    tr2, cl2 = grid(SEA_X, SEA_Z, Y, cf)
    k2 = tr2.mean(1)[:, 2] > zshore - 1.3
    fr.tris(tr2[k2], cl2[k2], 0)
    # rocks + headland for depth
    for x, z, s in ((-6, 1, 0.5), (-6.6, 1.4, 0.32), (7.5, -2, 0.6), (9, 3.5, 0.4), (-12, -4, 0.9)):
        fr.mesh(ICO0, C(T(x, 0, z), S(s, s * 0.7, s)), (120, 118, 115))
    fr.mesh(ICO0, C(T(-75, -2, 130), S(40, 14, 25)), (70, 110, 70), jit=0.12)
    fr.mesh(ICO0, C(T(-55, -2, 150), S(30, 20, 25)), (80, 120, 75), jit=0.12)
    fr.mesh(ICO0, C(T(90, -2, 170), S(30, 9, 20)), (70, 100, 70), jit=0.12)

# ---- the dog tsunami ----
NWD = 340
WD = dict(x=RNG.uniform(-55, 55, NWD), s=RNG.uniform(0, 1, NWD) ** 1.2, yaw=RNG.uniform(-0.8, 0.8, NWD),
          spin=RNG.uniform(-3, 3, NWD), ph=RNG.uniform(0, 6.28, NWD), sc=RNG.uniform(2.2, 3.2, NWD),
          fur=RNG.randint(0, len(FURS), NWD))
PROF = np.array([(0, 0), (1.0, 0.35), (1.3, 0.7), (0.4, 0.95), (1.6, 1.06), (5, 0.8), (16, 0)], float)
def prof_pt(s, hh):
    seg = np.cumsum(np.r_[0, np.linalg.norm(np.diff(PROF * [1, hh], axis=0), axis=1)]); seg /= seg[-1]
    dz = np.interp(s, seg, PROF[:, 0]); y = np.interp(s, seg, PROF[:, 1]) * hh
    return dz, y

def _lod_dog():
    parts = [(ICO0, C(T(0, 0.5, 0), S(0.24, 0.24, 0.42)), 0), (ICO0, C(T(0, 0.85, 0.38), S(0.2, 0.2, 0.21)), 0),
             (BOX, C(T(0, 0.8, 0.58), S(0.16, 0.11, 0.18)), 2), (BOX, C(T(-0.2, 0.8, 0.36), Rz(-0.3), S(0.06, 0.26, 0.15)), 1),
             (BOX, C(T(0.2, 0.8, 0.36), Rz(0.3), S(0.06, 0.26, 0.15)), 1), (BOX, C(T(0, 0.84, 0.67), S(0.06, 0.05, 0.03)), 3)]
    for lx, lz in ((-0.14, 0.27), (0.14, 0.27), (-0.14, -0.27), (0.14, -0.27)):
        parts.append((BOX, C(T(lx, 0.22, lz), S(0.1, 0.45, 0.1)), 0))
    V = []; F = []; P = []; off = 0
    for (v, f, j), M, kind in parts:
        V.append(v @ M[:3, :3].T + M[:3, 3]); F.append(f + off); P += [kind] * len(f); off += len(v)
    return np.concatenate(V), np.concatenate(F), np.array(P)
LOD = _lod_dog()
DOGJ = np.random.RandomState(4).uniform(-0.05, 0.05, (NWD * 200, 1))
def dogwave(fr, tm, zf, hh):
    V, F, P = LOD
    # body of the wave: a heap of fur
    ss = np.linspace(0, 1, 14); xs = np.linspace(-90, 90, 46)
    dz, y = prof_pt(ss, hh)
    X, Si = np.meshgrid(xs, ss)
    Yg = np.repeat(y[:, None], len(xs), 1) + 0.4 * np.sin(X / 2.0 + tm * 3 + Si * 5)
    Zg = zf + np.repeat(dz[:, None], len(xs), 1)
    Pt = np.stack([X, Yg, Zg], -1)
    a = Pt[:-1, :-1]; b = Pt[:-1, 1:]; c = Pt[1:, 1:]; d = Pt[1:, :-1]
    Tr = np.concatenate([np.stack([a, b, c], -2).reshape(-1, 3, 3), np.stack([a, c, d], -2).reshape(-1, 3, 3)])
    idx = (np.abs(np.floor(Tr.mean(1)[:, 0] * 0.7) + np.floor(Tr.mean(1)[:, 1] * 0.9)).astype(int)) % len(FURS)
    cl = np.array(FURS)[idx] * 0.5 + 20
    fr.tris(Tr, cl, 1, cull=False)
    # individual tumbling dogs on the surface
    s = WD['s'] * 0.78
    dz, y = prof_pt(s, hh)
    ds = 0.01; dz2, y2 = prof_pt(np.clip(s + ds, 0, 1), hh)
    tz, ty = dz2 - dz, y2 - y; nl = np.hypot(tz, ty) + 1e-9
    nz_, ny_ = -ty / nl, tz / nl  # normal toward front/up
    nz_ = -np.abs(nz_); ny_ = np.abs(ny_)
    px = WD['x'] + 0.6 * np.sin(tm * 2 + WD['ph']); py = y + ny_ * 0.9 + 0.25 * np.sin(tm * 5 + WD['ph']); pz = zf + dz + nz_ * 0.9
    Ms = []
    for i in range(NWD):
        Ms.append(C(T(px[i], py[i], pz[i]), Ry(math.pi + WD['yaw'][i]), Rx(WD['spin'][i] * tm * 0.6 + WD['ph'][i]),
                    T(0, -0.5, 0), S(WD['sc'][i])))
    Ms = np.array(Ms)
    Vw = np.einsum('dij,nj->dni', Ms[:, :3, :3], V) + Ms[:, None, :3, 3]
    Tr = Vw[:, F].reshape(-1, 3, 3)
    furs = np.array(FURS)[WD['fur']]
    kindcol = np.stack([furs, furs * 0.65, np.clip(furs * 0.6 + 110, 0, 255), np.full_like(furs, 30)], 1)  # (D,4,3)
    cl = kindcol[:, P].reshape(-1, 3) * (1 + DOGJ[:len(Tr)])
    fr.tris(Tr, cl, 1, cull=True)

def collar_on_sand(fr):
    for k in range(10):
        a = k / 10 * 2 * math.pi
        fr.mesh(BOX, C(T(0.32 + 0.17 * math.cos(a), 0.03, -2.3 + 0.17 * math.sin(a)), Ry(-a), S(0.045, 0.03, 0.11)), RED, jit=0.04)
    fr.mesh(CYL6, C(T(0.32, 0.03, -2.1), S(0.045, 0.02, 0.045)), GOLD, jit=0)
    # paw prints to the sea
    for k in range(14):
        z = -1.8 + k * 0.45; x = 0.3 + 0.12 * (1 if k % 2 else -1) + 0.02 * k
        fr.mesh(ICO0, C(T(x, -0.02 - max(0, z - 3.5) * 0.12, z), S(0.07, 0.012, 0.08)), (150, 128, 95), jit=0)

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

# ================= scenes =================
MOUTH = None
def mo(f): return float(MOUTH[min(f, len(MOUTH) - 1)])

def sc_title(fr, tm, lt, f):
    yard(fr, tm)
    dog(fr, C(T(0, 0, 5.2), Ry(math.pi)), tm, sit=True, mo=mo(f), hyaw=0.25 * math.sin(lt * 1.5), hpitch=-0.1)
    a = -0.5 + lt * 0.12; r = 3.1 - lt * 0.15
    cam = dict(pos=(math.sin(a) * r, 1.0, 5.2 - math.cos(a) * r), tgt=(0, 0.62, 5.2), fov=48)
    return cam, pal('dawn')

def room(fr, tm):
    fr.mesh(BOX, C(T(0, -0.05, 0), S(7, 0.1, 9)), (170, 118, 78), layer=0, jit=0.02)
    for k in range(-3, 4):
        fr.mesh(BOX, C(T(k, 0.001, 0), S(0.98, 0.01, 9)), (176 - 8 * (k % 2), 124 - 6 * (k % 2), 82), layer=0, jit=0.0)
    fr.mesh(BOX, C(T(0, 1.5, 3.1), S(7, 3, 0.2)), (238, 220, 190), jit=0.01)
    fr.mesh(BOX, C(T(-3.1, 1.5, 0), S(0.2, 3, 9)), (228, 208, 178), jit=0.01)
    fr.mesh(BOX, C(T(0, 0.06, 3.0), S(7, 0.12, 0.05)), (250, 245, 235), jit=0)
    # window with morning light
    fr.mesh(BOX, C(T(1.2, 1.65, 3.0), S(1.7, 1.4, 0.06)), (255, 225, 160), jit=0.0)
    fr.mesh(BOX, C(T(1.2, 1.65, 2.97), S(1.8, 0.08, 0.04)), (255, 255, 255), jit=0)
    fr.mesh(BOX, C(T(1.2, 1.65, 2.97), S(0.08, 1.5, 0.04)), (255, 255, 255), jit=0)
    fr.mesh(BOX, C(T(1.2, 0.93, 2.92), S(2.0, 0.07, 0.2)), (255, 255, 255), jit=0)
    # sunbeam on floor
    fr.mesh(BOX, C(T(0.9, 0.006, 1.2), Ry(0.2), S(1.6, 0.005, 1.5)), (215, 160, 105), layer=0, jit=0)
    # bed + sleeping owner (just a blanket hill)
    fr.mesh(BOX, C(T(-1.9, 0.22, 1.6), S(2.1, 0.44, 2.9)), (110, 80, 60))
    fr.mesh(BOX, C(T(-1.9, 0.5, 1.6), S(2.0, 0.16, 2.8)), (245, 245, 240))
    fr.mesh(BOX, C(T(-1.9, 0.9, 3.0), S(2.1, 0.9, 0.12)), (100, 72, 55))
    fr.mesh(BOX, C(T(-1.9, 0.66, 2.6), S(1.2, 0.18, 0.5)), (255, 255, 255))
    breathe = 1 + 0.03 * math.sin(tm * 1.6)
    fr.mesh(ICO1, C(T(-1.95, 0.6, 1.4), S(0.55, 0.32 * breathe, 1.0)), (120, 95, 175), jit=0.05)
    fr.mesh(BOX, C(T(-1.9, 0.6, 1.0), S(2.04, 0.1, 1.8)), (120, 95, 175), jit=0.05)
    fr.mesh(ICO1, C(T(-1.95, 0.78, 2.45), S(0.14, 0.12, 0.13)), HAIR)
    # nightstand + lamp
    fr.mesh(BOX, C(T(-2.5, 0.3, -0.3), S(0.6, 0.6, 0.5)), (140, 100, 70))
    fr.mesh(CONE6, C(T(-2.5, 0.75, -0.3), S(0.18, 0.3, 0.18)), (250, 230, 190))
    # rug
    fr.mesh(CYL8, C(T(0.5, 0.0, 0.2), S(1.3, 0.02, 0.9)), (190, 90, 80), layer=0, jit=0.05)
    # bowl
    fr.mesh(CYL8, C(T(1.25, 0, -0.1), S(0.22, 0.1, 0.22)), (60, 120, 210), jit=0.04)
    fr.mesh(CYL8, C(T(1.25, 0.1, -0.1), S(0.17, 0.005, 0.17)), (30, 60, 110), jit=0)

def sc_bed(fr, tm, lt, f):
    room(fr, tm)
    talking = tm >= L[2]['start']
    look = 0.9 if (lt % 2.4) < 1.0 and talking else 0.0
    dog(fr, C(T(0.45, 0, 0.35), Ry(math.pi - 0.15)), tm, sit=True, mo=mo(f), hyaw=-look * 0.9, hpitch=0.25 * (look > 0) - 0.1)
    p = lt / (SC['bed'][1] - SC['bed'][0])
    cam = dict(pos=(1.1 - 0.4 * p, 1.05 - 0.15 * p, -2.6 + 0.6 * p), tgt=(0.2, 0.7, 1.0), fov=50)
    return cam, pal('room')

def sc_mail(fr, tm, lt, f):
    yard(fr, tm)
    dur = SC['mail'][1] - SC['mail'][0]
    mx = -6 + 12 * (lt / dur)
    dx = mx - (-0.8); yaw = math.atan2(dx, -(0.3 - 3.0))
    dog(fr, C(T(-0.8, 0, 3.0), Ry(math.pi)), tm, sit=True, mo=mo(f), hyaw=-max(-1.1, min(1.1, yaw)) * 0.9, hpitch=0.0, sad=-0.5, wag=0.3)
    person(fr, C(T(mx, 0, 0.3), Ry(math.pi / 2)), tm, shirt=(70, 100, 170), pants=(45, 60, 110), walk=1.0, cap=(40, 65, 140), bag=True)
    cam = dict(pos=(2.4 - lt * 0.08, 1.2, -2.4), tgt=(-0.6, 0.75, 3.0), fov=44)
    return cam, pal('morning')

def sc_beach(fr, tm, lt, f):
    beach(fr, tm)
    person(fr, C(T(-0.55, 0, 0)), tm, shirt=(235, 120, 70), pants=(60, 100, 150), sit=True, lean=0.1)
    talking = tm >= L[6]['start']
    dog(fr, C(T(0.55, 0, 0.1)), tm, sit=True, mo=mo(f), hyaw=-0.7 if talking else 0.2 * math.sin(lt), hpitch=-0.3 if talking else 0)
    p = lt / (SC['beach'][1] - SC['beach'][0])
    cam = dict(pos=(0.05 + 0.2 * p, 1.4, -3.9 + 0.5 * p), tgt=(0.0, 0.9, 8), fov=52)
    return cam, pal('noon')

def sc_sunset(fr, tm, lt, f):
    beach(fr, tm)
    person(fr, C(T(-0.55, 0, 0)), tm, shirt=(235, 120, 70), pants=(60, 100, 150), sit=True, lean=0.22, headdown=0.35 + 0.1 * math.sin(lt * 0.5))
    dog(fr, C(T(0.4, 0, 0.1), Ry(-0.35)), tm, sit=True, mo=mo(f), hyaw=-0.55, hpitch=-0.35, sad=1.0, wag=0.25)
    dur = SC['sunset'][1] - SC['sunset'][0]; p = lt / dur
    cam = dict(pos=(3.0 - 0.6 * p, 0.85, 2.3 - 0.5 * p), tgt=(-0.1, 0.65, -0.2), fov=44 - 6 * p)
    return cam, pal('sunset')

def sc_shake(fr, tm, lt, f):
    wv = wave_state(tm); rc = recede_at(tm)
    beach(fr, tm, dogwave=wv, recede=rc)
    if wv: dogwave(fr, tm, *wv)
    person(fr, C(T(-0.55, 0, 0)), tm, shirt=(235, 120, 70), pants=(60, 100, 150), sit=True, lean=0.0, headdown=-0.15 + 0.3 * rc * (1 - ease((tm - T_WAVE0) / 1.5)))
    dog(fr, C(T(0.55, 0, 0.1)), tm, sit=True, mo=mo(f), hyaw=0.0, hpitch=-0.15, wag=0.6)
    k = ease((tm - T_WAVE0 - 0.4) / 2.2) if tm < L[12]['start'] - 0.1 else 0
    zoom = ease((tm - L[12]['start'] + 0.1) / 1.0)
    shake = 0.03 + 0.05 * ease((tm - SC['shake'][0]) / 4)
    j = lambda s: shake * math.sin(tm * 37 + s) * math.sin(tm * 13 + 2 * s)
    pos = lerp((0.3 + j(1), 1.6 + j(2), -4.4), (0.4 + j(1), 1.5 + j(2), -4.0), k)
    tgt = lerp((0.0, 1.0, 8), (0, 2.0, 60), k)
    fov = 52 - 20 * k
    lift = ease((tm - T_REC0) / 2.5) * (1 - k)
    pos = pos + np.array((0, 1.0 * lift, -0.6 * lift)); tgt = tgt + np.array((0, -0.9 * lift, 0))
    if zoom > 0:
        zf, hh = wv
        pos = lerp(pos, (-2.5 + j(1) * 2, 3.4 + j(2) * 2, -3.0), zoom)
        tgt = lerp(tgt, (6, hh * 0.55, zf), zoom); fov = 52 - (34 * zoom + 20 * k * (1 - zoom))
    return dict(pos=tuple(pos), tgt=tuple(tgt), fov=fov), mixpal('sunset', 'dusk', ease((tm - SC['shake'][0]) / 5))

def sc_run(fr, tm, lt, f):
    wv = wave_state(tm)
    beach(fr, tm, dogwave=wv, recede=1.0)
    if wv: dogwave(fr, tm, *wv)
    rr = max(0, tm - T_MAXRUN)
    if rr <= 0:
        # Max stands up, delighted, turned to you
        dog(fr, C(T(0.6, 0, 0.9), Ry(math.pi)), tm, sit=False, mo=mo(f), hyaw=0.2 * math.sin(tm * 3), hpitch=-0.35, wag=1.6)
    else:
        z = 0.9 + 4.8 * rr + 0.4 * rr * rr; yaw = math.pi * (1 - ease(rr / 0.35))
        dog(fr, C(T(0.6 + 0.3 * math.sin(rr * 2), -max(0, z - 3.5) * 0.12, z), Ry(yaw)), tm, sit=False, mo=0, run=min(1, rr * 3), wag=1.2)
    stand = ease((tm - T_MAXRUN - 0.2) / 0.6)
    if stand < 0.5:
        person(fr, C(T(-0.55, 0, -0.3)), tm, shirt=(235, 120, 70), pants=(60, 100, 150), sit=True, headdown=-0.1)
    else:
        person(fr, C(T(-0.55, 0, -0.6)), tm, shirt=(235, 120, 70), pants=(60, 100, 150), reach=stand, walk=0.25 * stand)
    j = lambda s: 0.08 * math.sin(tm * 37 + s) * math.sin(tm * 13 + 2 * s)
    k = ease((tm - L[14]['start']) / 1.4)
    pos = lerp((0.9 + j(1), 0.75 + j(2), -0.9), (-0.2 + j(1), 1.75 + j(2), -3.7), k)
    tgt = lerp((0.6, 1.0, 2.0), (0.5, 2.2, 20), k)
    return dict(pos=tuple(pos), tgt=tuple(tgt), fov=lerp(46, 58, k)), pal('dusk')

def sc_after(fr, tm, lt, f):
    beach(fr, tm, wet=True, calm=True)
    collar_on_sand(fr)
    person(fr, C(T(-0.6, -0.36, 5.6), Ry(0.1)), tm, shirt=(235, 120, 70), pants=(60, 100, 150), headdown=0.35)
    dur = SC['after'][1] - SC['after'][0]; p = lt / dur
    cam = dict(pos=(0.6 - 0.1 * p, 0.95 - 0.15 * p, -4.6 + 0.5 * p), tgt=(0.0, 0.35, 6), fov=50)
    return cam, pal('blue')

FUN = dict(title=sc_title, bed=sc_bed, mail=sc_mail, beach=sc_beach, sunset=sc_sunset, shake=sc_shake, run=sc_run, after=sc_after)

# ================= 2D overlays =================
FB = '/usr/share/fonts/opentype/inter/Inter-Black.otf'
if not os.path.exists(FB): FB = '/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf'
_fc = {}
def font(sz):
    if sz not in _fc: _fc[sz] = ImageFont.truetype(FB, sz)
    return _fc[sz]

caps = []
for m in meta:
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
    d = ImageDraw.Draw(img); sz = 92; f = font(sz)
    words = [w[0].upper() for w in c['words']]
    sp = f.getlength(' ') * 1.3; widths = [f.getlength(w) * 1.09 for w in words]
    lines = [[]]; lw = 0
    for k, wv in enumerate(widths):
        if lines[-1] and lw + sp + wv > 920: lines.append([]); lw = 0
        lw += (sp if lines[-1] else 0) + wv; lines[-1].append(k)
    pop = 1 + 0.12 * max(0, 1 - (tm - c['t0']) / 0.12)
    y0 = 1330 - (len(lines) - 1) * 56
    if c['sp'] == 'D':
        d.rounded_rectangle((540 - 95, y0 - 125, 540 + 95, y0 - 70), 28, fill=(255, 140, 30))
        d.text((540, y0 - 97), 'MAX', font=font(38), fill=(255, 255, 255), anchor='mm')
    for li, line in enumerate(lines):
        tw = sum(widths[k] for k in line) + sp * (len(line) - 1); x = 540 - tw / 2; y = y0 + li * 112
        for k in line:
            w, a, b = c['words'][k]
            act = a <= tm < b or (k == len(words) - 1 and tm >= b)
            col = ((255, 222, 0) if c['sp'] == 'N' else (120, 235, 255)) if act else (255, 255, 255)
            s2 = int(sz * (1.08 * pop if act else 1))
            d.text((x + widths[k] / 2, y), words[k], font=font(s2), fill=col, stroke_width=10, stroke_fill=(0, 0, 0), anchor='mm')
            x += widths[k] + sp

CARDS = {'bed': '7:00 AM', 'mail': '9:00 AM', 'beach': '12:00 PM', 'sunset': '6:47 PM'}
def card(img, txt, age):
    d = ImageDraw.Draw(img); p = ease(age / 0.3); y = 250 - (1 - p) * 140; w = 310
    d.rounded_rectangle((540 - w / 2, y - 48, 540 + w / 2, y + 48), 48, fill=(20, 20, 30), outline=(255, 255, 255), width=5)
    d.text((540, y), txt, font=font(56), fill=(255, 255, 255), anchor='mm')

def big(d, y, txt, sz, col=(255, 255, 255)):
    d.text((540, y), txt, font=font(sz), fill=col, stroke_width=12, stroke_fill=(0, 0, 0), anchor='mm')

def frame(f):
    tm = f / FPS
    s = next((s for s in ORDER if SC[s][0] <= tm < SC[s][1]), 'after')
    lt = tm - SC[s][0]
    fr = Frame()
    cam, env = FUN[s](fr, tm, lt, f)
    img = render(fr, cam, env, W, H, ss=2)
    d = ImageDraw.Draw(img)
    if s == 'title':
        sc = 1 + 0.15 * max(0, 1 - lt / 0.25)
        big(d, 260, 'WHAT IF YOUR DOG', int(86 * sc)); big(d, 370, 'COULD TALK?', int(122 * sc), (255, 222, 0))
    if s in CARDS: card(img, CARDS[s], lt)
    if s == 'run' and tm > T_CRASH - 0.35:
        q = (tm - (T_CRASH - 0.35)) / 0.35
        img = Image.blend(img, Image.new('RGB', (W, H), (250, 245, 235)), min(1, q))
        d = ImageDraw.Draw(img)
    if s == 'after':
        if lt < 0.9: img = Image.blend(Image.new('RGB', (W, H), (250, 245, 235)), img, ease(lt / 0.9)); d = ImageDraw.Draw(img)
        if tm > L[16]['start'] - 0.1:
            a = tm - L[16]['start'] + 0.1; sc = 1 + 0.2 * max(0, 1 - a / 0.3)
            big(d, 280, 'HUG YOUR DOG', int(104 * sc)); big(d, 400, 'TODAY.', int(130 * sc), (255, 222, 0))
        fo = (TOTAL - tm) / 1.0
        if fo < 1: img = Image.blend(Image.new('RGB', (W, H), (0, 0, 0)), img, max(0, fo)); d = ImageDraw.Draw(img)
    if not (s == 'after' and tm > L[16]['start'] - 0.1):
        caption(img, tm)
    return img

def init():
    global MOUTH
    MOUTH = np.load(f'{BASE}/mouth.npy')
def frame_bytes(f): return frame(f).tobytes()

if __name__ == '__main__':
    print('total', round(TOTAL, 2), {k: [round(a, 2) for a in v] for k, v in SC.items()}, 'crash', round(T_CRASH, 2))
    build_audio(); init()
    if len(sys.argv) > 1 and sys.argv[1] == 'preview':
        ts = [float(x) for x in sys.argv[2].split(',')]
        import time
        for tp in ts:
            t0 = time.time(); im = frame(int(tp * FPS)); im.resize((360, 640)).save(f'{BASE}/p_{tp:05.1f}.png'); print(tp, round(time.time() - t0, 2), 's')
        sys.exit()
    out = sys.argv[1]
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                           '-i', f'{BASE}/mix.wav', '-c:v', 'libx264', '-preset', 'medium', '-crf', '19', '-pix_fmt', 'yuv420p',
                           '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-shortest', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
    with Pool(4, initializer=init) as pool:
        for i, b in enumerate(pool.imap(frame_bytes, range(NF), chunksize=4)):
            ff.stdin.write(b)
            if i % 150 == 0: print('frame', i, '/', NF, flush=True)
    ff.stdin.close(); ff.wait(); print('done', out)
