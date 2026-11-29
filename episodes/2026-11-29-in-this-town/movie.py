import json, math, re, subprocess, sys, os, random
import numpy as np, soundfile as sf
from PIL import Image, ImageDraw, ImageFont, ImageChops
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chars import *

W, H, FPS, SR = 1080, 1920, 30, 24000
BASE = os.path.dirname(os.path.abspath(__file__))
meta = json.load(open(f'{BASE}/vo/meta.json'))

# ================= timeline =================
GAP = {0: 0.9, 2: 0.6, 4: 1.6, 5: 0.8, 6: 0.5, 7: 1.0, 8: 2.8, 9: 0.8, 10: 0.9, 11: 1.0, 12: 2.0, 13: 3.4}
t = 0.3
for m in meta:
    m['start'] = t; m['end'] = t + m['dur']; t = m['end'] + GAP.get(m['i'], 0.4)
TOTAL = t; NF = int(TOTAL * FPS)
L = {m['i']: m for m in meta}
ORDER = ['title', 'mail', 'mayor', 'fire', 'stop', 'bus', 'end']
SC = {}
for s in ORDER:
    ls = [m for m in meta if m['scene'] == s]; SC[s] = [ls[0]['start'], ls[-1]['end']]
for a, b in zip(ORDER, ORDER[1:]):
    cut = SC[b][0] - 0.25; SC[a][1] = cut; SC[b][0] = cut
SC['title'][0] = 0; SC['end'][1] = TOTAL
T_RAIN = L[7]['start'] + 2.5
T_SNOW = L[7]['end'] - 0.6
T_BUS0 = SC['bus'][0]; T_BUSSTOP = L[9]['start'] + 2.6
T_KID = L[9]['end'] - 0.6
T_STAND = L[12]['start'] + 0.4

def weather(tm):
    if tm < T_RAIN: return 'clear'
    if tm < T_SNOW: return 'rain'
    return 'snow'

# ================= audio =================
def build_audio():
    import music
    MSR = music.SR
    N = int(TOTAL * SR) + SR
    mouths = {k: np.zeros(N) for k in 'MYB'}
    vo = np.zeros(int(TOTAL * MSR) + MSR)
    for m in meta:
        a, _ = sf.read(f"{BASE}/vo/{m['i']:02d}.wav"); s0 = int(m['start'] * SR)
        if m['sp'] in mouths: mouths[m['sp']][s0:s0 + len(a)] += a
        n2 = int(round(len(a) * MSR / SR)); a2 = np.fft.irfft(np.fft.rfft(a), n2) * (n2 / len(a))
        i0 = int(m['start'] * MSR); vo[i0:i0 + n2] += a2
    M = dict(stop=SC['stop'][0], cuts=[SC['mail'][0], SC['mayor'][0], SC['fire'][0]], cheer=L[4]['end'] - 0.1,
             siren=SC['fire'][0] + 0.05, warm=L[11]['start'] - 0.3, stand=T_STAND, rain=(T_RAIN, T_SNOW),
             bus=(T_BUS0, T_BUSSTOP, T_KID), final=TOTAL - 4.6, bells_from=0)
    mus, sfx = music.make(TOTAL, M)
    n = mus.shape[1]; v = vo[:n]
    k = int(0.3 * MSR)
    act = np.convolve((np.abs(v) > 0.015).astype(float), np.ones(k) / k, 'same')
    duck = 1 - 0.55 * np.clip(act * 4, 0, 1)
    rms = lambda x: np.sqrt(np.mean(x[np.abs(x) > 1e-4] ** 2)) if np.any(np.abs(x) > 1e-4) else 1
    mus *= 0.034 / rms(mus)
    mix = v[None] * 1.05 + mus * duck + sfx * (1 - 0.3 * np.clip(act * 4, 0, 1))
    tt = np.arange(n) / MSR
    mix *= np.clip((TOTAL - tt) / 1.2, 0, 1)
    mix *= 0.9 / np.percentile(np.abs(mix), 99.98)
    ax = np.abs(mix); mix = np.sign(mix) * np.where(ax < 0.8, ax, 0.8 + 0.18 * np.tanh((ax - 0.8) / 0.18))
    print('rms voice/music/sfx', round(rms(v), 4), round(rms(mus * duck), 4), round(rms(sfx), 4), 'peak', round(np.abs(mix).max(), 3))
    sf.write(f'{BASE}/mix.wav', mix.T.astype(np.float32), MSR)
    spf = SR // FPS; out = {}
    for kk, vv in mouths.items():
        mo_ = np.array([np.sqrt(np.mean(vv[f * spf:(f + 1) * spf] ** 2)) for f in range(NF + 2)])
        out[kk] = np.convolve(np.clip(mo_ / 0.055, 0, 1), [0.25, 0.5, 0.25], 'same')
    np.savez(f'{BASE}/mouth.npz', **out)

MOUTH = None
def mo(k, f):
    a = MOUTH[k]; return float(a[min(f, len(a) - 1)])

# ================= props & sets =================
def house2(fr, x, z, wc=(232, 205, 160), rc=(160, 60, 52), rot=0.0, s=1.0, lit=False, snow=0.0):
    R = C(T(x, 0, z), Ry(rot), S(s))
    fr.mesh(BOX, C(R, T(0, 1.4, 0), S(5, 2.8, 4)), wc, jit=0.03)
    fr.mesh(PRISM, C(R, T(0, 2.8, 0), S(5.6, 1.8, 4.6)), lerp(rc, (240, 245, 250), snow), jit=0.05)
    fr.mesh(BOX, C(R, T(0.4, 0.95, -2.01), S(1.0, 1.9, 0.05)), (110, 70, 40), jit=0)
    for wx in (-1.5, 1.8):
        fr.mesh(BOX, C(R, T(wx, 1.7, -2.01), S(0.9, 0.8, 0.05)), (255, 210, 120) if lit else (200, 225, 240), jit=0, emit=lit)
        fr.mesh(BOX, C(R, T(wx, 1.7, -2.03), S(0.08, 0.8, 0.04)), (255, 255, 255), jit=0)
    fr.mesh(BOX, C(R, T(1.6, 3.4, 0.8), S(0.5, 1.2, 0.5)), (150, 80, 70))

def tree2(fr, x, z, s=1.0, snow=0.0):
    col = lerp((60, 130, 60), (235, 240, 245), snow * 0.7)
    fr.mesh(CYL5, C(T(x, 0, z), S(0.15 * s, 1.2 * s, 0.15 * s)), (110, 75, 45))
    fr.mesh(CONE6, C(T(x, 0.9 * s, z), S(1.0 * s, 1.6 * s, 1.0 * s)), col)
    fr.mesh(CONE6, C(T(x, 1.8 * s, z), S(0.75 * s, 1.3 * s, 0.75 * s)), np.array(col) * 1.08)

def streetlamp(fr, x, z, on=False):
    fr.mesh(CYL6, C(T(x, 0, z), S(0.06, 3.6, 0.06)), (60, 62, 70))
    fr.mesh(BOX, C(T(x, 3.65, z - 0.25), S(0.12, 0.08, 0.6)), (60, 62, 70))
    fr.mesh(BOX, C(T(x, 3.55, z - 0.5), S(0.3, 0.12, 0.3)), (255, 225, 150) if on else (230, 230, 220), jit=0, emit=on)

def street(fr, tm, snow=0.0, fence=False, lit=False, lamps=True, far_side=True):
    tr, cl = cached('lawn', lawn_env)
    if snow > 0: cl = cl * (1 - snow) + np.array((238, 242, 248))[None] * snow * (1 + 0.03 * np.sin(tr.mean(1)[:, :1] * 7))
    fr.tris(tr, cl, 0)
    fr.mesh(BOX, C(T(0, 0.01, 0.3), S(70, 0.04, 2.2)), lerp((205, 200, 195), (235, 238, 245), snow * 0.8), layer=0, jit=0.02)
    fr.mesh(BOX, C(T(0, 0.0, -4), S(70, 0.04, 5.6)), lerp((70, 72, 80), (120, 122, 132), snow * 0.5), layer=0, jit=0.02)
    fr.mesh(BOX, C(T(0, 0.01, -8.3), S(70, 0.04, 2.2)), lerp((205, 200, 195), (235, 238, 245), snow * 0.8), layer=0, jit=0.02)
    for k in range(-10, 11):
        fr.mesh(BOX, C(T(k * 3.2, 0.03, -4), S(1.4, 0.02, 0.15)), (240, 230, 180), layer=0, jit=0)
    homes = [(1.0, 9.5, (232, 205, 160), (160, 60, 52), 0), (-8.5, 12, (180, 200, 230), (70, 80, 110), 0.15),
             (10.5, 13, (240, 220, 170), (120, 70, 50), -0.2), (-17, 10, (215, 180, 200), (110, 60, 80), 0.1), (19, 10, (190, 220, 190), (80, 110, 80), -0.1)]
    if far_side:
        homes += [(-5, -14, (240, 210, 170), (150, 70, 60), math.pi), (5, -14.5, (200, 215, 235), (80, 90, 120), math.pi), (15, -15, (235, 225, 190), (130, 80, 60), math.pi), (-15, -14, (210, 190, 220), (100, 70, 110), math.pi)]
    for x, z, wc, rc, r in homes: house2(fr, x, z, wc, rc, r, lit=lit, snow=snow)
    for x, z, s in ((-4.5, 6, 1.1), (5.5, 6.5, 1.3), (-14, 18, 1.6), (14, 20, 1.8), (-3, 22, 2.0), (6, 26, 2.2), (-22, 16, 2.0), (22, 18, 2.2), (-10, -12, 1.4), (10, -12, 1.5)):
        tree2(fr, x, z, s, snow)
    if lamps:
        for x in (-12, -4, 4, 12): streetlamp(fr, x + 0.5, 1.45, on=lit)
    if fence:
        for k in range(-40, 41):
            x = k * 0.32
            fr.mesh(BOX, C(T(x, 0.3, 1.9), S(0.16, 0.6, 0.05)), (250, 248, 240), jit=0.03)
            fr.mesh(PRISM, C(T(x, 0.6, 1.9), S(0.16, 0.1, 0.05)), (250, 248, 240), jit=0)
        for y in (0.18, 0.46):
            fr.mesh(BOX, C(T(0, y, 1.95), S(26, 0.08, 0.04)), (225, 222, 215), jit=0)

def cap(fr, Hm, col):
    fr.mesh(CYL8, C(Hm, T(0, 0.19, -0.01), S(0.17, 0.09, 0.17)), col)
    fr.mesh(BOX, C(Hm, T(0, 0.2, 0.15), S(0.22, 0.02, 0.14)), np.array(col) * 0.8)

def tophat(fr, Hm):
    fr.mesh(CYL8, C(Hm, T(0, 0.2, 0), S(0.24, 0.02, 0.24)), (30, 30, 35))
    fr.mesh(CYL8, C(Hm, T(0, 0.2, 0), S(0.14, 0.32, 0.14)), (30, 30, 35))
    fr.mesh(CYL8, C(Hm, T(0, 0.24, 0), S(0.145, 0.05, 0.145)), (200, 30, 40), jit=0)

def helmet(fr, Hm):
    fr.mesh(ICO1, C(Hm, T(0, 0.15, -0.01), S(0.21, 0.13, 0.23)), (210, 30, 30))
    fr.mesh(CYL8, C(Hm, T(0, 0.12, -0.03), S(0.27, 0.02, 0.29)), (190, 25, 25))
    fr.mesh(BOX, C(Hm, T(0, 0.2, 0.2), S(0.1, 0.12, 0.03)), GOLD, jit=0)

def dal_spots(fr, root, Hm):
    for x, y, z in ((0.235, 0.45, -0.05), (-0.235, 0.38, -0.18), (0.22, 0.3, -0.25), (-0.23, 0.55, 0.0), (0.1, 0.12, -0.28), (-0.16, 0.2, -0.1)):
        fr.mesh(BOX, C(root, T(x, y, z), S(0.02 if abs(x) > 0.2 else 0.08, 0.07, 0.09)), (25, 25, 25), jit=0)
    for x, y, z in ((0.14, 0.12, 0.05), (-0.1, 0.17, -0.05), (0.05, 0.22, -0.1)):
        fr.mesh(BOX, C(Hm, T(x, y, z), S(0.06, 0.03, 0.06)), (25, 25, 25), jit=0)

def podium_plaza(fr, tm, cheer):
    def plaza():
        xs = np.linspace(-30, 30, 41); zs = np.linspace(-18, 24, 29)
        return grid(xs, zs, np.zeros((len(zs), len(xs))), lambda c: np.array((185, 180, 172))[None] * (1 + np.random.RandomState(2).uniform(-0.04, 0.04, (len(c), 1))))
    tr, cl = cached('plaza', plaza); fr.tris(tr, cl, 0)
    for k in range(-12, 13):
        fr.mesh(BOX, C(T(k * 1.5, 0.002, 2), S(0.04, 0.01, 40)), (165, 160, 152), layer=0, jit=0)
    # town hall
    fr.mesh(BOX, C(T(0, 2.5, 10), S(12, 5, 3)), (235, 228, 210), jit=0.02)
    fr.mesh(PRISM, C(T(0, 5, 9.6), S(12.6, 1.8, 2.2)), (200, 190, 175))
    for k in range(6):
        fr.mesh(CYL8, C(T(-4.4 + k * 1.76, 0.4, 8.2), S(0.28, 4.3, 0.28)), (245, 242, 232), jit=0.02)
    for k in range(3):
        fr.mesh(BOX, C(T(0, 0.13 + k * 0.13, 7.6 + k * 0.25), S(11 - k * 0.6, 0.13, 0.8)), (210, 205, 195), jit=0.02)
    fr.mesh(BOX, C(T(0, 2.4, 8.48), S(1.6, 2.6, 0.05)), (110, 70, 40), jit=0)
    # flags
    for x in (-5.5, 5.5):
        fr.mesh(CYL5, C(T(x, 0, 5), S(0.05, 4.6, 0.05)), (200, 200, 205))
        wv = math.sin(tm * 4 + x) * 0.25
        fr.mesh(BOX, C(T(x, 4.15, 5), Ry(wv), T(0.6, 0, 0), S(1.2, 0.7, 0.03)), (40, 90, 190) if x < 0 else (220, 50, 60), cull=False)
    # podium
    fr.mesh(BOX, C(T(0, 0.5, 3), S(1.8, 1.0, 1.0)), (120, 80, 50), jit=0.03)
    fr.mesh(BOX, C(T(0, 0.55, 2.49), S(1.4, 0.6, 0.02)), (200, 40, 50), jit=0)
    fr.mesh(BOX, C(T(0, 0.55, 2.47), S(0.3, 0.3, 0.02)), GOLD, jit=0)
    fr.mesh(CYL5, C(T(0, 1.0, 2.6), S(0.015, 0.58, 0.015)), (40, 40, 45))
    fr.mesh(ICO0, C(T(0, 1.62, 2.57), Rx(-0.4), S(0.045, 0.045, 0.075)), (30, 30, 30))
    for x, z, s in ((-9, 6, 1.5), (9, 6, 1.5), (-11, 0, 1.3), (11, 0, 1.4)): tree2(fr, x, z, s)
    # crowd
    rr = np.random.RandomState(5)
    for row in range(3):
        for k in range(7):
            x = (k - 3) * 0.95 + rr.uniform(-0.2, 0.2) + (0.45 if row % 2 else 0); z = 1.2 - row * 1.0 + rr.uniform(-0.15, 0.15)
            hop = abs(math.sin(tm * 9 + k + row)) * 0.25 * cheer
            fc = FURS[rr.randint(len(FURS))]
            shadow(fr, x, z - 0.05, 0.28, 0.33, PLAZA, y=0.004, scale=1 - hop)
            dog(fr, C(T(x, hop, z), Ry(rr.uniform(-0.25, 0.25))), tm + k, sit=True, fur=fc, ear=fc * 0.7, hpitch=-0.25, wag=0.5 + cheer)

def firetruck(fr, tm, x0=0, pitch=0.0):
    R0 = T(x0, 0, -2.6)
    R = C(R0, T(0, 0.5, 0), Rz(pitch), T(0, -0.5, 0))
    shadow_box(fr, x0 + 0.3, -2.6, 8.0, 2.7, ROAD)
    red = (205, 35, 35)
    fr.mesh(BOX, C(R, T(-0.6, 1.3, 0), S(5.2, 1.7, 2.3)), red, jit=0.03)
    fr.mesh(BOX, C(R, T(2.6, 1.25, 0), S(1.6, 1.6, 2.3)), red, jit=0.03)
    fr.mesh(BOX, C(R, T(2.95, 1.65, 0), S(0.9, 0.6, 2.32)), (90, 140, 180), jit=0)
    fr.mesh(BOX, C(R, T(0.4, 1.0, 1.16), S(7.2, 0.15, 0.02)), (250, 250, 250), jit=0)
    fr.mesh(BOX, C(R, T(0.4, 0.45, 0), S(7.4, 0.3, 2.2)), (60, 60, 65), jit=0)
    for wx in (-2.4, -0.6, 2.6):
        for wz in (-1.1, 1.1):
            fr.mesh(CYL8, C(R0, T(wx, 0.48, wz - 0.12 * np.sign(wz)), Rx(math.pi / 2), S(0.48, 0.24, 0.48)), (30, 30, 32))
    for side in (-0.55, 0.55):
        fr.mesh(BOX, C(R, T(-0.6, 2.32, side), S(5.4, 0.07, 0.07)), (200, 200, 210), jit=0)
    for k in range(10):
        fr.mesh(BOX, C(R, T(-3.0 + k * 0.53, 2.32, 0), S(0.05, 0.05, 1.1)), (200, 200, 210), jit=0)
    on = int(tm * 5) % 2
    fr.mesh(BOX, C(R, T(2.6, 2.12, -0.5), S(0.3, 0.15, 0.3)), (255, 40, 40) if on else (90, 20, 20), jit=0, emit=True)
    fr.mesh(BOX, C(R, T(2.6, 2.12, 0.5), S(0.3, 0.15, 0.3)), (40, 80, 255) if not on else (20, 30, 90), jit=0, emit=True)

def busstop(fr, snow=0.0):
    x0, z0 = 0.0, 1.55
    fr.mesh(BOX, C(T(x0, 1.1, z0 + 0.45), S(2.6, 1.9, 0.06)), (150, 175, 195), jit=0.02)
    fr.mesh(BOX, C(T(x0, 2.1, z0), S(2.9, 0.1, 1.2)), (70, 75, 85))
    if snow > 0: fr.mesh(BOX, C(T(x0, 2.17, z0), S(2.9, 0.06 * snow, 1.2)), (240, 244, 250), jit=0.02)
    for sx in (-1.3, 1.3): fr.mesh(BOX, C(T(x0 + sx, 1.05, z0 + 0.4), S(0.08, 2.1, 0.08)), (70, 75, 85))
    fr.mesh(BOX, C(T(x0, 0.45, z0 + 0.15), S(2.0, 0.07, 0.45)), (140, 100, 65))
    for sx in (-0.8, 0.8): fr.mesh(BOX, C(T(x0 + sx, 0.22, z0 + 0.15), S(0.06, 0.45, 0.4)), (70, 75, 85))
    fr.mesh(CYL5, C(T(1.9, 0, 0.6), S(0.04, 2.6, 0.04)), (90, 95, 100))
    fr.mesh(BOX, C(T(1.9, 2.5, 0.6), S(0.5, 0.5, 0.04)), (230, 40, 50), jit=0)
    fr.mesh(BOX, C(T(1.9, 2.5, 0.575), S(0.36, 0.36, 0.02)), (255, 255, 255), jit=0)
    fr.mesh(BOX, C(T(1.9, 2.5, 0.56), S(0.08, 0.26, 0.02)), (30, 30, 40), jit=0)  # stylised "1"
    fr.mesh(BOX, C(T(1.79, 2.5, 0.56), S(0.08, 0.26, 0.02)), (30, 30, 40), jit=0)

def bus(fr, tm, x):
    R = T(x, 0, -2.5)
    shadow_box(fr, x, -2.5, 9.6, 2.9, lerp(ROAD, (120, 122, 132), 0.5))
    fr.mesh(BOX, C(R, T(0, 1.05, 0), S(9, 1.3, 2.5)), (40, 95, 170), jit=0.02)
    fr.mesh(BOX, C(R, T(0, 2.4, 0), S(9, 1.4, 2.5)), (235, 238, 240), jit=0.02)
    fr.mesh(BOX, C(R, T(-0.4, 2.3, 0), S(7.4, 0.8, 2.54)), (255, 220, 150), jit=0.0, emit=True)
    for k in range(6): fr.mesh(BOX, C(R, T(-3.6 + k * 1.45, 2.3, 0), S(0.12, 0.85, 2.56)), (235, 238, 240), jit=0)
    fr.mesh(BOX, C(R, T(4.51, 2.4, 0), S(0.04, 1.1, 2.2)), (60, 80, 110), jit=0)
    fr.mesh(BOX, C(R, T(4.52, 2.98, 0), S(0.04, 0.25, 1.4)), (255, 150, 30), jit=0, emit=True)
    for sz in (-0.85, 0.85): fr.mesh(BOX, C(R, T(4.52, 0.75, sz), S(0.04, 0.18, 0.35)), (255, 245, 200), jit=0, emit=True)
    fr.mesh(BOX, C(R, T(3.6, 1.6, 1.27), S(1.0, 2.4, 0.03)), (50, 60, 75), jit=0)
    for wx in (-3.0, 2.9):
        for wz in (-1.1, 1.1):
            fr.mesh(CYL8, C(R, T(wx, 0.5, wz - 0.1 * np.sign(wz)), Rx(math.pi / 2), S(0.5, 0.24, 0.5)), (30, 30, 32))

SIDEWALK = (205, 200, 195); LAWN = (95, 165, 70); PLAZA = (185, 180, 172); ROAD = (70, 72, 80)
def snowcol(c, snow): return lerp(c, (235, 238, 245), snow * 0.8)
def dog_phase(d, run=0.35): return math.pi * d / (2 * 0.5 * math.sin(0.75 * run))
def ppl_phase(d, walk, s=1.0): return math.pi * d / (2 * 0.9 * s * math.sin(0.5 * walk))

from engine import _cyl
SHM = _cyl(16)
def shadow(fr, x, z, rx, rz, gcol, y=0.035, yaw=0.0, scale=1.0):
    g = np.array(gcol, float); sc = max(0.4, scale)
    fr.mesh(SHM, C(T(x, y, z), Ry(yaw), S(rx * 1.35 * sc, 0.002, rz * 1.35 * sc)), g * 0.8, layer=1, jit=0, cull=False)
    fr.mesh(SHM, C(T(x, y + 0.002, z), Ry(yaw), S(rx * sc, 0.002, rz * sc)), g * (0.58 + 0.2 * (1 - scale)), layer=2, jit=0, cull=False)

def shadow_box(fr, x, z, sx, sz, gcol, y=0.03):
    g = np.array(gcol, float)
    fr.mesh(BOX, C(T(x, y, z), S(sx + 0.5, 0.002, sz + 0.4)), g * 0.8, layer=1, jit=0, cull=False)
    fr.mesh(BOX, C(T(x, y + 0.002, z), S(sx, 0.002, sz)), g * 0.6, layer=2, jit=0, cull=False)

def rod(fr, p0, p1, r, col):
    p0 = np.array(p0, float); p1 = np.array(p1, float); d = p1 - p0; ln = np.linalg.norm(d)
    yv = d / ln; xv = np.cross(yv, [0, 0, 1.0])
    if np.linalg.norm(xv) < 1e-6: xv = np.cross(yv, [1.0, 0, 0])
    xv /= np.linalg.norm(xv); zv = np.cross(xv, yv)
    M = np.eye(4); M[:3, 0] = xv * r; M[:3, 1] = yv * ln; M[:3, 2] = zv * r; M[:3, 3] = (p0 + p1) / 2
    fr.mesh(BOX, M, col, jit=0)

_cr = np.random.RandomState(9)
CONF = [(_cr.uniform(-4.5, 4.5), _cr.uniform(-3.5, 4.5), _cr.uniform(2.5, 6.5), _cr.uniform(0.9, 1.5), _cr.uniform(0, 6.28),
         [(240, 60, 70), (255, 210, 40), (60, 160, 240), (90, 200, 110), (240, 120, 200)][_cr.randint(5)]) for _ in range(150)]
def confetti(fr, tm, t0):
    a = tm - t0
    if a < 0: return
    for x, z, y0, v, ph, col in CONF:
        y = max(0.015, y0 - v * a)
        air = y > 0.02
        xx = x + (0.3 * math.sin(a * 2 + ph) if air else 0); zz = z + (0.3 * math.cos(a * 1.7 + ph) if air else 0)
        rot = (C(Rx(a * 6 + ph), Rz(a * 4 + 2 * ph)) if air else Ry(ph))
        fr.mesh(BOX, C(T(xx, y, zz), rot, S(0.09, 0.006, 0.06)), col, jit=0, cull=False, emit=True)

BISCUIT = dict(fur=np.array((168, 152, 132)), ear=np.array((115, 100, 85)), snout=np.array((215, 210, 205)))

# ================= palettes =================
def pal2(name):
    if name in ('dawn', 'morning', 'noon', 'blue', 'dusk', 'sunset'): return pal(name)
    if name == 'eve':
        return dict(sky=[(0, (40, 45, 95)), (0.6, (190, 120, 120)), (1, (250, 180, 130))], fog=(210, 150, 130), dens=0.025,
                    light=(-0.6, 0.35, -0.3), lcol=(1.0, 0.8, 0.65), amb=0.45, dif=0.5, skyamb=(0.08, 0.06, 0.12), under=(90, 120, 70))
    if name == 'rain':
        return dict(sky=[(0, (70, 75, 88)), (1, (140, 145, 155))], fog=(125, 130, 140), dens=0.045,
                    light=(-0.3, 0.8, -0.3), lcol=(0.75, 0.78, 0.85), amb=0.5, dif=0.35, under=(70, 90, 70))
    if name == 'snow':
        return dict(sky=[(0, (35, 40, 70)), (0.7, (110, 115, 150)), (1, (170, 170, 195))], fog=(150, 152, 178), dens=0.04,
                    light=(-0.3, 0.7, -0.4), lcol=(0.8, 0.83, 0.95), amb=0.5, dif=0.4, skyamb=(0.05, 0.05, 0.1), under=(200, 205, 220))
    if name == 'night':
        return dict(sky=[(0, (8, 10, 28)), (0.7, (30, 35, 70)), (1, (70, 70, 105))], fog=(60, 62, 92), dens=0.05,
                    light=(0.3, 0.7, -0.4), lcol=(0.55, 0.6, 0.85), amb=0.45, dif=0.35, skyamb=(0.04, 0.04, 0.09), under=(150, 155, 175))

# ================= scenes =================
def sc_title(fr, tm, lt, f):
    street(fr, tm, fence=True)
    for k in range(4):
        d = 1 if k % 2 == 0 else -1
        x0 = (-6 + k * 2.5) * d; dist = 1.2 * tm; x = x0 + d * dist; z = 0.3 if d > 0 else -8.3
        fc = FURS[(k * 3) % len(FURS)]
        shadow(fr, x, z, 0.3, 0.5, SIDEWALK, yaw=math.pi / 2)
        dog(fr, C(T(x, 0, z), Ry(math.pi / 2 * d)), tm + k, sit=False, run=0.35, fur=fc, ear=fc * 0.7, wag=1, phase=dog_phase(dist) + k)
    p = ease(lt / (SC['title'][1]))
    cam = dict(pos=tuple(lerp((9, 11, -16), (4.5, 2.4, -6.5), p)), tgt=tuple(lerp((0, 0, 2), (0, 0.8, 0.5), p)), fov=50)
    e = pal2('dawn'); e['dens'] = 0.009
    return cam, e

def sc_mail(fr, tm, lt, f):
    street(fr, tm, fence=True)
    t0 = SC['mail'][0]; t_stop = L[2]['start'] - 0.4; dur = t_stop - t0
    u = min(1, max(0, (tm - t0) / dur))
    mx = -5 + 5.0 * (1 - (1 - u) ** 2)
    speed = 5.0 * 2 * (1 - u) / dur
    run = 0.35 * min(1, speed / 1.3)
    deadpan = ease((tm - t_stop) / 0.4)
    shadow(fr, mx, 0.3, 0.3, 0.5, SIDEWALK, yaw=math.pi / 2)
    Hm = dog(fr, C(T(mx, 0, 0.3), Ry(math.pi / 2)), tm, sit=False, run=run, mo=mo('M', f), hyaw=-1.35 * deadpan, wag=0.2,
             fur=np.array((140, 88, 48)), ear=np.array((95, 60, 35)), phase=dog_phase(mx + 5))
    cap(fr, Hm, (40, 65, 140))
    fr.mesh(BOX, C(T(mx - 0.05, 0.5 - 0.5 * (1 - math.cos(abs(math.sin(dog_phase(mx + 5))) * 0.75 * run)), 0.3 + 0.25), S(0.34, 0.26, 0.08)), (130, 85, 45))
    yell = 0.0 if tm > L[2]['start'] - 0.3 else 1.0
    shadow(fr, 0.55, 2.6, 0.3, 0.25, LAWN, y=0.06)
    person(fr, C(T(0.55, 0, 2.6), Ry(math.pi)), tm, shirt=(90, 150, 90), pants=(60, 60, 80), lean=0.12 * yell,
           reach=(0.75 + 0.25 * math.sin(tm * 15)) * yell + 0.1, reach2=(0.55 + 0.2 * math.sin(tm * 11 + 1)) * yell, headdown=-0.2 * yell)
    cam = dict(pos=(mx + 1.2, 1.15, -2.6), tgt=(mx - 0.1, 0.8, 1.3), fov=46)
    return cam, pal2('morning')

def sc_mayor(fr, tm, lt, f):
    tc = L[4]['end'] - 0.1
    cheer = ease((tm - tc) / 0.2)
    podium_plaza(fr, tm, cheer)
    confetti(fr, tm, tc)
    Hm = dog(fr, C(T(0, 1.0, 3.15), Ry(math.pi)), tm, sit=False, mo=mo('Y', f), hpitch=-0.1 + 0.1 * math.sin(tm * 2), wag=0.8 + cheer)
    tophat(fr, Hm)
    p = lt / (SC['mayor'][1] - SC['mayor'][0])
    cam = dict(pos=(1.2 - 0.9 * p, 3.0 - 0.5 * p, -7.0 + 2.2 * p), tgt=(0, 1.3, 3.0), fov=46)
    return cam, pal2('noon')

def sc_fire(fr, tm, lt, f):
    street(fr, tm)
    ta = 1.5; u = min(1, lt / ta)
    x0 = -16 + 16 * (1 - (1 - u) ** 2)
    ps = lt - ta
    pitch = -0.03 * u if ps < 0 else -0.03 * math.exp(-ps * 3.5) * math.cos(ps * 10)
    firetruck(fr, tm, x0, pitch)
    for k, x in enumerate((-1.2, 0.0, 1.2)):
        root = C(T(x, 0, -0.6), Ry((k - 1) * -0.2))
        look = ease(1 - lt / 1.2) * -0.9
        shadow(fr, x, -0.65, 0.28, 0.33, SIDEWALK)
        Hm = dog(fr, root, tm + k, sit=True, fur=np.array((245, 245, 240)), ear=np.array((40, 40, 40)), snout=np.array((250, 250, 248)), hpitch=-0.1, hyaw=look, wag=0.6)
        dal_spots(fr, root, Hm); helmet(fr, Hm)
    p = lt / (SC['fire'][1] - SC['fire'][0])
    cam = dict(pos=(-2.0 + 3.0 * p, 0.9, 3.8), tgt=(0.2, 0.9, -1.2), fov=52)
    return cam, pal2('noon')

def stop_env(tm):
    w = weather(tm)
    if w == 'clear': return pal2('eve'), 0.0
    if w == 'rain': return pal2('rain'), 0.0
    return pal2('snow'), ease((tm - T_SNOW) / 1.2)

def sc_stop(fr, tm, lt, f):
    env, snow = stop_env(tm)
    street(fr, tm, snow=snow, lit=weather(tm) == 'snow')
    busstop(fr, snow)
    shadow(fr, 0.4, 0.95, 0.28, 0.33, snowcol(SIDEWALK, snow))
    breathe = 1 + 0.012 * math.sin(tm * 1.4)
    dog(fr, C(T(0.4, 0, 1.0), Ry(math.pi), S(1, breathe, 1)), tm, sit=True, mo=mo('B', f), hpitch=0.15 - 0.05 * math.sin(tm * 0.7), sad=1.0, wag=0.05, **BISCUIT)
    p = lt / (SC['stop'][1] - SC['stop'][0])
    cam = dict(pos=tuple(lerp((-3.0, 1.3, -3.2), (0.0, 0.85, -0.9), ease(p))), tgt=tuple(lerp((0.3, 1.0, 1.2), (0.4, 0.95, 1.0), ease(p))), fov=lerp(50, 44, p))
    return cam, env

KID = dict(shirt=(230, 110, 150), pants=(70, 60, 100), hair=(120, 70, 35))
K0 = np.array((2.2, 0, -1.05)); K1 = np.array((0.2, 0, -0.05)); KD = np.linalg.norm(K1 - K0); KDUR = KD / 0.8
def kid_state(tm):
    kt = tm - T_KID
    u = min(1, max(0, kt / KDUR)); e = ease(u)
    pos = K0 + (K1 - K0) * e
    spd = KD * 6 * u * (1 - u) / KDUR
    wyaw = math.atan2(*(K1 - K0)[[0, 2]]); fyaw = math.atan2(0.4 - K1[0], 1.0 - K1[2])
    yaw = wyaw + (fyaw - wyaw) * ease((kt - KDUR + 0.4) / 0.7)
    return kt, pos, yaw, min(1.0, spd / 0.8) * 0.8, ppl_phase(KD * e, 0.8, 0.66)

def sc_bus(fr, tm, lt, f):
    street(fr, tm, snow=1.0, lit=True)
    busstop(fr, 1.0)
    u = min(1, max(0, (tm - T_BUS0) / (T_BUSSTOP - T_BUS0)))
    leave = max(0, tm - (T_KID + KDUR + 0.6))
    bx = -24 + 22.6 * (1 - (1 - u) ** 2) + 1.6 * leave ** 2
    bus(fr, tm, bx)
    kt, kpos, kyaw, kwalk, kph = kid_state(tm)
    # Biscuit turns toward the girl, then springs up
    tyaw = math.atan2(kpos[0] - 0.4, kpos[2] - 1.0)
    if tyaw < 0: tyaw += 2 * math.pi
    byaw = math.pi + (tyaw - math.pi) * 0.7 * ease(kt / 1.0) if kt > 0 else math.pi
    hu = (tm - T_STAND) / 0.45
    hop = 0.16 * math.sin(math.pi * hu) if 0 < hu < 1 else 0
    wag = 0.05 + 0.5 * ease((tm - L[11]['end'] + 1.0) / 1.0) + 1.0 * ease(hu)
    shadow(fr, 0.4, 0.95, 0.3, 0.38, snowcol(SIDEWALK, 1), scale=1 - hop * 2)
    if hu < 0.5:
        dog(fr, C(T(0.4, hop, 1.0), Ry(byaw)), tm, sit=True, mo=mo('B', f), hpitch=-0.25 if kt > 0 else 0.1,
            sad=1 - 0.6 * ease((tm - L[11]['end']) / 1.0), wag=wag, **BISCUIT)
    else:
        dog(fr, C(T(0.4, hop, 1.0), Ry(byaw)), tm, sit=False, mo=mo('B', f), hpitch=-0.35, sad=0.15, wag=wag, **BISCUIT)
    if kt > 0:
        shadow(fr, kpos[0], kpos[2], 0.22, 0.17, snowcol(SIDEWALK, 1), yaw=kyaw)
        person(fr, C(T(*kpos), Ry(kyaw), S(0.66)), tm, walk=kwalk, phase=kph, reach=ease((tm - L[11]['start'] - 1.5) / 0.8) * 0.9, headdown=0.3, **KID)
    k = ease((tm - L[10]['start'] + 0.5) / 1.2)
    pos = lerp((3.7, 1.5, 3.9), (2.9, 1.05, 1.6), k)
    tgt = lerp((-1.2, 1.0, -1.6), (0.1, 0.75, 0.35), k)
    return dict(pos=tuple(pos), tgt=tuple(tgt), fov=lerp(52, 46, k)), pal2('snow')

def sc_end(fr, tm, lt, f):
    street(fr, tm, snow=1.0, lit=True)
    busstop(fr, 1.0)
    d = 0.8 * max(0, lt - 0.3); xk = 0.9 + d
    sw = snowcol(SIDEWALK, 1)
    shadow(fr, xk, 0.45, 0.3, 0.5, sw, yaw=math.pi / 2)
    dog(fr, C(T(xk, 0, 0.45), Ry(math.pi / 2)), tm, sit=False, run=0.35 if d > 0 else 0, wag=1.2, sad=0.1, phase=dog_phase(d), hpitch=-0.15, hyaw=-0.25, **BISCUIT)
    shadow(fr, xk, -0.05, 0.22, 0.17, sw, yaw=math.pi / 2)
    person(fr, C(T(xk, 0, -0.05), Ry(math.pi / 2), S(0.66)), tm, walk=0.6 if d > 0 else 0, phase=ppl_phase(d, 0.6, 0.66), reach2=0.35, headdown=0.15, **KID)
    hand = np.array((xk + 0.19, 0.58, 0.13)); collar = np.array((xk + 0.39, 0.7, 0.42))
    mid = (hand + collar) / 2 - np.array((0, 0.12, 0))
    rod(fr, hand, mid, 0.012, (200, 40, 50)); rod(fr, mid, collar, 0.012, (200, 40, 50))
    cam = dict(pos=(-3.2 + 0.4 * lt, 1.1 + 0.15 * lt, 0.9), tgt=(4 + d, 0.8, 0.0), fov=48)
    return cam, pal2('night')

FUN = dict(title=sc_title, mail=sc_mail, mayor=sc_mayor, fire=sc_fire, stop=sc_stop, bus=sc_bus, end=sc_end)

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

TAGS = {'M': ('MAIL CARRIER', (60, 110, 220)), 'Y': ('THE MAYOR', (200, 40, 60)), 'B': ('BISCUIT', (255, 140, 30)), 'K': ('HER GRANDDAUGHTER', (225, 90, 150))}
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
    if c['sp'] in TAGS:
        tag, tc = TAGS[c['sp']]; tw = font(38).getlength(tag) / 2 + 34
        d.rounded_rectangle((540 - tw, y0 - 125, 540 + tw, y0 - 70), 28, fill=tc)
        d.text((540, y0 - 97), tag, font=font(38), fill=(255, 255, 255), anchor='mm')
    for li, line in enumerate(lines):
        tw = sum(widths[k] for k in line) + sp * (len(line) - 1); x = 540 - tw / 2; y = y0 + li * 112
        for k in line:
            w, a, b = c['words'][k]
            act = a <= tm < b or (k == len(words) - 1 and tm >= b)
            col = ((255, 222, 0) if c['sp'] == 'N' else (120, 235, 255)) if act else (255, 255, 255)
            s2 = int(sz * (1.08 * pop if act else 1))
            d.text((x + widths[k] / 2, y), words[k], font=font(s2), fill=col, stroke_width=10, stroke_fill=(0, 0, 0), anchor='mm')
            x += widths[k] + sp

CARDS = {'stop': '5:00 PM'}
def card(img, txt, age):
    d = ImageDraw.Draw(img); p = ease(age / 0.3); y = 250 - (1 - p) * 140; w = 310
    d.rounded_rectangle((540 - w / 2, y - 48, 540 + w / 2, y + 48), 48, fill=(20, 20, 30), outline=(255, 255, 255), width=5)
    d.text((540, y), txt, font=font(56), fill=(255, 255, 255), anchor='mm')

def big(d, y, txt, sz, col=(255, 255, 255)):
    d.text((540, y), txt, font=font(sz), fill=col, stroke_width=12, stroke_fill=(0, 0, 0), anchor='mm')

RAIN = [(random.Random(i).uniform(0, W), random.Random(i + 999).uniform(0, H), random.Random(i + 5).uniform(0.7, 1.3)) for i in range(220)]
def precip(img, tm):
    w = weather(tm)
    if w == 'clear' or (tm < SC['stop'][0]): return img
    d = ImageDraw.Draw(img)
    if w == 'rain':
        img = Image.blend(img, Image.new('RGB', (W, H), (60, 65, 80)), 0.15); d = ImageDraw.Draw(img)
        for x, y, s in RAIN:
            yy = (y + tm * 2600 * s) % H; xx = (x - tm * 400 * s) % W
            d.line((xx, yy, xx - 12 * s, yy + 70 * s), fill=(200, 210, 225), width=3)
    else:
        a = ease((tm - T_SNOW) / 0.8)
        for x, y, s in RAIN:
            yy = (y + tm * 160 * s) % H; xx = (x + 40 * math.sin(tm * 1.3 * s + y)) % W
            r = 4 + 6 * s * a
            d.ellipse((xx - r, yy - r, xx + r, yy + r), fill=(245, 248, 255))
    return img

XF = 0.7
def shot(s, tm, lt, f):
    fr = Frame()
    cam, env = FUN[s](fr, tm, lt, f)
    hh = 0.012 if s != 'title' else 0.0
    cam['pos'] = tuple(np.array(cam['pos']) + hh * np.array((math.sin(tm * 1.1), 0.8 * math.sin(tm * 1.6 + 1), 0.5 * math.sin(tm * 0.8 + 2))))
    cam['tgt'] = tuple(np.array(cam['tgt']) + 1.6 * hh * np.array((math.sin(tm * 0.7 + 2), math.sin(tm * 0.9), 0)))
    img = render(fr, cam, env, W, H, ss=2)
    return precip(img, tm)

def _grade():
    x = np.arange(256) / 255.0
    sc = np.clip(x - 0.055 * np.sin(2 * np.pi * x), 0, 1)
    r = np.clip(sc * 1.02 + 0.005, 0, 1); g = sc; b = np.clip(sc * 0.96 + 0.03 * (1 - sc), 0, 1)
    lut = np.concatenate([r, g, b]) * 255
    yy, xx = np.mgrid[0:H, 0:W]; dx = (xx - W / 2) / (W / 2); dy = (yy - H / 2) / (H / 2)
    rr = np.sqrt(dx ** 2 * 0.85 + dy ** 2 * 0.65)
    v = np.clip(1 - 0.45 * np.clip(rr - 0.5, 0, None) ** 1.5, 0.5, 1)
    return [int(c) for c in lut], Image.fromarray((np.dstack([v] * 3) * 255).astype(np.uint8))
LUT, VIG = _grade()

def frame(f):
    tm = f / FPS
    s = next((s for s in ORDER if SC[s][0] <= tm < SC[s][1]), 'end')
    lt = tm - SC[s][0]
    img = shot(s, tm, lt, f)
    if s in ('bus', 'end') and lt < XF:
        prev = ORDER[ORDER.index(s) - 1]
        img = Image.blend(shot(prev, tm, tm - SC[prev][0], f), img, ease(lt / XF))
    img = ImageChops.multiply(img.point(LUT), VIG)
    d = ImageDraw.Draw(img)
    if s == 'title':
        sc = 1 + 0.15 * max(0, 1 - lt / 0.25)
        big(d, 300, 'IN THIS TOWN...', int(108 * sc), (255, 222, 0))
    if s in CARDS: card(img, CARDS[s], lt)
    if s == 'end' and tm > L[13]['end'] + 0.2:
        a = tm - L[13]['end'] - 0.2; sc = 1 + 0.2 * max(0, 1 - a / 0.3)
        big(d, 290, 'ADOPT AN', int(104 * sc)); big(d, 410, 'OLD DOG.', int(132 * sc), (255, 222, 0))
    fo = (TOTAL - tm) / 1.0
    if fo < 1: img = Image.blend(Image.new('RGB', (W, H), (0, 0, 0)), img, max(0, fo))
    caption(img, tm)
    return img

def init():
    global MOUTH
    MOUTH = dict(np.load(f'{BASE}/mouth.npz'))
def frame_bytes(f): return frame(f).tobytes()

if __name__ == '__main__':
    print('total', round(TOTAL, 2), {k: [round(a, 2) for a in v] for k, v in SC.items()})
    if not (len(sys.argv) > 1 and sys.argv[1] == 'preview' and os.path.exists(f'{BASE}/mouth.npz') and 'audio' not in sys.argv):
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
