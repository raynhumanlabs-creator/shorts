import json, math, re, subprocess, sys, os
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
GAP = {0: 0.2, 1: 0.55, 2: 0.3, 3: 0.4, 4: 0.3, 5: 0.65, 6: 0.3, 7: 0.75, 8: 0.35, 9: 0.3, 10: 0.95}
t = 0.35
for m in meta:
    m['start'] = t; m['end'] = t + m['dur']; t = m['end'] + GAP.get(m['i'], 0.35)
TOTAL = t; NF = int(TOTAL * FPS)
L = {m['i']: m for m in meta}
ORDER = ['hook', 'gate', 'pass', 'leo', 'caught', 'next', 'end']
SC = {}
for s in ORDER:
    ls = [m for m in meta if m['scene'] == s]; SC[s] = [ls[0]['start'], ls[-1]['end']]
for a, b in zip(ORDER, ORDER[1:]):
    cut = SC[b][0] - 0.2; SC[a][1] = cut; SC[b][0] = cut
SC['hook'][0] = 0; SC['end'][1] = TOTAL
def scene_at(tm): return next((s for s in ORDER if SC[s][0] <= tm < SC[s][1]), 'end')

T_CROUCH = L[4]['start'] + 1.0            # Leo arrives and crouches
T_SHH = L[5]['start'] - 0.1
T_OFFER = L[5]['start'] + 1.15             # sandwich comes out ("don't tell anyone")
T_BITE = L[5]['end'] + 0.05
T_PRIN = L[6]['start'] + 0.1               # principal steps in
T_LEO_TURN = L[6]['start'] + 0.75
T_SUB_LEO = L[5]['start'] - 0.2            # cut to two-shot
T_SUB_CAUGHT = L[7]['start'] - 0.2         # cut to principal close-up
T_BOARD2 = L[9]['start'] - 0.2             # cut back into the classroom (scene 'end')
T_BARK = L[10]['end'] + 0.12
TAPS = []
w1 = L[1]
for k, frac in enumerate((0.02, 0.27, 0.5, 0.78)):
    TAPS.append(w1['start'] + frac * w1['dur'])

# ================= helpers =================
SHM = _cyl(16)
def shadow(fr, x, z, rx, rz, gcol, y=0.006, yaw=0.0, k=1.0):
    g = np.array(gcol, float)
    fr.mesh(SHM, C(T(x, y, z), Ry(yaw), S(rx * 1.3, 0.002, rz * 1.3)), g * (1 - 0.18 * k), layer=2, jit=0, cull=False)
    fr.mesh(SHM, C(T(x, y + 0.002, z), Ry(yaw), S(rx, 0.002, rz)), g * (1 - 0.38 * k), layer=3, jit=0, cull=False)

_cache2 = {}
def cache(k, fn):
    if k not in _cache2: _cache2[k] = fn()
    return _cache2[k]

def quads(R, col, jitter=0.0, seed=0):
    """R: (n,4) x0,y0,x1,y1 in a plane (z=0, facing -z). returns tris (2n,3,3), colors"""
    R = np.asarray(R, float); n = len(R)
    a = np.stack([R[:, 0], R[:, 1], np.zeros(n)], 1); b = np.stack([R[:, 2], R[:, 1], np.zeros(n)], 1)
    c = np.stack([R[:, 2], R[:, 3], np.zeros(n)], 1); d = np.stack([R[:, 0], R[:, 3], np.zeros(n)], 1)
    Tr = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    rs = np.random.RandomState(seed)
    if np.ndim(col) == 1: col = np.repeat(np.array(col, float)[None], n, 0)
    col = np.asarray(col, float) * (1 + rs.uniform(-jitter, jitter, (n, 1)))
    return Tr, np.concatenate([col, col])

def place(fr, Tr, Cl, M, layer=4, bias=0.0):
    V = Tr.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    fr.tris(V.reshape(-1, 3, 3), Cl, layer=layer, bias=bias)

# ---------- text → solid rectangles (chalk / painted letters) ----------
FB = '/usr/share/fonts/opentype/inter/Inter-Black.otf'
if not os.path.exists(FB): FB = '/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf'
_fc = {}
def font(sz):
    if sz not in _fc: _fc[sz] = ImageFont.truetype(FB, sz)
    return _fc[sz]

def text_rects(items, pxm=240, gap=0.42):
    """items: (text, cap height m, color, max width m). returns (rects (n,4), colors (n,3)), centred on 0,0"""
    blocks = []
    for txt, h, col, mw in items:
        fs = int(h * pxm / 0.73)
        while font(fs).getlength(txt) / pxm > mw: fs -= 2
        f = font(fs); bb = f.getbbox(txt)
        im = Image.new('L', (bb[2] - bb[0] + 4, bb[3] - bb[1] + 4), 0)
        ImageDraw.Draw(im).text((2 - bb[0], 2 - bb[1]), txt, font=f, fill=255)
        if txt == '<paw>': im = paw_img(int(h * pxm))
        blocks.append((np.array(im) > 110, col))
    tot = sum(b.shape[0] for b, _ in blocks) / pxm + gap * sum(it[1] for it in items[1:])
    y = tot / 2; R = []; CL = []
    for (b, col), it in zip(blocks, items):
        hh, ww = b.shape; open_ = {}
        for r in range(hh + 1):
            runs = set()
            if r < hh:
                row = np.concatenate([[False], b[r], [False]]); d = np.diff(row.astype(int))
                runs = set(zip(np.where(d == 1)[0], np.where(d == -1)[0]))
            for k in list(open_):
                if k not in runs:
                    r0 = open_.pop(k); x0, x1 = k
                    R.append(((x0 - ww / 2) / pxm, y - r / pxm, (x1 - ww / 2) / pxm, y - r0 / pxm)); CL.append(col)
            for k in runs:
                if k not in open_: open_[k] = r
        y -= hh / pxm + gap * it[1]
    return np.array(R), np.array(CL, float)

def paw_img(sz):
    im = Image.new('L', (sz, sz), 0); d = ImageDraw.Draw(im)
    d.ellipse((sz * 0.25, sz * 0.45, sz * 0.75, sz * 0.92), fill=255)
    for cx, cy in ((0.17, 0.42), (0.38, 0.2), (0.62, 0.2), (0.83, 0.42)):
        d.ellipse((sz * (cx - 0.1), sz * (cy - 0.12), sz * (cx + 0.1), sz * (cy + 0.12)), fill=255)
    return im

YEL = (250, 222, 80); CHALK = (240, 242, 236)
OLD_RULE = [('RULE #1', 0.25, YEL, 1.5), ('NEVER FEED', 0.2, CHALK, 1.55), ('THE STRAY', 0.2, CHALK, 1.55), ('DOG', 0.2, CHALK, 1.55)]
NEW_RULE = [('RULE #1', 0.25, YEL, 1.5), ('THE DOG', 0.2, CHALK, 1.55), ('EATS FIRST', 0.2, CHALK, 1.55), ('<paw>', 0.2, YEL, 1.0)]
def board_text(which):
    def mk():
        R, CL = text_rects(OLD_RULE if which == 'old' else NEW_RULE)
        return quads(R, CL, 0.06, 3)
    return cache('bt' + which, mk)

# ================= classroom =================
BOARD_C = np.array((0.0, 1.78, 0.0))
def classroom(fr, tm, rule='old', light=1.0):
    def floor():
        xs = np.linspace(-4, 4, 33); zs = np.linspace(-6, 0, 25)
        def cf(c):
            k = np.floor((c[:, 0] + 4) / 0.25).astype(int)
            return np.array((168, 120, 80))[None] * (1 + 0.07 * np.sin(k * 2.7)[:, None] + np.random.RandomState(4).uniform(-0.03, 0.03, (len(c), 1)))
        return grid(xs, zs, np.zeros((len(zs), len(xs))), cf)
    tr, cl = cache('cfloor', floor); fr.tris(tr, cl, 0)
    for k in range(8):   # wall split in strips (long thin meshes mis-sort)
        x0 = -4 + k
        fr.mesh(BOX, C(T(x0 + 0.5, 2.05, 0.05), S(1.0, 2.3, 0.1)), (236, 226, 196), layer=0, jit=0.01)
        fr.mesh(BOX, C(T(x0 + 0.5, 0.45, 0.03), S(1.0, 0.9, 0.1)), (150, 104, 70), layer=0, jit=0.02)
        fr.mesh(BOX, C(T(x0 + 0.5, 0.92, -0.01), S(1.0, 0.06, 0.06)), (120, 82, 55), jit=0.02)
        fr.mesh(BOX, C(T(x0 + 0.5, 0.05, -0.03), S(1.0, 0.1, 0.04)), (110, 76, 50), jit=0.02)
    # chalkboard
    B = C(T(*BOARD_C))
    fr.mesh(BOX, C(B, T(0, 0, -0.03), S(2.36, 1.86, 0.06)), (130, 86, 50), jit=0.03)
    fr.mesh(BOX, C(B, T(0, 0, -0.065), S(2.16, 1.66, 0.02)), (44, 92, 64), jit=0.015, bias=0.01)
    for x, y, w, h in ((-0.6, 0.45, 0.7, 0.25), (0.55, -0.5, 0.8, 0.3), (0.7, 0.55, 0.4, 0.18)):
        fr.mesh(BOX, C(B, T(x, y, -0.077), S(w, h, 0.004)), (58, 104, 76), jit=0, bias=0.02)
    fr.mesh(BOX, C(B, T(0, -0.95, -0.09), S(2.2, 0.05, 0.16)), (130, 86, 50), jit=0.03)
    for x, c in ((-0.5, (245, 245, 240)), (-0.38, (250, 220, 90)), (0.6, (245, 245, 240))):
        fr.mesh(BOX, C(B, T(x, -0.91, -0.12), S(0.09, 0.025, 0.025)), c, jit=0)
    fr.mesh(BOX, C(B, T(0.25, -0.905, -0.12), S(0.16, 0.04, 0.07)), (70, 70, 80), jit=0)
    tr, cl = board_text(rule)
    place(fr, tr, cl, C(B, T(0, 0.02, -0.08)), bias=0.3)
    # alphabet strip above the board
    cols = [(230, 90, 80), (250, 190, 60), (90, 180, 110), (80, 150, 220), (170, 110, 200)]
    for k in range(9):
        fr.mesh(BOX, C(T(-1.6 + k * 0.4, 2.95, -0.01), S(0.32, 0.32, 0.02)), cols[k % 5], jit=0.04)
        fr.mesh(BOX, C(T(-1.6 + k * 0.4, 2.95, -0.025), S(0.14, 0.16, 0.01)), (250, 248, 240), jit=0, bias=0.01)
    # window on the right (rain outside), clock on the left
    for x0, x1, y0, y1 in ((1.6, 2.7, 2.55, 2.62), (1.6, 2.7, 1.15, 1.22), (1.6, 1.67, 1.15, 2.62), (2.63, 2.7, 1.15, 2.62), (2.12, 2.18, 1.15, 2.62)):
        fr.mesh(BOX, C(T((x0 + x1) / 2, (y0 + y1) / 2, -0.03), S(x1 - x0, y1 - y0, 0.06)), (245, 245, 240), jit=0)
    fr.mesh(BOX, C(T(2.15, 1.885, -0.005), S(1.06, 1.4, 0.01)), lerp((120, 140, 160), (170, 210, 240), light), jit=0.02, bias=0.005)
    fr.mesh(SHM, C(T(-1.75, 2.35, -0.02), Rx(math.pi / 2), S(0.22, 0.04, 0.22)), (40, 40, 45), jit=0)
    fr.mesh(SHM, C(T(-1.75, 2.35, -0.045), Rx(math.pi / 2), S(0.19, 0.01, 0.19)), (250, 250, 245), jit=0, bias=0.01)
    for a, ln in ((tm * 0.3 + 2.0, 0.1), (tm * 3.6, 0.15)):
        fr.mesh(BOX, C(T(-1.75, 2.35, -0.06), Rz(-a), T(0, ln / 2, 0), S(0.015, ln, 0.005)), (30, 30, 35), jit=0, bias=0.02)
    # teacher's desk front-left, a student desk on the right
    fr.mesh(BOX, C(T(-1.7, 0.74, -1.3), S(1.3, 0.06, 0.7)), (150, 100, 62), jit=0.02)
    fr.mesh(BOX, C(T(-1.7, 0.38, -1.3), S(1.2, 0.7, 0.6)), (130, 86, 54), jit=0.02)
    fr.mesh(ICO1, C(T(-1.35, 0.84, -1.35), S(0.065)), (220, 40, 40))
    fr.mesh(BOX, C(T(-1.35, 0.92, -1.35), S(0.012, 0.05, 0.012)), (90, 60, 30), jit=0)
    for k, c in enumerate(((60, 90, 170), (200, 70, 60), (70, 140, 90))):
        fr.mesh(BOX, C(T(-1.95, 0.8 + 0.045 * k, -1.25), Ry(0.2 * k), S(0.32, 0.045, 0.24)), c, jit=0.03)

def env_class():
    return dict(sky=[(0, (200, 200, 200)), (1, (200, 200, 200))], bg=(80, 70, 60), fog=(230, 220, 200), dens=0.0, light=(-0.35, 0.75, -0.6),
                lcol=(1.0, 0.97, 0.92), amb=0.6, dif=0.45, skyamb=(0.02, 0.02, 0.03))

PRIN = dict(shirt=(84, 88, 98), pants=(66, 68, 78), skin=SKINS[0], hair=(205, 205, 210), hstyle='gray', tie=(170, 30, 40), glasses=(25, 25, 28), sleeve=False)
LEO = dict(shirt=(250, 200, 40), pants=(52, 74, 150), skin=SKINS[1], hair=(40, 28, 22), hstyle='short', hood=(250, 200, 40), scale=0.74, backpack=(220, 70, 60), seed=1.0)

# ================= exterior: the school in the rain =================
FENCE_Z = 1.0; FACADE_Z = 7.5
OPEN = [(-0.9, 0.0, 0.9, 2.4), (-2.0, 2.7, 2.0, 3.4)]
WIN = [(x - 0.65, 0.9, x + 0.65, 2.2) for x in (-7, -5, -3, 3, 5, 7)] + [(x - 0.65, 3.8, x + 0.65, 5.0) for x in (-7, -5, -3, -1, 1, 3, 5, 7)]

def bricks():
    R = []; rs = np.random.RandomState(9); bw, bh, g = 0.5, 0.18, 0.025
    for r in range(int(5.6 / bh)):
        y0 = r * bh; off = (r % 2) * bw / 2
        for k in range(-20, 20):
            x0 = -9 + k * bw + off + (bw * 18 if k < 0 else 0)
            if x0 < -9 or x0 + bw > 9: continue
            cx, cy = x0 + bw / 2, y0 + bh / 2
            if any(a - 0.1 < cx < c + 0.1 and b - 0.05 < cy < d + 0.05 for a, b, c, d in OPEN + WIN): continue
            R.append((x0 + g, y0 + g, x0 + bw - g, y0 + bh - g))
    R = np.array(R)
    base = np.array((168, 72, 58))
    cols = base[None] * (1 + rs.uniform(-0.12, 0.1, (len(R), 1))) * np.array((1, 0.97, 0.95))[None]
    dark = rs.rand(len(R)) < 0.12; cols[dark] *= 0.78
    return quads(R, cols, 0.0)

def sign_text():
    R, CL = text_rects([('PINE ST SCHOOL', 0.32, (245, 245, 235), 3.6)], pxm=150)
    return quads(R, CL)

def exterior(fr, tm, wet=1.0):
    W_ = wet
    # ground: road, curb, sidewalk, schoolyard
    def ground():
        out = []
        xs = np.linspace(-14, 14, 15)
        for z0, z1, col, n in ((-14, -2.4, (72, 74, 80), 8), (-2.0, FENCE_Z, (182, 182, 178), 6), (FENCE_Z, FACADE_Z, (110, 110, 112), 6)):
            zs = np.linspace(z0, z1, n)
            out.append(grid(xs, zs, np.zeros((n, len(xs))), lambda c, col=col: np.array(col)[None] * (1 + np.random.RandomState(5).uniform(-0.04, 0.04, (len(c), 1)))))
        return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
    tr, cl = cache('xground', ground)
    k = 1 - 0.32 * W_
    fr.tris(tr, cl * k, 0)
    for x in range(-14, 14, 2):
        fr.mesh(BOX, C(T(x + 1, 0.06, -2.2), S(2.0, 0.12, 0.4)), np.array((196, 196, 192)) * k, layer=0, jit=0.02)
        fr.mesh(BOX, C(T(x + 1, 0.003, -0.5), S(0.03, 0.004, 3.0)), np.array((150, 150, 148)) * k, layer=1, jit=0)
        fr.mesh(BOX, C(T(x + 1, 0.004, -7.0), S(1.0, 0.004, 0.12)), np.array((235, 230, 210)) * k, layer=1, jit=0)
    for x0, z0 in ((-4.2, 4.0), (3.8, 3.6), (-6.5, 2.4)):
        fr.mesh(BOX, C(T(x0, 0.002, z0), S(2.4, 0.004, 1.8)), np.array((96, 150, 70)) * k, layer=1, jit=0.03)
    if W_ > 0.2:
        for x, z, rx, rz in ((-2.3, -1.2, 0.7, 0.35), (2.6, -0.9, 0.5, 0.25), (-0.4, -1.6, 0.35, 0.18), (4.5, -1.5, 0.8, 0.3)):
            fr.mesh(SHM, C(T(x, 0.004, z), S(rx, 0.002, rz)), (120, 130, 145), layer=1, jit=0, cull=False)
            fr.mesh(SHM, C(T(x + 0.05, 0.005, z + 0.02), S(rx * 0.7, 0.002, rz * 0.6)), (150, 160, 175), layer=1, jit=0, cull=False)
    # facade
    Fm = C(T(0, 0, FACADE_Z))
    for x in range(-9, 9, 2):
        fr.mesh(BOX, C(Fm, T(x + 1, 2.8, 0.1), S(2.0, 5.6, 0.2)), np.array((206, 196, 186)) * k, layer=0, jit=0.01)
    tr, cl = cache('bricks', bricks)
    place(fr, tr, cl * k, C(Fm, T(0, 0, -0.005)), layer=1)
    for x in range(-9, 9, 2):
        fr.mesh(BOX, C(Fm, T(x + 1, 5.68, -0.05), S(2.0, 0.2, 0.3)), np.array((225, 220, 205)) * k, jit=0.01)
    for a, b, c, d in WIN:
        fr.mesh(BOX, C(Fm, T((a + c) / 2, (b + d) / 2, -0.02), S(c - a + 0.12, d - b + 0.12, 0.06)), np.array((240, 240, 236)) * k, jit=0)
        fr.mesh(BOX, C(Fm, T((a + c) / 2, (b + d) / 2, -0.04), S(c - a, d - b, 0.02)), np.array((110, 140, 170)) * k, jit=0.04, bias=0.01)
        fr.mesh(BOX, C(Fm, T((a + c) / 2, (b + d) / 2, -0.055), S(0.05, d - b, 0.02)), np.array((240, 240, 236)) * k, jit=0, bias=0.02)
        fr.mesh(BOX, C(Fm, T((a + c) / 2, b - 0.1, -0.09), S(c - a + 0.25, 0.08, 0.16)), np.array((225, 220, 205)) * k, jit=0)
    for sx in (-1, 1):
        fr.mesh(BOX, C(Fm, T(sx * 0.45, 1.2, -0.03), S(0.86, 2.4, 0.06)), np.array((60, 110, 150)) * k, jit=0.02)
        fr.mesh(BOX, C(Fm, T(sx * 0.45, 1.65, -0.07), S(0.5, 0.9, 0.02)), np.array((170, 200, 220)) * k, jit=0.02, bias=0.01)
        fr.mesh(BOX, C(Fm, T(sx * 0.12, 1.1, -0.1), S(0.05, 0.3, 0.05)), (200, 200, 205), jit=0)
    fr.mesh(BOX, C(Fm, T(0, 2.48, -0.06), S(2.0, 0.16, 0.2)), np.array((240, 240, 236)) * k, jit=0)
    fr.mesh(BOX, C(Fm, T(0, 3.05, -0.05), S(4.0, 0.7, 0.1)), (38, 92, 70), jit=0.02, layer=1)
    tr, cl = cache('sign', sign_text)
    place(fr, tr, cl, C(Fm, T(0, 3.05, -0.105)), layer=2)
    for x in range(-2, 2):
        fr.mesh(BOX, C(Fm, T(x + 0.5, 0.12, -0.6), S(1.0, 0.24, 1.2)), np.array((200, 198, 192)) * k, jit=0.02)
    # yard trees (blocky)
    for x, z, s in ((-5.0, 4.6, 1.0), (5.3, 4.4, 1.1), (-8.5, 3.5, 1.2)):
        fr.mesh(BOX, C(T(x, 0.9 * s, z), S(0.3 * s, 1.8 * s, 0.3 * s)), (110, 78, 50), jit=0.03)
        for dx, dy, dz, w in ((0, 2.2, 0, 1.4), (-0.4, 1.8, 0.2, 0.9), (0.45, 1.9, -0.2, 0.9), (0.1, 2.75, 0.1, 0.9)):
            fr.mesh(BOX, C(T(x + dx * s, dy * s, z + dz * s), Ry(0.3 * dx), S(w * s)), np.array((70, 140, 70)) * (1 - 0.15 * W_), jit=0.06)
    # fence with a gate opening between brick pillars
    def fence():
        fl = Frame()
        for x0, x1 in ((-14, -1.15), (1.15, 14)):
            n = int((x1 - x0) / 0.24)
            for i in range(n + 1):
                x = x0 + i * (x1 - x0) / n
                fl.mesh(BOX, C(T(x, 0.62, FENCE_Z), S(0.035, 1.24, 0.035)), (34, 36, 40), jit=0)
                fl.mesh(CONE5, C(T(x, 1.24, FENCE_Z), S(0.035, 0.08, 0.035)), (34, 36, 40), jit=0)
            for y in (0.15, 1.08):
                for k_ in range(int((x1 - x0) / 1.0)):
                    fl.mesh(BOX, C(T(x0 + k_ + 0.5, y, FENCE_Z), S(1.0, 0.05, 0.05)), (34, 36, 40), jit=0)
        Tr = np.concatenate(fl.T[4]); Cl = np.concatenate(fl.C[4])
        return Tr, Cl
    tr, cl = cache('fence', fence); fr.tris(tr, cl, 4, cull=False)
    for sx in (-1, 1):
        fr.mesh(BOX, C(T(sx * 0.95, 0.8, FENCE_Z), S(0.42, 1.6, 0.42)), np.array((168, 72, 58)) * k, jit=0.04)
        for y in np.arange(0.18, 1.6, 0.18):
            fr.mesh(BOX, C(T(sx * 0.95, y, FENCE_Z - 0.212), S(0.43, 0.022, 0.005)), np.array((200, 190, 180)) * k, jit=0, bias=0.01)
        fr.mesh(BOX, C(T(sx * 0.95, 1.65, FENCE_Z), S(0.52, 0.1, 0.52)), np.array((215, 210, 200)) * k, jit=0.02)
        g = C(T(sx * 0.73, 0, FENCE_Z), Ry(-sx * 1.4))
        for i in range(6):
            fr.mesh(BOX, C(g, T(sx * (0.05 + i * 0.13), 0.6, 0), S(0.03, 1.15, 0.03)), (34, 36, 40), jit=0)
        fr.mesh(BOX, C(g, T(sx * 0.37, 1.1, 0), S(0.72, 0.05, 0.04)), (34, 36, 40), jit=0)
        fr.mesh(BOX, C(g, T(sx * 0.37, 0.18, 0), S(0.72, 0.05, 0.04)), (34, 36, 40), jit=0)
    # street lamp
    fr.mesh(BOX, C(T(3.4, 1.6, -1.75), S(0.1, 3.2, 0.1)), (40, 44, 50), jit=0)
    fr.mesh(BOX, C(T(3.4, 3.25, -1.75), S(0.34, 0.2, 0.34)), (40, 44, 50), jit=0)
    fr.mesh(BOX, C(T(3.4, 3.12, -1.75), S(0.24, 0.08, 0.24)), (255, 230, 170) if W_ > 0.5 else (230, 230, 220), jit=0, emit=W_ > 0.5)

def env_ext(wet):
    rain = dict(sky=[(0, (118, 126, 140)), (1, (178, 184, 194))], fog=(160, 166, 178), dens=0.035, light=(0.3, 0.8, -0.45),
                lcol=(0.93, 0.95, 1.0), amb=0.62, dif=0.35, skyamb=(0.02, 0.025, 0.04))
    sun = dict(sky=[(0, (90, 160, 235)), (1, (215, 232, 248))], fog=(210, 225, 240), dens=0.018, light=(0.45, 0.75, -0.5),
               lcol=(1.0, 0.95, 0.85), amb=0.55, dif=0.55, skyamb=(0.04, 0.04, 0.05))
    return rain if wet > 0.5 else sun

KIDS = [dict(shirt=(70, 160, 110), stripes=(245, 245, 240), pants=(40, 50, 90), skin=SKINS[3], hair=(200, 90, 40), hstyle='long', scale=0.74, seed=3.0, umb=(150, 80, 200)),
        dict(shirt=(60, 110, 200), pants=(50, 50, 60), skin=SKINS[2], hair=(25, 20, 18), hstyle='short', scale=0.76, seed=4.0, umb=(60, 170, 90)),
        dict(shirt=(230, 120, 60), pants=(60, 70, 110), skin=SKINS[0], hair=(120, 80, 40), hstyle='side', scale=0.7, seed=5.0, umb=(240, 140, 40))]

DOGP = np.array((1.45, 0, 0.45))
GROUND = (125, 125, 122)
def kid_walker(fr, tm, kd, x0, speed, z, start, yaw_look=0.0, brow=0.0):
    x = x0 + speed * (tm - start)
    kw = {k: v for k, v in kd.items() if k != 'umb'}
    shadow(fr, x, z, 0.32 * kd['scale'], 0.22 * kd['scale'], GROUND)
    hands = blocky(fr, C(T(x, 0, z), Ry(math.pi / 2 * np.sign(speed))), tm, walk=1.0, phase=x * math.pi / 0.42, armL=(1.25, 0.15), hyaw=yaw_look, brow=brow, mouth=0.1, **kw)
    umbrella(fr, C(hands['L'], Rx(1.25), T(0, -0.05, 0)), kd['umb'])
    return x

def dog_at_gate(fr, tm, look=0.0, sad=1.0, wet=1.0, jaw=0.0, hpitch=0.15, wag=0.0, happy=0.0, ears=0.0):
    shadow(fr, DOGP[0], DOGP[2], 0.26, 0.4, GROUND)
    return bdog(fr, C(T(*DOGP), Ry(math.pi)), tm, sit=1.0, sad=sad, wet=wet, hyaw=look, hpitch=hpitch, jaw=jaw, wag=wag, happy=happy, ears=ears)

# ---------- Leo's path ----------
LEO_STOP = np.array((DOGP[0] - 0.02, 0, DOGP[2] - 0.82))
T_LEO0 = SC['leo'][0]
def leo_pos(tm):
    u = min(1, max(0, (tm - T_LEO0) / (T_CROUCH - 0.25 - T_LEO0)))
    return np.array((LEO_STOP[0] + 2.3 * (1 - u) ** 2, 0, LEO_STOP[2]))

def leo_state(tm):
    p = leo_pos(tm)
    walking = 1 - ease((tm - (T_CROUCH - 0.65)) / 0.4)
    turn = ease((tm - (T_CROUCH - 0.45)) / 0.4)
    yaw = -math.pi / 2 * (1 - turn) - 0.45 * turn                     # walking toward -x, then turn to face the dog (+z)
    crouch = ease((tm - T_CROUCH + 0.15) / 0.45)
    return p, yaw, walking, crouch

# ================= scenes =================
MOUTH = {}
def mo(sp, f): a = MOUTH.get(sp); return 0.0 if a is None else float(a[min(f, len(a) - 1)])

WORDS_Y = [(-0.05, 1.98), (-0.35, 1.72), (0.3, 1.72), (0.0, 1.44)]
def pointer_target(tm):
    pts = [np.array((-0.6, 1.62, -0.12))] + [np.array((x, y, -0.1)) for x, y in WORDS_Y]
    times = [0.0] + TAPS
    k = max(i for i, tt in enumerate(times) if tm >= tt - 0.18) if tm >= times[0] else 0
    if k == 0: a, b, u = pts[0], pts[1], ease((tm - (times[1] - 0.5)) / 0.32)
    else: a, b, u = pts[k], pts[min(k + 1, len(pts) - 1)], ease((tm - (times[min(k + 1, len(times) - 1)] - 0.3)) / 0.22)
    p = a + (b - a) * u
    tap = sum(max(0, 1 - abs(tm - ta) / 0.08) for ta in TAPS)
    return p + np.array((0, 0, -0.06 * (1 - tap)))

def stick(fr, p0, p1, r, col, n=4):
    p0 = np.array(p0, float); p1 = np.array(p1, float); d = p1 - p0; ln = np.linalg.norm(d); d /= ln
    yaw = math.atan2(d[0], d[2]); pit = math.asin(max(-1, min(1, d[1])))
    for i in range(n):
        c = p0 + d * ln * (i + 0.5) / n
        fr.mesh(BOX, C(T(*c), Ry(yaw), Rx(-pit), S(r * 2, r * 2, ln / n + 0.004)), np.array(col) * (1 - 0.15 * i / n), jit=0)

def sc_hook(fr, tm, lt, f, rule='old', dog=False):
    classroom(fr, tm, rule)
    if not dog:
        # the principal's hand and a wooden pointer come in from the bottom-left and tap each word
        tgt = pointer_target(tm)
        hand = np.array((-0.42, 1.18, -2.75)) + 0.02 * np.array((math.sin(tm * 1.7), math.sin(tm * 2.3), 0))
        d = tgt - hand; d /= np.linalg.norm(d)
        stick(fr, hand, tgt, 0.012, (120, 80, 45))
        yaw = math.atan2(d[0], d[2]); pit = math.asin(d[1])
        Hd = C(T(*hand), Ry(yaw), Rx(-pit))
        fr.mesh(BOX, C(Hd, T(0, 0, -0.06), S(0.12, 0.13, 0.13)), PRIN['skin'], jit=0.03)
        fr.mesh(BOX, C(Hd, T(0, -0.01, -0.3), S(0.13, 0.14, 0.36)), PRIN['shirt'], jit=0.03)
    p = min(1, tm / 6.0) if rule == 'old' else 1.0
    cam = dict(pos=(0.05, 1.62, -3.75 + 0.35 * p), tgt=(0.0, 1.45, 0.0), fov=48)
    return cam, env_class(), None

def sc_gate(fr, tm, lt, f):
    exterior(fr, tm, 1.0)
    kid_walker(fr, tm, KIDS[1], -7.5, 1.0, -0.9, SC['gate'][0], yaw_look=-0.3)
    dog_at_gate(fr, tm, look=-0.35 + 0.15 * math.sin(tm * 0.8), sad=1.0)
    p = lt / (SC['gate'][1] - SC['gate'][0])
    cam = dict(pos=(0.2 + 0.4 * p, 1.5 - 0.25 * p, -6.4 + 1.6 * ease(p)), tgt=(1.0, 0.9, 0.8), fov=50)
    return cam, env_ext(1), None

def sc_pass(fr, tm, lt, f):
    exterior(fr, tm, 1.0)
    st = SC['pass'][0]; xs = []
    for k, (kd, x0, z) in enumerate(((KIDS[0], -2.2, -0.75), (KIDS[2], -4.4, -1.25), (KIDS[1], -6.5, -0.6))):
        xs.append(kid_walker(fr, tm, kd, x0, 1.15, z, st))
    # dog follows the nearest kid with his eyes, hopeful, then droops
    near = min(xs, key=lambda x: abs(x - DOGP[0]))
    ang = math.atan2(near - DOGP[0], -1.4)
    look = max(-0.9, min(0.7, (ang - (math.pi - 0.3)) % (2 * math.pi) - math.pi)) if False else max(-0.8, min(0.8, -(near - DOGP[0]) * 0.35))
    dog_at_gate(fr, tm, look=look, sad=0.7, hpitch=0.05, ears=0.3 * math.sin(lt * 2) ** 2)
    cam = dict(pos=(-0.3, 0.85, -2.9), tgt=(1.15, 0.6, 0.2), fov=52)
    return cam, env_ext(1), (3.2, 2.0)

def sc_leo(fr, tm, lt, f):
    exterior(fr, tm, 1.0)
    p, yaw, walking, crouch = leo_state(tm)
    sub = tm >= T_SUB_LEO
    shh = ease((tm - T_SHH) / 0.25) * (1 - ease((tm - T_OFFER + 0.35) / 0.3))
    offer = ease((tm - T_OFFER) / 0.45)
    bite = ease((tm - T_BITE) / 0.25)
    shadow(fr, p[0], p[2], 0.24, 0.18, GROUND, yaw=yaw)
    m = mo('K', f)
    hands = blocky(fr, C(T(*p), Ry(yaw)), tm, walk=walking, phase=p[0] * math.pi / 0.42, crouch=crouch * 0.85, lean=0.25 * crouch,
                   armR=(2.75 * shh + 1.15 * offer * (1 - shh), 0.25 * shh), armL=(0.35 * crouch, 0.05), hpitch=0.2 * crouch,
                   brow=0.35 if not sub else 0.0, mouth=0.5, mo=m, look=(0, -0.6 * crouch), **LEO)
    if offer > 0.01:
        a_cur = 2.75 * shh + 1.15 * offer * (1 - shh)
        sandwich(fr, C(hands['R'], Rx(a_cur), T(0.12, -0.02, 0.06)), bite=0.0 if tm < T_BITE + 0.1 else 1.0)
    sniff = ease((tm - T_OFFER - 0.25) / 0.4)
    look_leo = 0.25 * ease((tm - T_CROUCH) / 0.4)
    happy = ease((tm - T_BITE - 0.2) / 0.5)
    jaw = 0.8 * max(0, math.sin(math.pi * min(1, max(0, (tm - T_BITE + 0.15) / 0.35)))) + 0.25 * happy * max(0, math.sin(tm * 9))
    dog_at_gate(fr, tm, look=0.05 * look_leo, sad=1.0 - 0.9 * max(sniff, happy) - 0.0, hpitch=0.25 + 0.15 * sniff, jaw=jaw,
                wag=1.2 * happy + 0.3 * sniff, happy=happy, ears=0.6 * sniff)
    if not sub:
        q = lt / (T_SUB_LEO - T_LEO0)
        cam = dict(pos=(0.9 - 0.2 * q, 1.1, -4.0 + 0.3 * q), tgt=(2.0, 0.6, 0.0), fov=50)
        return cam, env_ext(1), None
    q = (tm - T_SUB_LEO) / (SC['leo'][1] - T_SUB_LEO)
    cam = dict(pos=(-2.3 + 0.25 * q, 1.0, 0.75), tgt=(1.4, 0.55, 0.05), fov=38)
    return cam, env_ext(1), (2.4, 2.5)

PRIN_P = np.array((LEO_STOP[0] - 0.5, 0, LEO_STOP[2] - 1.05))
def sc_caught(fr, tm, lt, f):
    exterior(fr, tm, 1.0)
    p = LEO_STOP
    turn = ease((tm - T_LEO_TURN) / 0.6)
    shadow(fr, p[0], p[2], 0.24, 0.18, GROUND)
    blocky(fr, C(T(*p)), tm, crouch=0.85, lean=0.25 - 0.2 * turn, hyaw=-1.1 * turn, hpitch=0.2 - 0.35 * turn, armL=(0.3, 0.05), armR=(0.4, 0.05),
           brow=0.9 * turn, mouth=0.5 - 1.0 * turn, mo=0.45 * turn * (tm < T_SUB_CAUGHT), look=(-0.8 * turn, 0.5 * turn), **LEO)
    dog_at_gate(fr, tm, look=0.0 - 0.5 * turn, sad=0.3 + 0.4 * turn, hpitch=0.1 - 0.3 * turn, wag=1.0 * (1 - turn), happy=0.6 * (1 - turn), ears=0.4)
    u = min(1, max(0, (tm - T_PRIN + 0.5) / 1.0))
    pp = PRIN_P + np.array((-1.6 * (1 - u) ** 2, 0, 0))
    st2 = ease((tm - T_PRIN - 0.3) / 0.4)
    shadow(fr, pp[0], pp[2], 0.38, 0.24, GROUND)
    pm = mo('P', f)
    hands = blocky(fr, C(T(*pp), Ry(math.pi / 2 * (1 - st2) + 0.3 * st2)), tm, walk=1 - ease((tm - T_PRIN - 0.2) / 0.3), phase=pp[0] * math.pi / 0.55, armR=(1.3, -0.1), armL=(0.05, 0.05),
                   hpitch=0.3 if tm < T_SUB_CAUGHT else 0.22, brow=-0.9, mouth=-0.6, mo=pm, seed=6.0, **PRIN)
    umbrella(fr, C(hands['R'], Rx(1.3), T(0, -0.05, 0)), (30, 30, 34))
    if tm < T_SUB_CAUGHT:
        q = lt / (T_SUB_CAUGHT - SC['caught'][0])
        cam = dict(pos=(3.5, 0.75, 0.75), tgt=(1.1, 1.0 + 0.1 * q, -0.9), fov=50 - 4 * q)
        return cam, env_ext(1), None
    q = (tm - T_SUB_CAUGHT) / (SC['caught'][1] - T_SUB_CAUGHT)
    hp = pp + np.array((0, 1.55, 0))
    cam = dict(pos=(hp[0] - 0.75, 0.9, hp[2] + 2.0 - 0.15 * q), tgt=(hp[0] + 0.1, hp[1] - 0.3, hp[2]), fov=46)
    return cam, env_ext(1), None

def sc_next(fr, tm, lt, f):
    exterior(fr, tm, 0.0)
    st = SC['next'][0]
    u = min(1, lt / 1.6)
    x = DOGP[0] - 0.4 + 2.4 * (1 - u) ** 2
    walking = 1 - ease((lt - 1.25) / 0.35)
    stop = ease((lt - 1.5) / 0.4)
    look = math.sin(max(0, lt - 1.8) * 2.4) * 0.6
    shadow(fr, x, LEO_STOP[2], 0.24, 0.18, (200, 200, 195))
    blocky(fr, C(T(x, 0, LEO_STOP[2]), Ry(-math.pi / 2 + 1.35 * stop)), tm, walk=walking, phase=x * math.pi / 0.42,
           hyaw=look * stop, brow=0.5 + 0.4 * stop, mouth=-0.3, **{**LEO, 'hood': None, 'shirt': (220, 70, 60), 'stripes': (250, 250, 245)})
    q = lt / (SC['next'][1] - st)
    cam = dict(pos=(0.6 + 0.3 * q, 1.35, -4.6 + 0.5 * q), tgt=(1.2, 0.75, 0.6), fov=50)
    return cam, env_ext(0), None

def sc_end(fr, tm, lt, f):
    classroom(fr, tm, 'new', light=1.0)
    # Biscuit eats first, from a bowl under the rule; principal crouched beside him, Leo grinning
    bowl = np.array((0.42, 0, -1.05))
    fr.mesh(CYL8, C(T(*bowl), S(0.2, 0.08, 0.2)), (220, 50, 50))
    fr.mesh(CYL8, C(T(bowl[0], 0.08, bowl[2]), S(0.16, 0.004, 0.16)), (140, 90, 50), jit=0, bias=0.01)
    dp = np.array((-0.12, 0, -1.05))
    shadow(fr, dp[0], dp[2], 0.26, 0.4, (168, 120, 80), yaw=math.pi / 2)
    chew = max(0, math.sin(tm * 10)) if tm < T_BARK - 0.6 else 0.0
    look_up = ease((tm - L[10]['start'] - 0.3) / 0.4)
    bark = max(0, 1 - abs(tm - T_BARK - 0.08) / 0.12)
    bdog(fr, C(T(*dp), Ry(math.pi / 2)), tm, sit=0.0, hpitch=0.55 * (1 - look_up) - 0.25 * look_up, hyaw=0.9 * look_up, jaw=0.5 * chew * (1 - look_up) + 0.9 * bark, wag=1.4, happy=1.0,
         collar=(210, 40, 45), wet=0.0, ears=0.3 * look_up)
    pp = np.array((-1.2, 0, -0.45))
    shadow(fr, pp[0], pp[2], 0.38, 0.26, (168, 120, 80))
    blocky(fr, C(T(*pp), Ry(2.7)), tm, armR=(0.15, 0.05), armL=(0.15, 0.05), hpitch=0.3, hyaw=-0.3, mouth=0.9, brow=0.3, seed=6.0, **PRIN)
    lp = np.array((0.75, 0, -1.6))
    shadow(fr, lp[0], lp[2], 0.26, 0.2, (168, 120, 80))
    blocky(fr, C(T(*lp), Ry(-2.4)), tm, mouth=1.0, mo=mo('K', f), hpitch=0.2 - 0.25 * look_up, armL=(0.25 + 0.15 * math.sin(tm * 3), 0.1), armR=(0.1, 0.1),
           **{**LEO, 'hood': None, 'shirt': (220, 70, 60), 'stripes': (250, 250, 245)})
    # pull back from the rule to the scene, then glide back in to the opening framing (loop)
    q = lt / (SC['end'][1] - SC['end'][0])
    back = ease(q / 0.45) * (1 - ease((q - 0.78) / 0.22))
    p0 = np.array((0.05, 1.62, -3.75)); t0 = np.array((0.0, 1.45, 0.0))
    p1 = np.array((0.35, 1.3, -4.4)); t1 = np.array((0.1, 1.05, -0.6))
    cam = dict(pos=tuple(p0 + (p1 - p0) * back), tgt=tuple(t0 + (t1 - t0) * back), fov=48)
    return cam, env_class(), None

FUN = dict(hook=sc_hook, gate=sc_gate, pass_=sc_pass, leo=sc_leo, caught=sc_caught, next=sc_next, end=sc_end)
FUN['pass'] = sc_pass

# ================= audio =================
def build_audio():
    import music_rule as music
    MSR = music.SR
    N = int(TOTAL * SR) + SR
    trk = {sp: np.zeros(N) for sp in 'NKP'}; vo = np.zeros(int(TOTAL * MSR) + MSR)
    for m in meta:
        a, _ = sf.read(f"{BASE}/vo/{m['i']:02d}.wav"); s0 = int(m['start'] * SR)
        trk[m['sp']][s0:s0 + len(a)] += a
        n2 = int(round(len(a) * MSR / SR)); a2 = np.fft.irfft(np.fft.rfft(a), n2) * (n2 / len(a))
        i0 = int(m['start'] * MSR); vo[i0:i0 + n2] += a2[:len(vo) - i0]
    steps = []
    for tt in np.arange(SC['leo'][0], T_CROUCH - 0.25, 1 / FPS):
        ph = leo_pos(tt)[0] * math.pi / 0.42; ph2 = leo_pos(tt + 1 / FPS)[0] * math.pi / 0.42
        if math.floor(ph / math.pi) != math.floor(ph2 / math.pi): steps.append(tt)
    M = dict(rain=[(SC['gate'][0], SC['next'][0])], taps=TAPS, caught=T_PRIN, sub_caught=T_SUB_CAUGHT, morning=SC['next'][0], board2=T_BOARD2,
             leo=L[4]['start'], chomp=T_BITE + 0.05, bark=T_BARK, steps=steps,
             cuts=[SC[s][0] for s in ('gate', 'pass', 'leo', 'next', 'end')] + [T_SUB_LEO, T_SUB_CAUGHT])
    mus, sfx = music.make(TOTAL, M)
    n = mus.shape[1]; v = vo[:n]
    k = int(0.3 * MSR)
    act = np.convolve((np.abs(v) > 0.015).astype(float), np.ones(k) / k, 'same')
    duck_ = 1 - 0.55 * np.clip(act * 4, 0, 1)
    rms = lambda x: np.sqrt(np.mean(x[np.abs(x) > 1e-4] ** 2))
    mus *= 0.036 / rms(mus)
    mix = v[None] * 1.05 + mus * duck_ + sfx * (1 - 0.3 * np.clip(act * 4, 0, 1))
    mix *= 0.9 / np.percentile(np.abs(mix), 99.98)
    ax = np.abs(mix); mix = np.sign(mix) * np.where(ax < 0.8, ax, 0.8 + 0.18 * np.tanh((ax - 0.8) / 0.18))
    fi = int(0.02 * MSR); mix[:, :fi] *= np.linspace(0, 1, fi); mix[:, -fi:] *= np.linspace(1, 0, fi)
    print('rms voice/music/sfx', round(rms(v), 4), round(rms(mus * duck_), 4), round(rms(sfx), 4))
    sf.write(f'{BASE}/mix.wav', mix.T.astype(np.float32), MSR)
    spf = SR // FPS
    for sp in 'KP':
        mo_ = np.array([np.sqrt(np.mean(trk[sp][f * spf:(f + 1) * spf] ** 2)) for f in range(NF + 2)])
        np.save(f'{BASE}/mouth_{sp}.npy', np.convolve(np.clip(mo_ / 0.06, 0, 1), [0.25, 0.5, 0.25], 'same'))

# ================= 2D overlays =================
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

TAGS = {'K': ('LEO', (240, 170, 30)), 'P': ('THE PRINCIPAL', (90, 95, 110))}
def caption(img, tm, y_base=1360):
    c = next((c for c in caps if c['t0'] <= tm < c['end']), None)
    if not c: return
    d = ImageDraw.Draw(img); sz = 92; f = font(sz)
    words = [w[0].upper().replace('...', '…') for w in c['words']]
    sp = f.getlength(' ') * 1.3; widths = [f.getlength(w) * 1.09 for w in words]
    lines = [[]]; lw = 0
    for k, wv in enumerate(widths):
        if lines[-1] and lw + sp + wv > 920: lines.append([]); lw = 0
        lw += (sp if lines[-1] else 0) + wv; lines[-1].append(k)
    pop = 1 + 0.12 * max(0, 1 - (tm - c['t0']) / 0.12)
    y0 = y_base - (len(lines) - 1) * 56
    if c['sp'] in TAGS:
        tag, tc = TAGS[c['sp']]; tw = font(38).getlength(tag) / 2 + 34
        d.rounded_rectangle((540 - tw, y0 - 125, 540 + tw, y0 - 70), 28, fill=tc)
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
CARDS = {'next': 'NEXT MORNING'}

_rain = np.random.RandomState(21).rand(260, 4)
def rain(img, tm, amt=1.0):
    lay = Image.new('L', (W, H), 0); d = ImageDraw.Draw(lay)
    for x0, y0, sp, ln in _rain:
        y = (y0 * (H + 300) + tm * (1500 + 900 * sp)) % (H + 300) - 150
        x = (x0 * (W + 200) - 0.18 * y) % (W + 200) - 100
        l = 40 + 70 * ln
        d.line((x, y, x - 0.18 * l, y + l), fill=int((70 + 70 * sp) * amt), width=2 + int(sp > 0.7))
    return Image.composite(Image.new('RGB', (W, H), (225, 232, 245)), img, lay)

def _grade():
    x = np.arange(256) / 255.0
    sc = np.clip(x - 0.04 * np.sin(2 * np.pi * x), 0, 1)
    r = np.clip(sc * 1.01 + 0.005, 0, 1); g = sc; b = np.clip(sc * 0.97 + 0.03 * (1 - sc), 0, 1)
    lut = np.concatenate([r, g, b]) * 255
    yy, xx = np.mgrid[0:H, 0:W]; dx = (xx - W / 2) / (W / 2); dy = (yy - H / 2) / (H / 2)
    rr = np.sqrt(dx ** 2 * 0.85 + dy ** 2 * 0.65)
    v = np.clip(1 - 0.45 * np.clip(rr - 0.5, 0, None) ** 1.5, 0.5, 1)
    return [int(c) for c in lut], Image.fromarray((np.dstack([v] * 3) * 255).astype(np.uint8))
LUT, VIG = _grade()

def big(d, y, txt, sz, col=(255, 255, 255)):
    d.text((540, y), txt, font=font(sz), fill=col, stroke_width=13, stroke_fill=(0, 0, 0), anchor='mm')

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
    if SC['gate'][0] <= tm < SC['next'][0]: img = rain(img, tm)
    img = ImageChops.multiply(img.point(LUT), VIG)
    d = ImageDraw.Draw(img)
    if s in CARDS: card(img, CARDS[s], lt)
    caption(img, tm)
    return img

def init():
    for sp in 'KP':
        p = f'{BASE}/mouth_{sp}.npy'
        if os.path.exists(p): MOUTH[sp] = np.load(p)
def frame_bytes(f): return frame(f).tobytes()

if __name__ == '__main__':
    print('total', round(TOTAL, 2), {k: [round(a, 2) for a in v] for k, v in SC.items()})
    if not os.path.exists(f'{BASE}/mouth_K.npy') or 'audio' in sys.argv or (len(sys.argv) > 1 and sys.argv[1] != 'preview'):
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
