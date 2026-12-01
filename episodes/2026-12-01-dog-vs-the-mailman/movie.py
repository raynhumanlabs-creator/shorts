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


# ================= timeline =================
GAP = {0: 0.25, 1: 0.35, 2: 0.3, 3: 0.45, 4: 0.25, 5: 0.6, 6: 0.25, 7: 0.35, 8: 0.35, 9: 1.0}
t = 0.3
for m in meta:
    m['start'] = t; m['end'] = t + m['dur']; t = m['end'] + GAP.get(m['i'], 0.35)
TOTAL = t; NF = int(TOTAL * FPS)
L = {m['i']: m for m in meta}
ORDER = ['hook', 'bark', 'win', 'sick', 'knock', 'gift', 'end']
SC = {}
for s in ORDER:
    ls = [m for m in meta if m['scene'] == s]; SC[s] = [ls[0]['start'], ls[-1]['end']]
for a, b in zip(ORDER, ORDER[1:]):
    cut = SC[b][0] - 0.2; SC[a][1] = cut; SC[b][0] = cut
SC['hook'][0] = 0; SC['end'][1] = TOTAL
def scene_at(tm): return next((s for s in ORDER if SC[s][0] <= tm < SC[s][1]), 'end')

T_ARRIVE = 1.7                         # mailman reaches the mailbox
T_DROP = 2.3                           # letter goes in
T_FLEE = L[1]['end'] - 0.6             # mailman hurries off
T_SUB_WIN = L[3]['start'] - 0.2        # cut to the smug close-up
T_KNOCK = SC['knock'][0] + 1.25
T_OPEN = T_KNOCK + 0.75
T_SUB_KNOCK = L[7]['start'] - 0.2
T_GIFT = SC['gift'][0] + 0.35
T_TAKE = L[9]['start'] + 0.75          # Waffles takes the duck
BARKS = [0.55, 0.95, 1.55, 2.05, 2.75, 3.15]

# ================= sets =================
FZ = 6.0            # house front wall plane (faces -z)
FENCE_Z = 1.5
GATE = (1.2, 2.2)
DOOR = (1.2, 2.2)
FUR_W = dict(fur=(236, 232, 222), fur2=(212, 196, 170), patch=(160, 104, 62), earcol=(150, 96, 58), seed=2.5)
MAIL = dict(shirt=(150, 186, 226), pants=(42, 52, 92), skin=SKINS[1], hair=(35, 25, 20), hstyle='short', cap=(40, 56, 104), bag=(128, 88, 52), seed=7.0)
GRASS = (98, 168, 72)

def brick_wall(x0, x1, y1, holes, seed=9):
    R = []; rs = np.random.RandomState(seed); bw, bh, g = 0.42, 0.16, 0.022
    for r in range(int(y1 / bh)):
        y0 = r * bh; off = (r % 2) * bw / 2
        x = x0 - off
        while x < x1:
            a, b = max(x, x0), min(x + bw, x1)
            if b - a > 0.08:
                cx, cy = (a + b) / 2, y0 + bh / 2
                if not any(h[0] - 0.05 < cx < h[2] + 0.05 and h[1] - 0.04 < cy < h[3] + 0.04 for h in holes):
                    R.append((a + g, y0 + g, b - g, y0 + bh - g))
            x += bw
    R = np.array(R)
    cols = np.array((176, 84, 64))[None] * (1 + rs.uniform(-0.12, 0.1, (len(R), 1)))
    cols[rs.rand(len(R)) < 0.12] *= 0.8
    return quads(R, cols)

WINS = [(-3.3, 0.9, -1.7, 2.1), (-1.0, 0.9, 0.5, 2.1), (3.0, 0.9, 4.1, 2.1)]
def house(fr, tm, door=0.0):
    Fm = C(T(0, 0, FZ))
    fr.mesh(BOX, C(Fm, T(0, 1.45, 1.4), S(9.0, 2.9, 2.8)), (214, 204, 190), layer=0, jit=0.01)
    tr, cl = cache('hbricks', lambda: brick_wall(-4.5, 4.5, 2.9, WINS + [(DOOR[0], 0, DOOR[1], 2.1)]))
    place(fr, tr, cl, C(Fm, T(0, 0, -0.004)), layer=1)
    for x in (-3.4, 0.0, 3.4):
        fr.mesh(PRISM, C(Fm, T(x, 2.9, 1.3), S(3.45, 1.6, 3.4)), (78, 84, 100), jit=0.03)
    fr.mesh(BOX, C(Fm, T(0, 2.92, -0.08), S(9.4, 0.1, 0.2)), (240, 238, 230), jit=0)
    for a, b, c, d in WINS:
        fr.mesh(BOX, C(Fm, T((a + c) / 2, (b + d) / 2, -0.02), S(c - a + 0.14, d - b + 0.14, 0.05)), (248, 246, 240), jit=0)
        fr.mesh(BOX, C(Fm, T((a + c) / 2, (b + d) / 2, -0.035), S(c - a, d - b, 0.02)), (120, 160, 200), jit=0.04)
        fr.mesh(BOX, C(Fm, T((a + c) / 2, (b + d) / 2, -0.05), S(0.05, d - b, 0.02)), (248, 246, 240), jit=0)
        fr.mesh(BOX, C(Fm, T((a + c) / 2, b - 0.14, -0.14), S(c - a + 0.1, 0.16, 0.24)), (130, 85, 55), jit=0.03)
        for k in range(4):
            fr.mesh(BOX, C(Fm, T(a + 0.15 + k * (c - a - 0.3) / 3, b - 0.02, -0.14), S(0.14, 0.14, 0.14)), ((230, 80, 90), (250, 200, 60), (230, 80, 90), (240, 140, 200))[k], jit=0.05)
    # door frame, dark hallway, door on a hinge (opens inward)
    fr.mesh(BOX, C(Fm, T(1.7, 1.05, 0.5), S(1.0, 2.1, 1.0)), (48, 40, 36), jit=0)
    for x0, x1, y0, y1 in ((1.1, 1.2, 0, 2.2), (2.2, 2.3, 0, 2.2), (1.1, 2.3, 2.1, 2.22)):
        fr.mesh(BOX, C(Fm, T((x0 + x1) / 2, (y0 + y1) / 2, -0.04), S(x1 - x0, y1 - y0, 0.08)), (248, 246, 240), jit=0)
    Dm = C(Fm, T(DOOR[0], 0, 0.02), Ry(-door), T(0.5, 1.05, 0))
    fr.mesh(BOX, C(Dm, S(1.0, 2.1, 0.05)), (190, 52, 52), jit=0.02)
    for yy in (0.55, 1.5): fr.mesh(BOX, C(Dm, T(0, yy - 1.05, -0.03), S(0.72, 0.68, 0.012)), (170, 44, 44), jit=0)
    fr.mesh(ICO0, C(Dm, T(0.38, 0.0, -0.06), S(0.04)), (240, 200, 60), jit=0)
    # porch, steps, mat, path
    fr.mesh(BOX, C(T(1.7, 0.09, FZ - 0.55), S(1.8, 0.18, 1.1)), (200, 196, 188), jit=0.02)
    fr.mesh(BOX, C(T(1.7, 0.18 + 0.006, FZ - 0.45), S(0.8, 0.012, 0.5)), (150, 110, 70), jit=0.03)
    for k in range(8):
        z = FENCE_Z + 0.15 + k * (FZ - 1.1 - FENCE_Z - 0.15) / 7.5
        fr.mesh(BOX, C(T(1.7, 0.012, z + 0.26), S(0.95, 0.024, 0.5)), (205, 202, 196), layer=1, jit=0.03)
    # bushes along the front
    for x in (-4.1, -2.5, -0.3, 0.6, 2.9, 3.9):
        fr.mesh(BOX, C(T(x, 0.3, FZ - 0.35), Ry(0.3 * x), S(0.7, 0.6, 0.55)), (64, 130, 62), jit=0.06)

def yard(fr, tm):
    def ground():
        out = []
        xs = np.linspace(-12, 12, 13)
        for z0, z1, col, n in ((-12, -1.9, (78, 80, 86), 6), (-1.5, FENCE_Z - 0.05, (196, 194, 188), 4), (FENCE_Z - 0.05, FZ + 4, GRASS, 6)):
            zs = np.linspace(z0, z1, n)
            out.append(grid(xs, zs, np.zeros((n, len(xs))), lambda c, col=col: np.array(col)[None] * (1 + np.random.RandomState(5).uniform(-0.05, 0.05, (len(c), 1)))))
        return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
    tr, cl = cache('yground', ground); fr.tris(tr, cl, 0)
    for x in range(-12, 12, 2):
        fr.mesh(BOX, C(T(x + 1, 0.06, -1.7), S(2.0, 0.12, 0.4)), (210, 208, 202), jit=0.02)
        fr.mesh(BOX, C(T(x + 1, 0.003, -0.1), S(0.03, 0.004, 2.8)), (168, 166, 160), layer=1, jit=0)
        fr.mesh(BOX, C(T(x + 1.0, 0.004, -6.0), S(1.0, 0.004, 0.12)), (240, 205, 70), layer=1, jit=0)
    # white picket fence with a gap for the gate (gate swung open into the yard)
    def fence():
        fl = Frame()
        for x0, x1 in ((-9.0, GATE[0] - 0.05), (GATE[1] + 0.05, 9.0)):
            n = int((x1 - x0) / 0.17)
            for i in range(n + 1):
                x = x0 + i * (x1 - x0) / n
                fl.mesh(BOX, C(T(x, 0.42, FENCE_Z), S(0.09, 0.84, 0.03)), (246, 246, 242), jit=0.02)
                fl.mesh(BOX, C(T(x, 0.84, FENCE_Z), Rz(math.pi / 4), S(0.064, 0.064, 0.03)), (246, 246, 242), jit=0.02)
            for y in (0.22, 0.62):
                for k_ in range(int((x1 - x0) / 1.0)):
                    fl.mesh(BOX, C(T(x0 + k_ + 0.5, y, FENCE_Z + 0.03), S(1.0, 0.07, 0.03)), (232, 232, 226), jit=0)
        return np.concatenate(fl.T[4]), np.concatenate(fl.C[4])
    tr, cl = cache('fence', fence); fr.tris(tr, cl, 4)
    for x in GATE: fr.mesh(BOX, C(T(x, 0.5, FENCE_Z), S(0.12, 1.0, 0.12)), (246, 246, 242), jit=0.02)
    g = C(T(GATE[1], 0, FENCE_Z + 0.03), Ry(1.5))
    for i in range(6): fr.mesh(BOX, C(g, T(-0.1 - i * 0.17, 0.42, 0), S(0.09, 0.84, 0.03)), (246, 246, 242), jit=0.02)
    for y in (0.22, 0.62): fr.mesh(BOX, C(g, T(-0.5, y, 0.03), S(0.95, 0.07, 0.03)), (232, 232, 226), jit=0)
    # mailbox at the curb side of the gate
    fr.mesh(BOX, C(T(0.75, 0.5, FENCE_Z - 0.3), S(0.08, 1.0, 0.08)), (120, 85, 55), jit=0.02)
    fr.mesh(BOX, C(T(0.75, 1.1, FENCE_Z - 0.3), S(0.26, 0.24, 0.46)), (60, 70, 85), jit=0.02)
    fr.mesh(BOX, C(T(0.75, 1.23, FENCE_Z - 0.3), S(0.22, 0.04, 0.44)), (70, 80, 95), jit=0.02)
    fr.mesh(BOX, C(T(0.89, 1.2, FENCE_Z - 0.2), S(0.02, 0.06, 0.18)), (220, 40, 40), jit=0)
    # yard tree, neighbour house on the left
    for x, z, s in ((-3.0, 3.6, 1.0), (5.6, 3.2, 1.2)):
        fr.mesh(BOX, C(T(x, 0.9 * s, z), S(0.3 * s, 1.8 * s, 0.3 * s)), (110, 78, 50), jit=0.03)
        for dx, dy, dz, w in ((0, 2.2, 0, 1.4), (-0.45, 1.8, 0.2, 0.9), (0.45, 1.9, -0.2, 0.9), (0.1, 2.75, 0.1, 0.9)):
            fr.mesh(BOX, C(T(x + dx * s, dy * s, z + dz * s), Ry(0.3 * dx), S(w * s)), (72, 145, 68), jit=0.06)
    fr.mesh(BOX, C(T(-9.5, 1.4, FZ + 1.0), S(5.0, 2.8, 4.0)), (220, 200, 150), jit=0.02)
    fr.mesh(PRISM, C(T(-9.5, 2.8, FZ + 1.0), S(5.4, 1.5, 4.4)), (150, 70, 60), jit=0.03)
    for x in (-10.8, -8.2): fr.mesh(BOX, C(T(x, 1.5, FZ - 1.02), S(1.0, 1.0, 0.05)), (130, 170, 205), jit=0.02)

def env_day():
    return dict(sky=[(0, (85, 160, 238)), (1, (205, 228, 250))], fog=(205, 225, 245), dens=0.016, light=(0.45, 0.8, -0.45),
                lcol=(1.0, 0.97, 0.9), amb=0.56, dif=0.52, skyamb=(0.04, 0.04, 0.05))

def living_room(fr, tm):
    def floor():
        xs = np.linspace(-3, 3, 25); zs = np.linspace(-3, 1.6, 19)
        def cf(c):
            k = np.floor((c[:, 0] + 3) / 0.25).astype(int)
            return np.array((178, 128, 86))[None] * (1 + 0.07 * np.sin(k * 2.7)[:, None] + np.random.RandomState(4).uniform(-0.03, 0.03, (len(c), 1)))
        return grid(xs, zs, np.zeros((len(zs), len(xs))), cf)
    tr, cl = cache('lfloor', floor); fr.tris(tr, cl, 0)
    for k in range(6):
        fr.mesh(BOX, C(T(-3 + k + 0.5, 1.45, 1.65), S(1.0, 2.9, 0.1)), (170, 205, 210), layer=0, jit=0.01)
        fr.mesh(BOX, C(T(-3 + k + 0.5, 0.06, 1.58), S(1.0, 0.12, 0.04)), (245, 242, 235), jit=0)
    # window with sunlight
    for x0, x1, y0, y1 in ((-1.4, 0.4, 2.3, 2.38), (-1.4, 0.4, 0.95, 1.03), (-1.4, -1.32, 0.95, 2.38), (0.32, 0.4, 0.95, 2.38), (-0.54, -0.46, 0.95, 2.38)):
        fr.mesh(BOX, C(T((x0 + x1) / 2, (y0 + y1) / 2, 1.58), S(x1 - x0, y1 - y0, 0.06)), (250, 250, 246), jit=0)
    fr.mesh(BOX, C(T(-0.5, 1.665, 1.6), S(1.72, 1.35, 0.01)), (190, 225, 250), jit=0.02)
    for x in (-1.65, 0.65): fr.mesh(BOX, C(T(x, 1.55, 1.52), S(0.4, 1.8, 0.06)), (235, 120, 90), jit=0.04)
    pts = np.array([[-1.35, 0.005, 1.0], [0.25, 0.005, 1.0], [0.6, 0.005, -0.2], [-1.0, 0.005, -0.2]])
    col = np.array((178, 128, 86)) * 1.28 * np.array((1.0, 0.96, 0.86))
    fr.tris(np.array([[pts[0], pts[1], pts[2]], [pts[0], pts[2], pts[3]]]), np.array([col, col]), layer=1)
    # dog bed, plant, lamp
    fr.mesh(BOX, C(T(0, 0.08, 0.35), S(1.05, 0.16, 1.1)), (70, 110, 170), jit=0.03)
    for x, z, w, d in ((0, 0.92, 1.1, 0.16), (0, -0.22, 1.1, 0.16), (-0.52, 0.35, 0.16, 1.1), (0.52, 0.35, 0.16, 1.1)):
        fr.mesh(BOX, C(T(x, 0.16, z), S(w, 0.32, d)), (60, 95, 150), jit=0.03)
    fr.mesh(BOX, C(T(1.6, 0.25, 1.2), S(0.4, 0.5, 0.4)), (200, 110, 80), jit=0.03)
    for k in range(4): fr.mesh(BOX, C(T(1.6 + 0.12 * math.cos(k * 1.7), 0.7 + 0.15 * k, 1.2 + 0.1 * math.sin(k * 1.7)), Ry(k), S(0.3)), (70, 140, 70), jit=0.05)
    fr.mesh(BOX, C(T(-1.9, 0.8, 1.2), S(0.06, 1.6, 0.06)), (50, 50, 55), jit=0)
    fr.mesh(BOX, C(T(-1.9, 1.65, 1.2), S(0.4, 0.3, 0.4)), (245, 225, 180), jit=0)

def env_room():
    return dict(sky=[(0, (200, 200, 200)), (1, (200, 200, 200))], bg=(80, 70, 60), light=(0.3, 0.7, -0.6),
                lcol=(1.0, 0.95, 0.88), amb=0.6, dif=0.45, skyamb=(0.02, 0.02, 0.03))

# ================= choreography =================
MOUTH = {}
def mo(sp, f): a = MOUTH.get(sp); return 0.0 if a is None else float(a[min(f, len(a) - 1)])
DOG_G = np.array((1.7, 0, FENCE_Z + 0.4))       # Waffles' guard post, right in the open gate
MAILBOX_STAND = np.array((0.35, 0, FENCE_Z - 0.95))

def mail_pos(tm):
    if tm < T_ARRIVE:
        u = min(1, max(0, tm / T_ARRIVE)); return MAILBOX_STAND + np.array((-3.2 * (1 - u) ** 2 - 0.0, 0, 0)), math.pi / 2, 1 - ease((tm - T_ARRIVE + 0.35) / 0.35)
    if tm < T_FLEE:
        back = ease((tm - L[1]['start'] - 0.3) / 1.0) * 0.35
        return MAILBOX_STAND + np.array((back, 0, -back)), -0.2 * ease((tm - T_ARRIVE) / 0.3) + 0.0, 0.0
    u = tm - T_FLEE
    x = MAILBOX_STAND[0] + 0.35 + 2.1 * u * min(1, u / 0.4)
    return np.array((x, 0, MAILBOX_STAND[2] - 0.35)), math.pi / 2 * ease(u / 0.25), min(1, u / 0.3)

def mailman_street(fr, tm, f):
    p, yaw, walk = mail_pos(tm)
    drop = max(0, math.sin(math.pi * min(1, max(0, (tm - T_DROP + 0.4) / 0.8))))
    cringe = ease((tm - L[1]['start']) / 0.3) * (1 - ease((tm - T_FLEE) / 0.3))
    shadow(fr, p[0], p[2], 0.38, 0.24, (196, 194, 188), yaw=yaw)
    h = blocky(fr, C(T(*p), Ry(yaw)), tm, walk=walk, phase=(p[0] - p[2]) * math.pi / 0.5, armR=(1.5 * drop + 1.2 * cringe, 0.1), armL=(1.4 * cringe, 0.1),
               brow=0.7 * cringe, mouth=0.5 - 1.2 * cringe, look=(0.6 * cringe, 0), hpitch=0.1 * cringe, **MAIL)
    if drop > 0.2 and tm < T_DROP + 0.1:
        fr.mesh(BOX, C(h['R'], T(0, -0.02, 0.06), S(0.2, 0.02, 0.14)), (248, 246, 240), jit=0)

def waffles_guard(fr, tm, f, talk=True, smug=0.0, sit=0.0):
    p, _, _ = mail_pos(tm)
    d = p - DOG_G; yaw_to = math.atan2(d[0], d[2])
    m = mo('D', f) if talk else 0.0
    bark = sum(max(0, 1 - abs(tm - b - 0.05) / 0.12) for b in BARKS) if tm < SC['bark'][0] else 0.0
    hop = 0.08 * bark + 0.03 * m
    yaw = math.pi + 0.35 if smug > 0.5 else yaw_to
    shadow(fr, DOG_G[0], DOG_G[2], 0.26, 0.4, GRASS, yaw=yaw)
    bdog(fr, C(T(DOG_G[0], hop, DOG_G[2]), Ry(yaw), Rx(-0.15 * bark)), tm, sit=sit, jaw=max(m, bark), hpitch=-0.15 * (m + bark) - 0.1 * smug,
         hyaw=-0.3 * smug, wag=0.5 + 1.0 * smug, happy=smug, sad=-0.6 * (1 - smug) * 0, ears=0.5 * bark + 0.3 * smug, collar=(60, 120, 220), **FUR_W)

def sc_hook(fr, tm, lt, f):
    yard(fr, tm); house(fr, tm)
    mailman_street(fr, tm, f); waffles_guard(fr, tm, f, talk=False)
    q = min(1, tm / SC['hook'][1])
    cam = dict(pos=(-1.4 + 0.4 * q, 1.65, -4.6 + 0.5 * q), tgt=(1.0, 0.8, 1.4), fov=50)
    return cam, env_day(), None

def sc_bark(fr, tm, lt, f):
    yard(fr, tm); house(fr, tm)
    mailman_street(fr, tm, f); waffles_guard(fr, tm, f)
    q = lt / (SC['bark'][1] - SC['bark'][0])
    cam = dict(pos=(1.0 - 0.1 * q, 0.62, FENCE_Z - 1.25 + 0.15 * q), tgt=(1.65, 0.62, DOG_G[2]), fov=50)
    return cam, env_day(), (3.0, 2.0)

def sc_win(fr, tm, lt, f):
    yard(fr, tm); house(fr, tm)
    mailman_street(fr, tm, f)
    smug = ease((tm - T_FLEE - 0.8) / 0.5)
    waffles_guard(fr, tm, f, smug=smug, sit=ease((tm - T_SUB_WIN + 0.3) / 0.4))
    if tm < T_SUB_WIN:
        cam = dict(pos=(-1.4, 0.95, -0.9), tgt=(1.9, 0.6, 1.1), fov=54)
        return cam, env_day(), None
    q = (tm - T_SUB_WIN) / (SC['win'][1] - T_SUB_WIN)
    cam = dict(pos=(1.95, 0.7, DOG_G[2] - 2.0 + 0.15 * q), tgt=(1.7, 0.6, DOG_G[2]), fov=44)
    return cam, env_day(), (2.5, 2.0)

def sc_sick(fr, tm, lt, f):
    living_room(fr, tm)
    m = mo('D', f)
    bdog(fr, C(T(0, 0.16, 0.4), Ry(math.pi - 0.35)), tm, lie=1.0, sad=1.0, jaw=0.6 * m, hpitch=0.05 - 0.08 * m, hyaw=-0.15, icepack=True, blanket=(200, 70, 70), **FUR_W)
    q = lt / (SC['sick'][1] - SC['sick'][0])
    cam = dict(pos=(0.45 - 0.1 * q, 1.0 - 0.1 * q, -1.55 + 0.3 * q), tgt=(0.0, 0.32, 0.3), fov=44)
    return cam, env_room(), (2.2, 2.5)

def mail_porch(tm):
    st = SC['knock'][0]
    u = min(1, max(0, (tm - st) / 1.15))
    z = FZ - 1.65 - 2.8 * (1 - u) ** 2
    return np.array((1.7, 0, z)), 1 - ease((tm - st - 0.8) / 0.35)

def sc_porch(fr, tm, lt, f, s):
    yard(fr, tm)
    door = 1.5 * ease((tm - T_OPEN) / 0.6)
    house(fr, tm, door=door)
    p, walk = mail_porch(tm)
    knock = sum(max(0, 1 - abs(tm - (T_KNOCK + k * 0.22)) / 0.1) for k in range(3)) if T_KNOCK - 0.3 < tm < T_KNOCK + 0.8 else 0
    up = ease((tm - T_KNOCK + 0.4) / 0.3) * (1 - ease((tm - T_KNOCK - 0.6) / 0.3))
    crouch = ease((tm - T_OPEN - 0.5) / 0.5)
    gift = ease((tm - T_GIFT) / 0.5)
    pat = ease((tm - T_TAKE - 0.5) / 0.4)
    shadow(fr, p[0], p[2], 0.38, 0.24, (205, 202, 196))
    h = blocky(fr, C(T(*p), Ry(-0.45 * crouch)), tm, walk=walk, phase=p[2] * math.pi / 0.5, crouch=0.8 * crouch, lean=0.15 * crouch,
               armR=(1.6 * up + 0.15 * knock + 1.15 * gift * (1 - pat), 0.0), armL=(1.15 * gift * (1 - ease((tm - T_TAKE) / 0.3)) + 2.2 * pat, 0.05),
               hpitch=0.15 * crouch, mouth=0.8, mo=mo('M', f), brow=0.25, **MAIL)
    take = tm >= T_TAKE
    if gift > 0.01 and not take:
        duck_toy(fr, C(h['L'], Rx(1.15 * gift), T(0, 0.0, 0.08), Ry(math.pi), S(1.3)))
    if gift > 0.01 and pat < 0.5:
        cm = C(h['R'], Rx(1.15 * gift * (1 - pat) + 2.3 * pat), T(0, 0.04, 0.06), Rx(-1.2))
        fr.mesh(BOX, C(cm, S(0.22, 0.004, 0.16)), (250, 248, 240), jit=0)
        fr.mesh(BOX, C(cm, T(0, 0.004, 0.0), Rz(0.0), S(0.07, 0.004, 0.06)), (230, 60, 80), jit=0)
    # Waffles comes to the door
    out = ease((tm - T_OPEN - 0.3) / 1.0)
    dp = np.array((1.7, 0.18, FZ + 0.4 - 0.85 * out))
    perk = ease((tm - T_GIFT - 0.4) / 0.5)
    m = mo('D', f)
    shadow(fr, dp[0], dp[2], 0.26, 0.4, (200, 196, 188), y=0.186)
    Hm = bdog(fr, C(T(*dp), Ry(math.pi + 0.55 * perk + 0.3 * out)), tm, walk=1.0 if 0.02 < out < 0.98 else 0.0, phase=dp[2] * math.pi / 0.3, sad=0.9 * (1 - perk), hpitch=0.2 * (1 - perk) - 0.1 * pat,
              jaw=max(0.6 * m, 0.4 * ease((tm - T_TAKE + 0.2) / 0.2) * (1 - ease((tm - T_TAKE) / 0.15))), wag=1.4 * perk, happy=perk, ears=0.6 * perk,
              icepack=True, collar=(60, 120, 220), **FUR_W)
    if take:
        duck_toy(fr, C(Hm, T(0, -0.15, 0.26), Ry(math.pi / 2), S(1.0)))
    if s == 'knock':
        if tm < T_SUB_KNOCK:
            cam = dict(pos=(0.45, 1.35, FZ - 4.6), tgt=(1.7, 1.0, FZ - 0.4), fov=50)
        else:
            q = (tm - T_SUB_KNOCK) / (SC['knock'][1] - T_SUB_KNOCK)
            cam = dict(pos=(-2.9 + 0.2 * q, 1.35, FZ - 1.15), tgt=(1.7, 0.7, FZ - 1.05), fov=44)
        return cam, env_day(), None
    if s == 'gift':
        cam = dict(pos=(-2.6, 1.2, FZ - 1.0), tgt=(1.7, 0.58, FZ - 0.95), fov=32)
        return cam, env_day(), (2.0, 2.0)
    q = (tm - SC['end'][0]) / (SC['end'][1] - SC['end'][0])
    cam = dict(pos=(-2.9 - 0.2 * q, 1.35, FZ - 1.2), tgt=(1.7, 0.66, FZ - 1.05), fov=44)
    return cam, env_day(), None

FUN = dict(hook=sc_hook, bark=sc_bark, win=sc_win, sick=sc_sick,
           knock=lambda fr, tm, lt, f: sc_porch(fr, tm, lt, f, 'knock'),
           gift=lambda fr, tm, lt, f: sc_porch(fr, tm, lt, f, 'gift'),
           end=lambda fr, tm, lt, f: sc_porch(fr, tm, lt, f, 'end'))

# ================= audio =================
def build_audio():
    import music_mail as music
    MSR = music.SR
    N = int(TOTAL * SR) + SR
    trk = {sp: np.zeros(N) for sp in 'NDM'}; vo = np.zeros(int(TOTAL * MSR) + MSR)
    for m in meta:
        a, _ = sf.read(f"{BASE}/vo/{m['i']:02d}.wav"); s0 = int(m['start'] * SR)
        trk[m['sp']][s0:s0 + len(a)] += a
        n2 = int(round(len(a) * MSR / SR)); a2 = np.fft.irfft(np.fft.rfft(a), n2) * (n2 / len(a))
        i0 = int(m['start'] * MSR); vo[i0:i0 + n2] += a2[:len(vo) - i0]
    steps = []
    for t0, t1, fn in ((0.0, T_ARRIVE, lambda tt: mail_pos(tt)[0][0]), (T_FLEE, SC['bark'][1] + 2.5, lambda tt: mail_pos(tt)[0][0]),
                       (SC['knock'][0], SC['knock'][0] + 1.15, lambda tt: mail_porch(tt)[0][2])):
        for tt in np.arange(t0, t1, 1 / FPS):
            if math.floor(fn(tt) / 0.5) != math.floor(fn(tt + 1 / FPS) / 0.5): steps.append(tt)
    M = dict(barks=BARKS, drop=T_DROP, steps=steps, knocks=[T_KNOCK + k * 0.22 for k in range(3)], door=T_OPEN, squeak=T_TAKE, sick=SC['sick'][0],
             knock_scene=SC['knock'][0], end=SC['end'][0], gift=T_GIFT, flee=T_FLEE,
             cuts=[SC[s][0] for s in ('bark', 'win', 'sick', 'knock', 'gift', 'end')] + [T_SUB_WIN, T_SUB_KNOCK])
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
    for sp in 'DM':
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

TAGS = {'D': ('WAFFLES', (240, 140, 40)), 'M': ('THE MAILMAN', (60, 100, 180))}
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
CARDS = {'knock': 'NEXT MORNING'}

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
    img = ImageChops.multiply(img.point(LUT), VIG)
    d = ImageDraw.Draw(img)
    if s == 'hook':
        sc = 1 + 0.18 * max(0, 1 - (tm - 0.05) / 0.2) if tm > 0.05 else 1.18
        big(d, 250, 'YOUR DOG VS.', int(80 * sc)); big(d, 355, 'THE MAILMAN', int(112 * sc), (255, 222, 0))
    elif s in CARDS and lt < 2.2: card(img, CARDS[s], lt)
    caption(img, tm)
    return img

def init():
    for sp in 'DM':
        p = f'{BASE}/mouth_{sp}.npy'
        if os.path.exists(p): MOUTH[sp] = np.load(p)
def frame_bytes(f): return frame(f).tobytes()

if __name__ == '__main__':
    print('total', round(TOTAL, 2), {k: [round(a, 2) for a in v] for k, v in SC.items()})
    if not os.path.exists(f'{BASE}/mouth_D.npy') or 'audio' in sys.argv or (len(sys.argv) > 1 and sys.argv[1] != 'preview'):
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
