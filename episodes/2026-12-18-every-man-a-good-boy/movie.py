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
GAP = {0: 0.4, 1: 0.35, 2: 0.25, 3: 0.5, 4: 0.25, 5: 0.6, 6: 1.0, 7: 0.6, 8: 3.2, 9: 1.5}
t = 0.5
for m in meta:
    m['start'] = t; m['end'] = t + m['dur']; t = m['end'] + GAP.get(m['i'], 0.35)
TOTAL = t; NF = int(TOTAL * FPS)
L = {m['i']: m for m in meta}
ORDER = ['hook', 'ears', 'trash', 'bags', 'mail', 'jealous', 'wave', 'end']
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
LAWN = (98, 168, 72); ROAD = (74, 76, 84); WALK = (206, 201, 194)
def shadow(fr, x, z, rx, rz, gcol, y=0.006, yaw=0.0, scale=1.0):
    g = np.array(gcol, float); sc = max(0.4, scale)
    fr.mesh(SHM, C(T(x, y, z), Ry(yaw), S(rx * 1.35 * sc, 0.002, rz * 1.35 * sc)), g * 0.8, layer=2, jit=0, cull=False)
    fr.mesh(SHM, C(T(x, y + 0.002, z), Ry(yaw), S(rx * sc, 0.002, rz * sc)), g * (0.58 + 0.2 * (1 - scale)), layer=3, jit=0, cull=False)
def ground_col(x): return ROAD if abs(x) < 3 else (WALK if abs(x) < 4.6 else LAWN)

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
def car2(fr, x, z, col, rot):
    R = C(T(x, 0, z), Ry(rot))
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

# ================= the street =================
HCOL = [((240, 210, 170), (150, 70, 60)), ((200, 215, 235), (80, 90, 120)), ((235, 225, 190), (130, 80, 60)),
        ((220, 200, 210), (100, 70, 80)), ((210, 228, 200), (90, 110, 80))]
def lawn_tris():
    r = np.random.RandomState(5); out = []
    for xs, zs in ((np.linspace(-40, -4.6, 19), np.linspace(-14, 60, 38)), (np.linspace(4.6, 40, 19), np.linspace(-14, 60, 38)),
                   (np.linspace(-60, 60, 13), np.linspace(60, 230, 18))):
        out.append(grid(xs, zs, np.zeros((len(zs), len(xs))), lambda c: np.array(LAWN)[None] * (1 + r.uniform(-0.07, 0.07, (len(c), 1)))))
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
def street(fr, tm, near=60.0):
    tr, cl = cache('lawn', lawn_tris); fr.tris(tr, cl, 0)
    for k in range(int((near + 14) / 4) + 1):
        z0 = -14 + 4 * k
        bx(fr, -3, 3, -0.04, 0.0, z0, z0 + 4, ROAD, 0, 0.02)
        for sx in (-1, 1): bx(fr, sx * 3 if sx > 0 else -4.6, 4.6 if sx > 0 else -3, -0.03, 0.02, z0, z0 + 4, WALK, 0, 0.02)
        bx(fr, -0.07, 0.07, 0.0, 0.004, z0 + 0.6, z0 + 2.0, (235, 225, 120), 1, 0)
    for k in range(15):
        z = -6 + 13 * k
        if z > near: break
        wc, rc = HCOL[k % 5]; wc2, rc2 = HCOL[(k + 2) % 5]
        house2(fr, 10.5, z, wc, rc, math.pi / 2); house2(fr, -10.5, z + 6, wc2, rc2, -math.pi / 2)
        tree2(fr, 6.8, z + 6.5, 1.25); tree2(fr, -6.8, z, 1.3)
        for j in range(5):
            fr.mesh(SHM, C(T(4.9 + 0.72 * j, 0.003, z - 0.4), S(0.3, 0.002, 0.24)), (176, 172, 165), layer=1, jit=0.05, cull=False)
    fr.mesh(CYL8, C(T(3.4, 0, 4.4), S(0.28, 0.85, 0.28)), (50, 95, 70), jit=0.02)
    fr.mesh(CYL8, C(T(3.4, 0.85, 4.4), S(0.31, 0.05, 0.31)), (40, 80, 58), jit=0)

def env_day(dark=0.0):
    e = dict(sky=[(0, (70, 150, 230)), (1, (200, 230, 250))], fog=(205, 228, 245), dens=0.012, light=(0.45, 0.8, -0.4),
             lcol=(1.0, 0.98, 0.94), amb=0.56, dif=0.5, skyamb=(0.04, 0.04, 0.06), under=(92, 158, 68))
    if dark > 0:
        e['sky'] = [(0, tuple(lerp((70, 150, 230), (70, 80, 105), dark))), (1, tuple(lerp((200, 230, 250), (150, 150, 165), dark)))]
        e['fog'] = tuple(lerp(e['fog'], (150, 152, 165), dark)); e['lcol'] = tuple(lerp(e['lcol'], (0.8, 0.82, 0.9), dark))
    return e

# ================= people =================
MOUTHS = {}
def amp(f, sp):
    a = MOUTHS.get(sp)
    return 0.0 if a is None else float(a[min(f, len(a) - 1)])
MAN = dict(shirt=(70, 120, 200), pants=(50, 55, 75), hair=(60, 40, 28))
EARC = (178, 122, 64)
WOMAN = dict(shirt=(225, 95, 135), pants=(60, 60, 90), hair=(112, 64, 36))
MAIL = dict(shirt=(70, 100, 170), pants=(45, 60, 110), hair=(40, 30, 25), cap=(40, 65, 140), bag=True)
def spring(x):
    if x <= 0: return 0.0
    return 1 - math.exp(-6 * x) * math.cos(9 * x)
def guy(fr, root, tm, f, perk=0.0, wag=0.3, ears=EARC, **k):
    a = amp(f, 'M')
    k['headdown'] = k.get('headdown', 0.0) - 0.08 * a
    person(fr, root, tm, ears=ears, tail=ears, perk=perk, wag=wag, **MAN, **k)
def girl(fr, root, tm, f, **k):
    a = amp(f, 'F')
    k['headdown'] = k.get('headdown', 0.0) - 0.07 * a
    person(fr, root, tm, long_hair=True, brow=0.15, **WOMAN, **k)
def face(a, b): return math.atan2(b[0] - a[0], b[2] - a[2])
def puff(fr, p, age):
    if not 0 < age < 0.6: return
    r = 0.15 + 0.7 * ease(age / 0.6); s = 0.16 * (1 - age / 0.6)
    for i in range(10):
        a = i / 10 * 2 * math.pi
        fr.mesh(ICO0, C(T(p[0] + r * math.cos(a), p[1] + 0.25 * math.sin(a * 2), p[2] + r * math.sin(a)), S(s)), (250, 250, 250), jit=0.02)

# ================= the dog tsunami (from the first episode) =================
NWD = 340
WD = dict(x=RNG.uniform(-55, 55, NWD), s=RNG.uniform(0, 1, NWD) ** 1.2, yaw=RNG.uniform(-0.8, 0.8, NWD),
          spin=RNG.uniform(-3, 3, NWD), ph=RNG.uniform(0, 6.28, NWD), sc=RNG.uniform(2.2, 3.2, NWD),
          fur=RNG.randint(0, len(FURS), NWD))
PROF = np.array([(0, 0), (1.0, 0.35), (1.3, 0.7), (0.4, 0.95), (1.6, 1.06), (5, 0.8), (16, 0)], float)
def prof_pt(s, hh):
    seg = np.cumsum(np.r_[0, np.linalg.norm(np.diff(PROF * [1, hh], axis=0), axis=1)]); seg /= seg[-1]
    return np.interp(s, seg, PROF[:, 0]), np.interp(s, seg, PROF[:, 1]) * hh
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
    ss = np.linspace(0, 1, 14); xs = np.linspace(-90, 90, 46)
    dz, y = prof_pt(ss, hh)
    X, Si = np.meshgrid(xs, ss)
    Yg = np.repeat(y[:, None], len(xs), 1) + 0.4 * np.sin(X / 2.0 + tm * 3 + Si * 5)
    Zg = zf + np.repeat(dz[:, None], len(xs), 1)
    Pt = np.stack([X, Yg, Zg], -1)
    a = Pt[:-1, :-1]; b = Pt[:-1, 1:]; c = Pt[1:, 1:]; d = Pt[1:, :-1]
    Tr = np.concatenate([np.stack([a, b, c], -2).reshape(-1, 3, 3), np.stack([a, c, d], -2).reshape(-1, 3, 3)])
    idx = (np.abs(np.floor(Tr.mean(1)[:, 0] * 0.7) + np.floor(Tr.mean(1)[:, 1] * 0.9)).astype(int)) % len(FURS)
    fr.tris(Tr, np.array(FURS)[idx] * 0.5 + 20, 1, cull=False)
    s = WD['s'] * 0.78
    dz, y = prof_pt(s, hh)
    dz2, y2 = prof_pt(np.clip(s + 0.01, 0, 1), hh)
    tz, ty = dz2 - dz, y2 - y; nl = np.hypot(tz, ty) + 1e-9
    nz_, ny_ = -np.abs(-ty / nl), np.abs(tz / nl)
    px = WD['x'] + 0.6 * np.sin(tm * 2 + WD['ph']); py = y + ny_ * 0.9 + 0.25 * np.sin(tm * 5 + WD['ph']); pz = zf + dz + nz_ * 0.9
    Ms = np.array([C(T(px[i], py[i], pz[i]), Ry(math.pi + WD['yaw'][i]), Rx(WD['spin'][i] * tm * 0.6 + WD['ph'][i]), T(0, -0.5, 0), S(WD['sc'][i])) for i in range(NWD)])
    Vw = np.einsum('dij,nj->dni', Ms[:, :3, :3], V) + Ms[:, None, :3, 3]
    Tr = Vw[:, F].reshape(-1, 3, 3)
    furs = np.array(FURS)[WD['fur']]
    kindcol = np.stack([furs, furs * 0.65, np.clip(furs * 0.6 + 110, 0, 255), np.full_like(furs, 30)], 1)
    fr.tris(Tr, kindcol[:, P].reshape(-1, 3) * (1 + DOGJ[:len(Tr)]), 1, cull=True)

# ================= scenes =================
H_P = np.array((4.0, 0, 3.0)); H_CAM = np.array((2.05, 1.5, 0.15))
T_POP = 0.25
def sc_hook(fr, tm, lt, f):
    street(fr, tm, 40)
    e = spring((tm - T_POP) / 0.5); up = ease((tm - T_POP - 0.35) / 0.3) * (1 - ease((tm - 1.7) / 0.5))
    yaw = face(H_P, H_CAM)
    shadow(fr, H_P[0], H_P[2], 0.3, 0.25, WALK)
    guy(fr, C(T(*H_P), Ry(yaw)), tm, f, perk=0.6 * e, wag=0.9 * e, ear_s=max(0.0, e), tail_s=max(0.0, e), reach=0.85 * up, reach2=0.85 * up, headdown=-0.12 * up)
    puff(fr, H_P + np.array((0, 1.75, 0)), tm - T_POP)
    p = ease(lt / (SC['hook'][1] - SC['hook'][0]))
    cam = dict(pos=tuple(H_CAM + np.array((0.2, 0.0, 0.3)) * p), tgt=(3.95, 1.6, 3.0), fov=46)
    return cam, env_day(), None

SHIRTS = [(200, 80, 70), (90, 160, 110), (230, 180, 60), (120, 100, 200), (60, 150, 190)]
def extra(fr, tm, p, yaw, i, **k):
    kw = dict(shirt=SHIRTS[i], pants=(50, 55, 75), hair=(60 + 20 * i, 40, 28), ears=EARC if i % 2 else (95, 75, 62), tail=EARC if i % 2 else (95, 75, 62))
    kw.update(k)
    shadow(fr, p[0], p[2], 0.3, 0.25, LAWN if abs(p[0]) > 4.6 else WALK)
    person(fr, C(T(*p), Ry(yaw)), tm, **kw)
SPIN = np.array((6.0, 0, 8.5))
def sc_ears(fr, tm, lt, f):
    street(fr, tm, 45)
    tt = word_t(1, 'tail') - 0.25
    if tm < tt:
        extra(fr, tm, np.array((3.9, 0, 3.0)), -2.4, 0, reach=0.95, reach2=0.2, perk=0.15, wag=0.3, headdown=0.15)
        extra(fr, tm, np.array((5.7, 0, 5.6)), 0.6, 1, hturn=-1.2, headdown=0.3, wag=0.8, perk=0.3)
        z = 12.5 - 1.7 * lt
        extra(fr, tm, np.array((4.0, 0, z)), math.pi, 2, walk=1.0, phase=1.7 * lt * 3.4, wag=1.0, perk=0.6)
        p = ease(lt / (tt - SC['ears'][0]))
        cam = dict(pos=(2.6 + 0.1 * p, 1.5, 0.0 + 0.3 * p), tgt=(4.2, 1.2, 4.0), fov=50)
    else:
        extra(fr, tm, SPIN, tm * 4.0, 3, wag=1.0, perk=0.8, headdown=0.35, hturn=0.6)
        cam = dict(pos=(3.8, 1.4, 5.3), tgt=(6.0, 1.05, 8.5), fov=52)
    return cam, env_day(), None

BIN = np.array((3.4, 0, 4.4)); T_A = np.array((6.4, 0, 5.9)); T_B = np.array((4.05, 0, 4.75)); WOM_T = np.array((7.6, 0, 5.8))
def man_trash(tm):
    lt = tm - SC['trash'][0]; full = np.linalg.norm(T_B - T_A); s = min(lt * 1.25, full)
    return T_A + (T_B - T_A) * s / full, s, s < full, lt - full / 1.25
def sc_trash(fr, tm, lt, f):
    street(fr, tm, 40)
    p, s, moving, after = man_trash(tm)
    tg = word_t(2, 'good'); pk = ease((tm - tg) / 0.15)
    if tm < L[3]['start'] - 0.2:
        yaw = face(T_A, T_B) if moving else face(T_B, WOM_T) * ease(after / 0.4) + face(T_A, T_B) * (1 - ease(after / 0.4))
        shadow(fr, p[0], p[2], 0.3, 0.25, WALK if p[0] < 4.6 else LAWN)
        guy(fr, C(T(*p), Ry(yaw)), tm, f, walk=1.0 if moving else 0.0, phase=s * 3.4, perk=pk, wag=0.3 + 0.7 * pk, reach=0.3 if after < 0.15 else 0.0)
        if after < 0.15:
            fr.mesh(ICO0, C(T(*p), Ry(yaw), T(0.3, 0.55, 0.2), S(0.17, 0.22, 0.17)), (35, 35, 40), jit=0.04)
        elif after < 0.45:
            q = BIN + np.array((0, 1.05 - 1.5 * (after - 0.15), 0)); fr.mesh(ICO0, C(T(*q), S(0.17, 0.22, 0.17)), (35, 35, 40), jit=0.04)
        shadow(fr, WOM_T[0], WOM_T[2], 0.3, 0.25, LAWN)
        clap = 0.5 * abs(math.sin(math.pi * min(1, max(0, (tm - tg + 0.1) / 0.5))))
        girl(fr, C(T(*WOM_T), Ry(face(WOM_T, p))), tm, f, reach=clap, reach2=clap)
        cam = dict(pos=(1.4, 1.45, 1.0), tgt=(5.2, 1.0, 5.2), fov=50)
    else:
        cp = np.array((2.25, 1.6, 2.7))
        hop = 0.0
        for nth, w in enumerate(('said', 'good', 'boy')):
            x = (tm - word_t(3, w)) / 0.26
            if 0 < x < 1: hop = max(hop, 0.1 * math.sin(math.pi * x))
        shadow(fr, T_B[0], T_B[2], 0.3, 0.25, WALK)
        guy(fr, C(T(T_B[0], hop, T_B[2]), Ry(face(T_B, cp))), tm, f, perk=1.0, wag=1.0, headdown=-0.08)
        cam = dict(pos=tuple(cp), tgt=(4.0, 1.5, 4.75), fov=46)
    return cam, env_day(), None

CAR = np.array((2.0, 0, 11.6)); B_A = np.array((3.6, 0, 11.2)); B_B = np.array((5.4, 0, 9.7)); WOM_B = np.array((6.4, 0, 11.8))
def bags(fr, root, swing):
    for sx in (-1, 1):
        for j in range(4):
            fr.mesh(BOX, C(root, T(sx * (0.33 + 0.05 * j), 0.8, 0.05 + 0.05 * (j - 1.5)), Rx(swing * (1 if j % 2 else -1)), T(0, -0.17, 0), S(0.17, 0.28, 0.12)),
                    [(196, 160, 110), (235, 235, 228), (120, 170, 110), (190, 150, 100)][j], jit=0.03)
def sc_bags(fr, tm, lt, f):
    street(fr, tm, 45); car2(fr, CAR[0], CAR[2], (200, 60, 55), math.pi / 2)
    full = np.linalg.norm(B_B - B_A); s = min(lt * 1.0, full); p = B_A + (B_B - B_A) * s / full; moving = s < full
    hop = 0.0
    for w, nth in (('me', 0), ('its', 0), ('me', 1)):
        x = (tm - word_t(5, w, nth)) / 0.26
        if 0 < x < 1: hop = max(hop, 0.12 * math.sin(math.pi * x))
    tg = word_t(4, 'good'); pk = ease((tm - tg) / 0.15)
    yaw = face(B_A, B_B) if moving else face(B_B, np.array((1.0, 0, 6.3)))
    if not moving and tm < tg: yaw = face(B_B, WOM_B)
    shadow(fr, p[0], p[2], 0.35, 0.3, WALK if p[0] < 4.6 else LAWN)
    R = C(T(p[0], hop, p[2]), Ry(yaw))
    guy(fr, R, tm, f, walk=1.0 if moving else 0.0, phase=s * 3.4, perk=pk, wag=0.3 + 0.7 * pk)
    bags(fr, R, 0.12 * math.sin(tm * 7) * (moving or hop > 0))
    shadow(fr, WOM_B[0], WOM_B[2], 0.3, 0.25, LAWN)
    girl(fr, C(T(*WOM_B), Ry(face(WOM_B, p))), tm, f, reach2=0.4 * ease((tm - tg + 0.3) / 0.3))
    cam = dict(pos=(2.2, 1.45, 7.2), tgt=(5.4, 1.05, 10.4), fov=50)
    return cam, env_day(), None

MAN_M = np.array((3.9, 0, 13.6)); MAIL_STOP = 14.9
def sc_mail(fr, tm, lt, f):
    street(fr, tm, 50)
    z = max(MAIL_STOP, 17.6 - 1.25 * lt); d = 17.6 - z; walking = z > MAIL_STOP
    tb = word_t(6, 'too') + 0.35
    barkm = barkl = 0.0
    for k in range(4):
        x = (tm - tb - 0.3 * k) / 0.22
        if 0 < x < 1:
            if k % 2 == 0: barkm = math.sin(math.pi * x)
            else: barkl = math.sin(math.pi * x)
    stare = ease((tm - L[6]['start'] - 0.8) / 0.3)
    shadow(fr, 3.9, z, 0.3, 0.25, WALK)
    person(fr, C(T(3.9, 0, z), Ry(math.pi)), tm, walk=1.0 if walking else 0.0, phase=d * 3.4, ears=(150, 150, 155), tail=(150, 150, 155),
           wag=0.2 + 0.8 * ease((tm - tb) / 0.3), perk=0.3 + 0.6 * stare, lean=0.25 * barkl, headdown=-0.15 * barkl, **MAIL)
    shadow(fr, MAN_M[0], MAN_M[2], 0.3, 0.25, WALK)
    guy(fr, C(T(*MAN_M)), tm, f, perk=0.3 + 0.6 * stare, wag=0.2 + 0.8 * ease((tm - tb) / 0.3), lean=0.25 * barkm, headdown=-0.15 * barkm)
    cam = dict(pos=(-0.6, 1.45, 14.25), tgt=(3.9, 1.15, 14.25), fov=52)
    return cam, env_day(), None

JD = [(-1.24, (214, 150, 72)), (-0.62, (236, 230, 220)), (0.0, (48, 42, 42)), (0.62, (140, 88, 48)), (1.24, (150, 148, 150)),
      (-0.93, (95, 60, 35)), (-0.31, (240, 205, 150)), (0.31, (200, 110, 50)), (0.93, (48, 42, 42))]
def sc_jealous(fr, tm, lt, f):
    street(fr, tm, 50)
    tj = word_t(7, 'jealous'); tilt = 0.2 * ease((tm - tj) / 0.2)
    for i, (x, fur) in enumerate(JD):
        z = 8.6 + (1.0 if i >= 5 else 0.1 * (i % 2))
        shadow(fr, x, z, 0.26, 0.4, ROAD)
        dog(fr, C(T(x, 0, z), Ry(math.pi)), tm, sit=True, fur=np.array(fur), ear=np.array(fur) * 0.7, sad=0.9, hpitch=0.12, hroll=tilt * (1 if i % 2 else -1), wag=0.0, seed=i * 0.7)
    p = ease(lt / (SC['jealous'][1] - SC['jealous'][0]))
    cam = dict(pos=(0.0, 0.85, 3.0 + 0.9 * p), tgt=(0.0, 0.85, 8.9), fov=50)
    return cam, env_day(), None

def wave_state(tm):
    t0 = SC['wave'][0]; tc = L[8]['end'] + 2.4
    p = max(0.0, (tm - t0) / (tc - t0))
    return 130 - 136 * p ** 1.6, 6 + 8 * min(1, p * 1.3), p
WM = [(1.3, 3.0, 0), (-1.2, 5.0, 1), (2.1, 9.0, 2), (-2.0, 12.0, 3)]
def sc_wave(fr, tm, lt, f):
    zf, hh, p = wave_state(tm)
    street(fr, tm, max(5.0, min(60.0, zf + 20)))
    dogwave(fr, tm, zf, hh)
    run = max(0.0, tm - L[8]['end'] - 0.2)
    for x, z0, i in WM:
        turn = ease((tm - SC['wave'][0] - 0.6 - 0.2 * i) / 0.5)
        z = z0 - 3.0 * run; yaw = turn * math.pi
        if z < -5.5: continue
        shadow(fr, x, z, 0.3, 0.25, WALK)
        person(fr, C(T(x, 0, z), Ry(yaw)), tm, walk=1.0 if run > 0 else 0.0, phase=3.0 * run * 3.4, reach=0.9 * (run > 0), reach2=0.9 * (run > 0),
               ears=EARC, tail=EARC, wag=0.5, perk=1.0, shirt=SHIRTS[i], pants=(50, 55, 75), hair=(60, 40, 28))
    sh = 0.02 + 0.08 * p
    j = lambda s: sh * math.sin(tm * 37 + s) * math.sin(tm * 13 + 2 * s)
    cam = dict(pos=(0.0 + j(1), 1.6 + j(2), -6.0), tgt=(0.0, 2.2 + 6 * p ** 2, 30), fov=55 + 8 * p)
    return cam, env_day(dark=0.6 * p), None

END_M = np.array((-0.3, 0, 3.5)); END_W = np.array((0.5, 0, 3.6))
ED = [(RNG.uniform(-2.6, 2.6), RNG.uniform(2.4, 6.5), RNG.uniform(0, 6.28), RNG.randint(0, len(FURS)), RNG.randint(0, 3)) for _ in range(18)]
def sc_end(fr, tm, lt, f):
    street(fr, tm, 45)
    for x, z, yaw, fi, pose in ED:
        if abs(x - END_M[0]) < 0.6 and abs(z - END_M[2]) < 0.9 or abs(x - END_W[0]) < 0.6 and abs(z - END_W[2]) < 0.9: continue
        shadow(fr, x, z, 0.26, 0.4, ROAD, yaw=yaw)
        dog(fr, C(T(x, 0, z), Ry(yaw)), tm, sit=pose == 0, lie=pose == 1, fur=FURS[fi], ear=FURS[fi] * 0.7, wag=1.2, seed=x)
    shadow(fr, END_M[0], END_M[2] - 0.3, 0.4, 0.5, ROAD)
    guy(fr, C(T(*END_M), Ry(math.pi)), tm, f, sit=True, perk=1.0, wag=1.0, lean=0.1, reach=0.4, reach2=0.4)
    dog(fr, C(T(END_M[0], 0.16, END_M[2] - 0.55), Ry(math.pi / 2)), tm, lie=True, fur=FURS[0], wag=1.0, seed=2.0)
    pat = 0.6 + 0.2 * math.sin(tm * 6) * (tm > word_t(9, 'good'))
    girl(fr, C(T(*END_W), Ry(math.pi - 0.3)), tm, f, sit=True, lean=0.1, reach2=pat, hturn=-0.5)
    p = ease(lt / (SC['end'][1] - SC['end'][0]))
    cam = dict(pos=(0.15, 1.4, -0.1 + 0.35 * p), tgt=(0.1, 0.62, 3.6), fov=50)
    return cam, env_day(), None

FUN = dict(hook=sc_hook, ears=sc_ears, trash=sc_trash, bags=sc_bags, mail=sc_mail, jealous=sc_jealous, wave=sc_wave, end=sc_end)

# ================= audio =================
def build_audio():
    import music_goodboy as music
    MSR = music.SR
    N = int(TOTAL * SR) + SR
    spk = {'F': np.zeros(N), 'M': np.zeros(N)}; vo = np.zeros(int(TOTAL * MSR) + MSR)
    for m in meta:
        a, _ = sf.read(f"{BASE}/vo/{m['i']:02d}.wav"); s0 = int(m['start'] * SR)
        if m['sp'] in spk: spk[m['sp']][s0:s0 + len(a)] += a
        n2 = int(round(len(a) * MSR / SR)); a2 = np.fft.irfft(np.fft.rfft(a), n2) * (n2 / len(a))
        i0 = int(m['start'] * MSR); vo[i0:i0 + n2] += a2[:len(vo) - i0]
    tb = word_t(6, 'too') + 0.35
    M = dict(jealous=SC['jealous'][0], rise0=SC['wave'][0], crash=L[8]['end'] + 2.4, end=SC['end'][0],
             pops=[T_POP], perks=[word_t(2, 'good'), word_t(4, 'good')], hops=[word_t(5, 'me', 0), word_t(5, 'its'), word_t(5, 'me', 1)],
             barks=[tb + 0.3 * k for k in range(4)], bin=SC['trash'][0] + np.linalg.norm(T_B - T_A) / 1.25 + 0.4,
             cuts=[SC[s][0] for s in ORDER[1:]])
    mus, sfx = music.make(TOTAL, M)
    n = mus.shape[1]; v = vo[:n]
    k = int(0.3 * MSR)
    act = np.convolve((np.abs(v) > 0.015).astype(float), np.ones(k) / k, 'same')
    duck_ = 1 - 0.45 * np.clip(act * 4, 0, 1)
    rms = lambda x: np.sqrt(np.mean(x[np.abs(x) > 1e-4] ** 2))
    mus *= 0.04 / rms(mus)
    mix = v[None] * 1.05 + mus * duck_ + sfx * (1 - 0.35 * np.clip(act * 4, 0, 1))
    mix *= 0.9 / np.percentile(np.abs(mix), 99.98)
    ax = np.abs(mix); mix = np.sign(mix) * np.where(ax < 0.8, ax, 0.8 + 0.18 * np.tanh((ax - 0.8) / 0.18))
    fi = int(0.02 * MSR); mix[:, :fi] *= np.linspace(0, 1, fi); mix[:, -fi:] *= np.linspace(1, 0, fi)
    print('rms voice/music/sfx', round(rms(v), 4), round(rms(mus * duck_), 4), round(rms(sfx), 4))
    sf.write(f'{BASE}/mix.wav', mix.T.astype(np.float32), MSR)
    spf = SR // FPS; out = {}
    for sp, x in spk.items():
        mo_ = np.array([np.sqrt(np.mean(x[f * spf:(f + 1) * spf] ** 2)) for f in range(NF + 2)])
        out[sp] = np.convolve(np.clip(mo_ / 0.06, 0, 1), [0.25, 0.5, 0.25], 'same')
    np.savez(f'{BASE}/mouth.npz', **out)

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
    if c['sp'] in ('F', 'M'):
        tag = 'HER' if c['sp'] == 'F' else 'THE GOOD BOY'; tw = font(38).getlength(tag) / 2 + 34
        d.rounded_rectangle((540 - tw, y0 - 125, 540 + tw, y0 - 70), 28, fill=(215, 70, 130) if c['sp'] == 'F' else (225, 150, 40))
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

def fit(txt, sz):
    while sz > 40 and font(sz).getlength(txt) > 960: sz -= 2
    return sz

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

CARDS = {'ears': 'MONDAY 7:02 AM'}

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
    tcr = L[8]['end'] + 2.4
    if s == 'wave' and tm > tcr - 0.12:
        img = Image.blend(img, Image.new('RGB', img.size, (255, 246, 232)), min(1.0, (tm - tcr + 0.12) / 0.2) * 0.85)
    d = ImageDraw.Draw(img)
    if s == 'hook':
        sc = 1 + 0.18 * max(0, 1 - (tm - 0.05) / 0.2) if tm > 0.05 else 1.18
        big(d, 250, 'WHAT IF EVERY MAN', fit('WHAT IF EVERY MAN', int(84 * sc))); big(d, 352, 'BECAME A GOOD BOY?', fit('BECAME A GOOD BOY?', int(90 * sc)), (255, 222, 0))
    elif s in CARDS:
        card(img, CARDS[s], lt)
    caption(img, tm)
    return img

def init():
    z = np.load(f'{BASE}/mouth.npz')
    for k in z.files: MOUTHS[k] = z[k]
def frame_bytes(f): return frame(f).tobytes()

if __name__ == '__main__':
    print('total', round(TOTAL, 2), {k: [round(a, 2) for a in v] for k, v in SC.items()})
    if not os.path.exists(f'{BASE}/mouth.npz') or 'audio' in sys.argv or (len(sys.argv) > 1 and sys.argv[1] != 'preview'):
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
