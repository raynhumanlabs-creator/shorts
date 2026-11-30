"""Tiny low-poly software 3D renderer (numpy + numba z-buffer, flat shading, fog)."""
import math
from numba import njit

@njit(cache=True)
def _raster(X, Y, IZ, CL, img, zbuf):
    """per-pixel depth test (1/z, larger = nearer); flat colour per triangle"""
    H, W = zbuf.shape
    for t in range(X.shape[0]):
        x0, x1, x2 = X[t, 0], X[t, 1], X[t, 2]; y0, y1, y2 = Y[t, 0], Y[t, 1], Y[t, 2]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-9: continue
        ia = 1.0 / area
        xa = max(0, int(min(x0, x1, x2))); xb = min(W - 1, int(max(x0, x1, x2)) + 1)
        ya = max(0, int(min(y0, y1, y2))); yb = min(H - 1, int(max(y0, y1, y2)) + 1)
        z0, z1, z2 = IZ[t, 0], IZ[t, 1], IZ[t, 2]
        r, g, b = CL[t, 0], CL[t, 1], CL[t, 2]
        for py in range(ya, yb + 1):
            fy = py + 0.5
            for px in range(xa, xb + 1):
                fx = px + 0.5
                w0 = ((x1 - fx) * (y2 - fy) - (x2 - fx) * (y1 - fy)) * ia
                w1 = ((x2 - fx) * (y0 - fy) - (x0 - fx) * (y2 - fy)) * ia
                w2 = 1.0 - w0 - w1
                if w0 < 0 or w1 < 0 or w2 < 0: continue
                iz = w0 * z0 + w1 * z1 + w2 * z2
                if iz > zbuf[py, px]:
                    zbuf[py, px] = iz
                    img[py, px, 0] = r; img[py, px, 1] = g; img[py, px, 2] = b
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ---------- matrices ----------
def T(x, y, z):
    m = np.eye(4); m[:3, 3] = (x, y, z); return m
def S(x, y=None, z=None):
    if y is None: y = z = x
    return np.diag([x, y, z, 1.0])
def Rx(a):
    c, s = math.cos(a), math.sin(a); m = np.eye(4); m[1, 1] = c; m[1, 2] = -s; m[2, 1] = s; m[2, 2] = c; return m
def Ry(a):
    c, s = math.cos(a), math.sin(a); m = np.eye(4); m[0, 0] = c; m[0, 2] = s; m[2, 0] = -s; m[2, 2] = c; return m
def Rz(a):
    c, s = math.cos(a), math.sin(a); m = np.eye(4); m[0, 0] = c; m[0, 1] = -s; m[1, 0] = s; m[1, 1] = c; return m
def C(*ms):
    r = np.eye(4)
    for m in ms: r = r @ m
    return r

# ---------- meshes ----------
def mk(V, F, seed=0):
    V = np.array(V, float); F = np.array(F, int)
    c = V.mean(0)
    for i, f in enumerate(F):
        a, b, cc = V[f]
        n = np.cross(b - a, cc - a)
        if np.dot(n, (a + b + cc) / 3 - c) < 0: F[i] = [f[0], f[2], f[1]]
    J = np.random.RandomState(len(V) * 7 + len(F) + seed).uniform(-1, 1, len(F))
    return V, F, J

def _box():
    V = [((i >> 2) - 0.5, ((i >> 1) & 1) - 0.5, (i & 1) - 0.5) for i in range(8)]
    Q = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    F = []
    for a, b, c, d in Q: F += [(a, b, c), (a, c, d)]
    return mk(V, F)
BOX = _box()

def _ico(sub=0, seed=0):
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
         [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(sub):
        cache = {}; NF = []
        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = V[a] + V[b]; V.append(m / np.linalg.norm(m)); cache[k] = len(V) - 1
            return cache[k]
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            NF += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        F = NF
    rs = np.random.RandomState(11 + seed)
    V = [v * (1 + rs.uniform(-0.06, 0.06)) for v in V]
    return mk(V, F, seed)
ICO0 = _ico(0); ICO1 = _ico(1, 1)

def _cyl(n=6):
    V = [(math.cos(2 * math.pi * i / n), 0, math.sin(2 * math.pi * i / n)) for i in range(n)]
    V += [(x, 1, z) for x, _, z in V] + [(0, 0, 0), (0, 1, 0)]
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [(i, j, n + j), (i, n + j, n + i), (2 * n, j, i), (2 * n + 1, n + i, n + j)]
    return mk(V, F)
CYL6 = _cyl(6); CYL8 = _cyl(8); CYL5 = _cyl(5)

def _cone(n=6):
    V = [(math.cos(2 * math.pi * i / n), 0, math.sin(2 * math.pi * i / n)) for i in range(n)] + [(0, 1, 0), (0, 0, 0)]
    F = []
    for i in range(n):
        j = (i + 1) % n; F += [(i, j, n), (n + 1, j, i)]
    return mk(V, F)
CONE6 = _cone(6); CONE5 = _cone(5)

def _prism():
    V = [(-.5, 0, -.5), (.5, 0, -.5), (.5, 0, .5), (-.5, 0, .5), (-.5, 1, 0), (.5, 1, 0)]
    F = [(0, 1, 2), (0, 2, 3), (0, 1, 5), (0, 5, 4), (3, 2, 5), (3, 5, 4), (0, 3, 4), (1, 2, 5)]
    return mk(V, F)
PRISM = _prism()

def grid(xs, zs, Y, colf):
    """xs (nx,), zs (nz,), Y (nz,nx) heights; returns tris (m,3,3), colors (m,3)"""
    X, Z = np.meshgrid(xs, zs)
    P = np.stack([X, Y, Z], -1)
    a = P[:-1, :-1]; b = P[:-1, 1:]; c = P[1:, 1:]; d = P[1:, :-1]
    t1 = np.stack([a, b, c], -2).reshape(-1, 3, 3)
    t2 = np.stack([a, c, d], -2).reshape(-1, 3, 3)
    Tr = np.concatenate([t1, t2])
    return Tr, colf(Tr.mean(1))

# ---------- frame accumulator ----------
class Frame:
    def __init__(s):
        s.T = [[] for _ in range(5)]; s.C = [[] for _ in range(5)]; s.K = [[] for _ in range(5)]; s.E = [[] for _ in range(5)]; s.B = [[] for _ in range(5)]
    def mesh(s, m, M, col, layer=4, jit=0.07, cull=True, emit=False, bias=0.0):
        V, F, J = m
        s.B[layer].append(np.full(len(F), bias))
        Vw = V @ M[:3, :3].T + M[:3, 3]
        s.T[layer].append(Vw[F])
        s.C[layer].append(np.asarray(col, float)[None, :] * (1 + J[:, None] * jit))
        s.K[layer].append(np.full(len(F), cull)); s.E[layer].append(np.full(len(F), emit))
    def tris(s, Tr, Cl, layer=0, cull=False, bias=0.0):
        s.B[layer].append(np.full(len(Tr), bias)); s.T[layer].append(Tr); s.C[layer].append(np.asarray(Cl, float)); s.K[layer].append(np.full(len(Tr), cull)); s.E[layer].append(np.full(len(Tr), False))

def sky_column(stops, n):
    """stops: list of (pos 0..1, color)"""
    y = np.linspace(0, 1, n)
    out = np.zeros((n, 3))
    ps = [p for p, _ in stops]; cs = np.array([c for _, c in stops], float)
    for k in range(3): out[:, k] = np.interp(y, ps, cs[:, k])
    return out

def render(fr, cam, env, W, H, ss=2, dof=None):
    W2, H2 = W * ss, H * ss
    pos = np.array(cam['pos'], float); tgt = np.array(cam['tgt'], float)
    fw = tgt - pos; fw /= np.linalg.norm(fw)
    rt = np.cross([0, 1, 0], fw); rt /= np.linalg.norm(rt)
    up = np.cross(fw, rt)
    fpx = (H2 / 2) / math.tan(math.radians(cam.get('fov', 50)) / 2)
    # sky, positioned relative to horizon
    ff = np.array([fw[0], 0, fw[2]]); ff /= np.linalg.norm(ff)
    hy = H2 / 2 - fpx * (ff @ up) / (ff @ fw)
    if env.get('bg') is not None:
        img = Image.new('RGB', (W2, H2), env['bg'])
    else:
        n = 256
        col = sky_column(env['sky'], n)
        rows = np.clip((np.arange(H2) / max(1, hy)), 0, 1)
        idx = (rows * (n - 1)).astype(int)
        colimg = col[idx].astype(np.uint8)[:, None, :]
        img = Image.fromarray(colimg).resize((W2, H2), Image.NEAREST) if False else Image.fromarray(np.repeat(colimg, 1, 1)).resize((W2, H2))
    d = ImageDraw.Draw(img)
    # sun
    if env.get('sun_disc') is not None:
        sd = np.array(env['sun_disc'][0], float); sd /= np.linalg.norm(sd)
        if sd @ fw > 0:
            sx = W2 / 2 + fpx * (sd @ rt) / (sd @ fw); sy = H2 / 2 - fpx * (sd @ up) / (sd @ fw)
            r0 = env['sun_disc'][1] * ss; sc = np.array(env['sun_disc'][2]); hc = np.array(env['sky'][-1][1])
            for k in range(6, 0, -1):
                rr = r0 * (1 + k * 0.55); cc = hc + (sc - hc) * (0.12 * (7 - k))
                d.ellipse((sx - rr, sy - rr, sx + rr, sy + rr), fill=tuple(int(v) for v in cc))
            d.ellipse((sx - r0, sy - r0, sx + r0, sy + r0), fill=tuple(int(v) for v in sc))
    if env.get('under') is not None and hy < H2 - 2:
        d.rectangle((0, max(0, hy - 2), W2, H2), fill=tuple(int(v) for v in env['under']))
    L = np.array(env.get('light', (0.4, 0.8, -0.4)), float); L /= np.linalg.norm(L)
    lc = np.array(env.get('lcol', (1, 1, 1)), float)
    amb = env.get('amb', 0.45); dif = env.get('dif', 0.65)
    fog = np.array(env.get('fog', (200, 200, 220)), float); dens = env.get('dens', 0.0)
    skyamb = np.array(env.get('skyamb', (0.0, 0.0, 0.0)), float)
    batches = []
    for layer in range(len(fr.T)):
        if not fr.T[layer]: continue
        Tr = np.concatenate(fr.T[layer]); Cl = np.concatenate(fr.C[layer]); K = np.concatenate(fr.K[layer]); Em = np.concatenate(fr.E[layer]); Bi = np.concatenate(fr.B[layer])
        nrm = np.cross(Tr[:, 1] - Tr[:, 0], Tr[:, 2] - Tr[:, 0])
        nrm /= (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12)
        facing = np.einsum('ij,ij->i', nrm, pos - Tr[:, 0]) > 0
        vis = facing | ~K
        nrm = np.where(facing[:, None], nrm, -nrm)
        V = Tr - pos
        X = V @ rt; Y = V @ up; Z = V @ fw
        keep = vis & (Z.min(1) > 0.06)
        xs = W2 / 2 + fpx * X / np.maximum(Z, 1e-3); ys = H2 / 2 - fpx * Y / np.maximum(Z, 1e-3)
        keep &= ~((xs.max(1) < 0) | (xs.min(1) > W2) | (ys.max(1) < 0) | (ys.min(1) > H2))
        area = np.abs((xs[:, 1] - xs[:, 0]) * (ys[:, 2] - ys[:, 0]) - (xs[:, 2] - xs[:, 0]) * (ys[:, 1] - ys[:, 0]))
        keep &= area > 0.4
        idx = np.where(keep)[0]
        if not len(idx): continue
        lam = np.clip(nrm[idx] @ L, 0, 1)
        sh = amb + dif * lam
        col = Cl[idx] * sh[:, None] * lc[None] + Cl[idx] * skyamb[None] * (0.5 + 0.5 * nrm[idx, 1:2])
        if dens > 0:
            dist = np.linalg.norm(Tr[idx].mean(1) - pos, axis=1)
            f = (1 - np.exp(-(dist * dens) ** 1.25))[:, None]
            f = f * np.where(Em[idx], 0.35, 1.0)[:, None]
            col = np.where(Em[idx][:, None], Cl[idx], col)
            col = col * (1 - f) + fog[None] * f
        else:
            col = np.where(Em[idx][:, None], Cl[idx], col)
        col = np.clip(col, 0, 255)
        batches.append((xs[idx], ys[idx], Z[idx], col))
    base = np.asarray(img, dtype=np.float32).copy()
    zbuf = np.zeros((H2, W2))
    if batches:
        X = np.concatenate([q[0] for q in batches]); Y = np.concatenate([q[1] for q in batches])
        Zs = np.concatenate([q[2] for q in batches]); CL = np.concatenate([q[3] for q in batches]).astype(np.float32)
        _raster(X, Y, 1.0 / np.maximum(Zs, 1e-4), CL, base, zbuf)
    out = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    if dof:
        zs, rad = dof
        depth = np.where(zbuf > 0, 1.0 / np.maximum(zbuf, 1e-9), 1e9)
        blur = np.asarray(out.filter(ImageFilter.GaussianBlur(rad * ss)), dtype=np.float32)
        m = np.clip((depth - zs) / (0.25 * zs), 0, 1)
        m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2 * ss)), dtype=np.float32)[..., None] / 255
        out = Image.fromarray(np.clip(np.asarray(out, dtype=np.float32) * (1 - m) + blur * m, 0, 255).astype(np.uint8))
    img = out
    return img.reduce(ss) if ss > 1 else img
