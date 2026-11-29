"""Score + SFX for 'What your dog does when you leave' — real piano samples (Salamander Grand, CC BY 3.0)."""
import glob, os, re
import numpy as np, soundfile as sf

SR = 44100
rs = np.random.RandomState(7)
SAMPDIR = os.environ.get('SAMPLES_DIR', os.path.expanduser('~/.cache/shorts/samples/salamander'))
PC = {'C': 0, 'Cs': 1, 'D': 2, 'Ds': 3, 'E': 4, 'F': 5, 'Fs': 6, 'G': 7, 'Gs': 8, 'A': 9, 'As': 10, 'B': 11}

def bandpass(x, lo=0, hi=None):
    X = np.fft.rfft(x, axis=-1); f = np.fft.rfftfreq(x.shape[-1], 1 / SR); g = np.ones_like(f)
    if lo > 0: g *= 1 / (1 + (lo / np.maximum(f, 1)) ** 4)
    if hi: g *= 1 / (1 + (f / hi) ** 4)
    return np.fft.irfft(X * g, x.shape[-1], axis=-1)

def fftconv(a, b):
    n = len(a) + len(b); N = 1 << int(np.ceil(np.log2(n)))
    return np.fft.irfft(np.fft.rfft(a, N) * np.fft.rfft(b, N), N)[:n]

_S = {}
def _load():
    if _S: return
    for p in glob.glob(f'{SAMPDIR}/*.mp3'):
        m = re.match(r'([A-G]s?)(\d)', os.path.basename(p))
        if not m: continue
        midi = 12 * (int(m.group(2)) + 1) + PC[m.group(1)]
        a, sr = sf.read(p, always_2d=True); a = a.T.astype(float)
        if sr != SR: a = np.array([np.interp(np.arange(0, a.shape[1] - 1, sr / SR), np.arange(a.shape[1]), c) for c in a])
        a = a[:, :int(6 * SR)]
        _S[midi] = a / (np.abs(a).max() + 1e-9)

_pc = {}
def piano(n, vel=0.7, dur=2.0):
    key = (n, round(vel, 1), round(dur, 2))
    if key in _pc: return _pc[key]
    _load()
    s = min(_S, key=lambda k: abs(k - n)); x = _S[s]
    r = 2 ** ((n - s) / 12)
    idx = np.arange(0, min(x.shape[1] - 1, int((dur + 0.6) * SR * r)), r)
    y = np.array([np.interp(idx, np.arange(x.shape[1]), c) for c in x])
    y = bandpass(y, 0, 1200 + 9000 * vel ** 1.5)
    t = np.arange(y.shape[1]) / SR
    env = np.where(t < dur, 1.0, np.exp(-(t - dur) / 0.12))
    out = y * env * vel ** 1.3
    _pc[key] = out
    return out

class Bus:
    def __init__(s, n): s.x = np.zeros((2, n))
    def add(s, t0, y, vol=1.0, pan=0.0):
        y = np.atleast_2d(y)
        if y.shape[0] == 1: y = np.vstack([y, y])
        i = int(round(t0 * SR)); n = s.x.shape[1]
        if i >= n: return
        if i < 0: y = y[:, -i:]; i = 0
        y = y[:, :n - i]; a = (np.clip(pan, -1, 1) + 1) * np.pi / 4
        s.x[0, i:i + y.shape[1]] += y[0] * vol * np.cos(a) * 1.414
        s.x[1, i:i + y.shape[1]] += y[1] * vol * np.sin(a) * 1.414

def ar(d): return np.arange(int(d * SR)) / SR
def kick(dur=0.45, tail=8.0):
    x = ar(dur); f = 48 + 120 * np.exp(-x * 30)
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-x * tail) + rs.randn(len(x)) * np.exp(-x * 350) * 0.2
    return np.tanh(y * 1.6) * 0.85
def rim():
    x = ar(0.12); y = bandpass(rs.randn(len(x)), 1500, 7000) * np.exp(-x * 45) + np.sin(2 * np.pi * 1700 * x) * np.exp(-x * 60) * 0.6
    return y / np.abs(y).max()
def snare():
    x = ar(0.3); nz = bandpass(rs.randn(len(x)), 1200, 8000) * np.exp(-x * 16); nz /= np.abs(nz).max()
    return nz * 0.75 + np.sin(2 * np.pi * 190 * x) * np.exp(-x * 25) * 0.5
def hat(open_=False):
    x = ar(0.35 if open_ else 0.07); y = bandpass(rs.randn(len(x)), 7500, 17000) * np.exp(-x * (10 if open_ else 65))
    return y / np.abs(y).max()
def bass(n, dur):
    f = 440 * 2 ** ((n - 69) / 12); x = ar(dur + 0.05)
    y = 0.9 * np.sin(2 * np.pi * f * x) + sum(np.sin(2 * np.pi * f * k * x) / k * np.exp(-x * (5 + 2 * k)) for k in range(2, 7))
    return np.tanh(y * np.minimum(1, x / 0.004) * np.clip((dur + 0.05 - x) / 0.05, 0, 1) * (0.6 + 0.4 * np.exp(-x * 9)) * 1.3) * 0.8
def noise_burst(d, lo, hi, dec):
    x = ar(d); y = bandpass(rs.randn(len(x)), lo, hi) * np.exp(-x * dec); return y / (np.abs(y).max() + 1e-9)
def whoosh(d=0.55):
    x = ar(d); nz = rs.randn(len(x)); p = x / d
    y = (bandpass(nz, 300, 1400) * (1 - p) + bandpass(nz, 1400, 7000) * p) * np.sin(np.pi * p) ** 2
    return y / np.abs(y).max()

def chord(bus, t, notes, vel, dur, spread=0.012, pan=0.0, send=None, sv=0.2):
    for k, n in enumerate(notes):
        y = piano(n, vel * rs.uniform(0.92, 1.0), dur)
        bus.add(t + k * spread, y, 1.0, pan);
        if send is not None: send.add(t + k * spread, y, sv, pan)

def make(total, M):
    n = int(total * SR) + SR
    mus, send, sfx = Bus(n), Bus(n), Bus(n)
    # ---------- sneaky mischief groove (D minor, 116 bpm) ----------
    beat = 60 / 116; t_end = M['wait']
    prog = [(38, [62, 65, 69]), (38, [62, 65, 69]), (34, [62, 65, 70]), (33, [61, 64, 69])]   # Dm Dm Bb A
    sneak = [74, None, 72, None, 74, 77, 76, None]  # tiptoe melody (8ths)
    b = 0
    while b * 4 * beat < t_end:
        tb = b * 4 * beat; root, ch = prog[b % 4]
        for e in range(8):
            t = tb + e * beat / 2 + (0.03 * beat if e % 2 else 0)
            if t >= t_end: break
            if e % 2 == 1: chord(mus, t, ch, 0.42, 0.09, 0.004, 0.1, send, 0.15)     # staccato off-beat stabs
            if e in (0, 3, 4, 6): mus.add(t, bass(root + (0 if e != 6 else 7), beat * 0.4), 0.35)
            nn = sneak[e] if b % 2 == 0 else ([74, None, 73, None, 72, None, 70, 69][e])
            if nn and b >= 1: y = piano(nn, 0.55, 0.12); mus.add(t, y, 0.9, 0.3); send.add(t, y, 0.2)
            mus.add(t, hat(), 0.05 if e % 2 else 0.08, 0.35)
        for kb in (0, 2):
            if tb + kb * beat < t_end: mus.add(tb + kb * beat, kick(), 0.45)
        for sb in (1, 3):
            if tb + sb * beat < t_end: mus.add(tb + sb * beat, rim(), 0.18, -0.2)
        b += 1
    # stinger on "Not today!"
    t = M['bark']; chord(mus, t, [50, 57, 62, 65, 69], 0.9, 0.5, 0.0, 0, send, 0.4); mus.add(t, kick(0.8, 4), 0.7); mus.add(t, snare(), 0.35)
    # ---------- waiting: slow sad piano (F major / D minor, 66 bpm) ----------
    bb = 60 / 66; t = M['wait'] + 0.1; k = 0
    wprog = [(41, [57, 60, 65], 72), (38, [57, 62, 65], 69), (34, [58, 62, 65], 70), (36, [55, 60, 64], 67)]
    while t < M['open'] - 0.2:
        root, ch, mel = wprog[k % 4]
        mus.add(t, piano(root, 0.5, 2.6), 0.9, -0.2); mus.add(t, piano(root + 12, 0.4, 2.6), 0.6, -0.1)
        for e, idx in enumerate((0, 1, 2, 1)):
            te = t + e * bb * 0.5
            if te < M['open'] - 0.2: y = piano(ch[idx] + 12, 0.38, 0.8); mus.add(te, y, 0.7, 0.15); send.add(te, y, 0.3)
        y = piano(mel + 12, 0.55, 1.6); mus.add(t + bb, y, 0.8, 0.2); send.add(t + bb, y, 0.35)
        t += 2 * bb; k += 1
    # ---------- door opens: glissando into joyful groove (F major, 126 bpm) ----------
    to = M['open']
    for i, nn in enumerate([65, 67, 69, 72, 74, 77, 79, 81, 84]):
        y = piano(nn, 0.5 + 0.04 * i, 0.3); mus.add(to - 0.45 + i * 0.05, y, 0.7, 0.3); send.add(to - 0.45 + i * 0.05, y, 0.3)
    beat = 60 / 126; jprog = [(41, [65, 69, 72]), (36, [64, 67, 72]), (38, [65, 69, 74]), (34, [65, 70, 74])]
    jt = to; j_end = M['end_scene']; b = 0
    while jt + b * 4 * beat < j_end:
        tb = jt + b * 4 * beat; root, ch = jprog[b % 4]
        chord(mus, tb, ch, 0.7, beat * 1.4, 0.01, 0, send, 0.25)
        chord(mus, tb + 2.5 * beat, ch, 0.55, beat * 0.4, 0.008, 0, send, 0.2)
        for e in range(8):
            t = tb + e * beat / 2
            if t < j_end: mus.add(t, hat(), 0.07, 0.3)
        for kb in (0, 1.5, 2):
            if tb + kb * beat < j_end: mus.add(tb + kb * beat, kick(), 0.5)
        for sb in (1, 3):
            if tb + sb * beat < j_end: mus.add(tb + sb * beat, snare(), 0.25, -0.1)
        for bt, iv in ((0, 0), (1, 12), (2, 7), (3, 12)):
            if tb + bt * beat < j_end: mus.add(tb + bt * beat, bass(root + iv, beat * 0.6), 0.32)
        b += 1
    # ---------- ending: tender piano, then the loop shot ----------
    te = M['end_scene'] + 0.1
    for k, (root, ch, mel) in enumerate([(41, [57, 60, 65], 77), (36, [55, 60, 64], 76), (38, [57, 62, 65], 74), (34, [58, 62, 65], 72)]):
        t = te + k * 1.9
        if t > total - 0.5: break
        mus.add(t, piano(root, 0.5, 2.0), 0.9, -0.2)
        chord(mus, t + 0.05, [c + 12 for c in ch], 0.4, 1.8, 0.06, 0.1, send, 0.35)
        y = piano(mel, 0.5, 1.6); mus.add(t + 0.5, y, 0.7, 0.2); send.add(t + 0.5, y, 0.4)
    # ---------- sound effects ----------
    def door_close(t):
        sfx.add(t, noise_burst(0.35, 40, 400, 14), 0.5, 0.2); sfx.add(t, np.sin(2 * np.pi * 62 * ar(0.3)) * np.exp(-ar(0.3) * 14), 0.5, 0.2)
        sfx.add(t + 0.07, noise_burst(0.04, 2500, 9000, 150), 0.12, 0.25)
    for t in M['door_close']: door_close(t)
    sfx.add(M['open'] - 0.15, noise_burst(0.05, 2500, 9000, 120), 0.12, 0.25)
    sfx.add(M['open'] - 0.05, whoosh(0.6), 0.08, 0.3)
    for t in M['cuts']:
        w = whoosh(0.5); h = len(w) // 2
        sfx.add(t - 0.25, w[:h], 0.13, -0.5); sfx.add(t - 0.25 + h / SR, w[h:], 0.13, 0.5)
    for t in M['thumps']: sfx.add(t, noise_burst(0.25, 60, 700, 16), 0.32, -0.3)
    for t in M['paws']: sfx.add(t, noise_burst(0.025, 1800, 7000, 220), rs.uniform(0.04, 0.07), rs.uniform(-0.3, 0.3))
    for t in M['ticks']: sfx.add(t, noise_burst(0.02, 2500, 8000, 300), 0.05, 0.4)
    for t in M['cars']:
        d = 2.4; x = ar(d); p = x / d; nz = rs.randn(len(x))
        car = (bandpass(nz, 60, 500) * (1 - p) + bandpass(nz, 150, 1200) * p) * np.exp(-((p - 0.5) / 0.22) ** 2)
        car /= np.abs(car).max(); h = len(car) // 2
        sfx.add(t - d / 2, car[:h], 0.22, -0.7); sfx.add(t, car[h:], 0.22, 0.6)
    sfx.add(0, np.vstack([bandpass(rs.randn(n), 80, 400)] * 2) / 60, 1.0)   # room tone
    # ---------- reverb ----------
    rev = np.zeros((2, n)); d = 2.0; x = ar(d)
    for c in range(2):
        ir = bandpass(rs.randn(len(x)), 200, 7000) * np.exp(-x * 6.9 / d); ir[:int(0.012 * SR)] = 0
        ir /= np.sqrt(np.sum(ir ** 2)); rev[c] = fftconv(send.x[c], ir)[:n]
    music = mus.x + rev * 0.8
    m = int(total * SR)
    return music[:, :m], sfx.x[:, :m]
