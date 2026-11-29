"""Synthesised score + sound design for 'In this town' (44.1 kHz stereo)."""
import numpy as np

SR = 44100
rs = np.random.RandomState(42)

def mtof(n): return 440.0 * 2 ** ((n - 69) / 12)

def bandpass(x, lo=0, hi=None):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR)
    g = np.ones_like(f)
    if lo > 0: g *= 1 / (1 + (lo / np.maximum(f, 1)) ** 4)
    if hi: g *= 1 / (1 + (f / hi) ** 4)
    return np.fft.irfft(X * g, len(x))

def fftconv(a, b):
    n = len(a) + len(b); N = 1 << int(np.ceil(np.log2(n)))
    return np.fft.irfft(np.fft.rfft(a, N) * np.fft.rfft(b, N), N)[:n]

class Bus:
    def __init__(s, n): s.x = np.zeros((2, n))
    def add(s, t0, y, vol=1.0, pan=0.0):
        i = int(round(t0 * SR)); n = s.x.shape[1]
        if i >= n or len(y) == 0: return
        if i < 0: y = y[-i:]; i = 0
        y = y[:n - i]; a = (np.clip(pan, -1, 1) + 1) * np.pi / 4
        s.x[0, i:i + len(y)] += y * vol * np.cos(a) * 1.414
        s.x[1, i:i + len(y)] += y * vol * np.sin(a) * 1.414

# ---------------- instruments ----------------
def ar(d): return np.arange(int(d * SR)) / SR

def kick(dur=0.5, tail=7.0):
    x = ar(dur); f = 45 + 135 * np.exp(-x * 28)
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-x * tail)
    y += rs.randn(len(x)) * np.exp(-x * 320) * 0.25
    return np.tanh(y * 1.7) * 0.9

def snare():
    x = ar(0.35)
    nz = bandpass(rs.randn(len(x)), 1200, 8000) * np.exp(-x * 15); nz /= np.abs(nz).max()
    tone = np.sin(2 * np.pi * 190 * x) * np.exp(-x * 25) + 0.5 * np.sin(2 * np.pi * 330 * x) * np.exp(-x * 30)
    return nz * 0.75 + tone * 0.5

def hat(open_=False):
    x = ar(0.45 if open_ else 0.08)
    y = bandpass(rs.randn(len(x)), 7000, 17000) * np.exp(-x * (9 if open_ else 60))
    return y / np.abs(y).max()

def crash(d=2.8):
    x = ar(d); y = bandpass(rs.randn(len(x)), 3000, 16000) * np.exp(-x * 1.7)
    return y / np.abs(y).max()

def bass(n, dur):
    f = mtof(n); x = ar(dur + 0.06)
    y = 0.9 * np.sin(2 * np.pi * f * x)
    for k in range(2, 9): y += np.sin(2 * np.pi * f * k * x) / k * np.exp(-x * (4 + 2 * k)) * 0.9
    env = np.minimum(1, x / 0.004) * (0.65 + 0.35 * np.exp(-x * 8)) * np.clip((dur + 0.06 - x) / 0.06, 0, 1)
    return np.tanh(y * env * 1.3) * 0.8

def ep(n, dur, vel=1.0):
    f = mtof(n); x = ar(dur + 1.0)
    I = (1.5 * np.exp(-x * 6) + 0.35) * (0.6 + 0.4 * vel)
    y = np.sin(2 * np.pi * f * x + I * np.sin(2 * np.pi * f * x)) * np.exp(-x * 0.9)
    y += 0.12 * np.sin(2 * np.pi * 2 * f * x) * np.exp(-x * 3)
    env = np.where(x < dur, 1.0, np.exp(-(x - dur) * 6)) * np.minimum(1, x / 0.003)
    return y * env * vel

def mallet(n, vel=1.0):
    f = mtof(n); x = ar(1.3)
    y = np.sin(2 * np.pi * f * x) * np.exp(-x * 4.5) + 0.35 * np.sin(2 * np.pi * 3.93 * f * x) * np.exp(-x * 12) \
        + 0.1 * np.sin(2 * np.pi * 9.2 * f * x) * np.exp(-x * 30)
    return y * np.minimum(1, x / 0.002) * vel

def bell(n, vel=1.0):
    f = mtof(n); x = ar(3.0)
    y = np.sin(2 * np.pi * f * x + 1.6 * np.exp(-x * 2.5) * np.sin(2 * np.pi * 3.5 * f * x)) * np.exp(-x * 1.3)
    return y * np.minimum(1, x / 0.002) * vel

_pc = {}
def piano(n, vel=0.7, dur=3.5):
    key = (n, round(vel, 2), round(dur, 1))
    if key in _pc: return _pc[key]
    f = mtof(n); x = ar(dur); y = np.zeros(len(x)); B = 0.0004; br = 0.6 + 0.6 * vel
    for k in range(1, 11):
        fk = k * f * np.sqrt(1 + B * k * k)
        if fk > 11000: break
        amp = (1 / k ** 1.2) * np.exp(-(k - 1) * (0.35 / br))
        dec = 0.45 + 0.22 * k + max(0, n - 50) * 0.025
        for det in (-0.0007, 0.0007):
            y += 0.5 * amp * np.sin(2 * np.pi * fk * (1 + det) * x + k) * np.exp(-x * dec)
    h = int(0.03 * SR); y[:h] += bandpass(rs.randn(h), 900, 6000) * np.exp(-np.arange(h) / SR * 180) * 0.03 * vel
    out = y * np.minimum(1, x / 0.002) * np.clip((dur - x) / 0.3, 0, 1) * vel
    _pc[key] = out; return out

def strings(notes, dur, vel=1.0, att=1.2, rel=1.6):
    x = ar(dur + rel); y = np.zeros(len(x)); vib = 1 + 0.0022 * np.sin(2 * np.pi * 5.1 * x)
    for n in notes:
        f = mtof(n)
        for det in (-0.0028, 0.0, 0.0033):
            ph = 2 * np.pi * np.cumsum(f * (1 + det) * vib) / SR + rs.uniform(0, 6.28)
            for k in range(1, int(min(12, 3200 / f)) + 1): y += np.sin(k * ph) / k * np.exp(-k * 0.14)
    env = np.clip(x / att, 0, 1) ** 1.5 * np.where(x < dur, 1.0, np.exp(-(x - dur) * 3 / rel))
    return bandpass(y, 110, 3200) * env * vel / (len(notes) * 3)

def whoosh(d=0.7):
    x = ar(d); nz = rs.randn(len(x)); p = x / d
    y = (bandpass(nz, 300, 1400) * (1 - p) + bandpass(nz, 1400, 7000) * p) * np.sin(np.pi * p) ** 2
    return y / np.abs(y).max()

def bark(f0, dur=None):
    dur = dur or rs.uniform(0.11, 0.2); x = ar(dur)
    f = f0 * (1 + 0.5 * np.exp(-x * 30)) * (1 - 0.25 * x / dur)
    ph = np.cumsum(2 * np.pi * f / SR)
    y = sum(np.sin(k * ph) / k ** 0.9 for k in range(1, 9)) + 0.6 * rs.randn(len(x))
    y = bandpass(np.pad(y, (0, 512)), 250, 3500)[:len(x)]
    y *= (1 - np.exp(-x * 300)) * np.exp(-x * 5 / dur)
    return y / (np.abs(y).max() + 1e-9)

# ---------------- arrangement ----------------
G_CH = [((53, 57, 60, 64), 41), ((52, 55, 60, 62), 40), ((50, 53, 57, 60), 38), ((46, 50, 53, 57), 34)]  # Fmaj7 C/E Dm7 Bbmaj7
MOT_A = [(0, 72), (0.75, 69), (1.5, 72), (2, 74), (2.5, 72), (3, 69), (4, 67), (4.75, 64), (5.5, 67), (6, 69), (7, 67)]
MOT_B = [(0, 69), (0.75, 65), (1.5, 69), (2, 72), (2.5, 74), (3, 72), (4, 70), (4.5, 69), (5, 67), (6, 65), (7, 67)]
CH = {'Am': (45, [57, 60, 64]), 'F': (41, [57, 60, 65]), 'C': (48, [55, 60, 64]), 'G': (43, [55, 59, 62]),
      'E': (40, [56, 59, 64]), 'Dm': (38, [57, 62, 65])}
MEL_SAD = {'Am': [76, 72], 'F': [72, 69], 'C': [67, 72], 'G': [71, 74], 'E': [71, 68]}
MEL_WARM = {'F': [72, 77], 'C': [76, 72], 'G': [74, 79], 'Am': [72, 76], 'Dm': [74, 77]}

def make(total, M):
    n = int(total * SR) + SR
    drums, mel, ballad, send, sfx = Bus(n), Bus(n), Bus(n), Bus(n), Bus(n)
    SN = [snare() for _ in range(3)]; HC = [hat() for _ in range(4)]; HO = hat(True); K = kick()
    # ===== groove: 0 -> stop =====
    beat = 60 / 104; bar = 4 * beat; t_end = M['stop']
    kicks = []
    b = 0
    while b * bar < t_end:
        tb = b * bar; ch, root = G_CH[b % 4]
        ks = [0, 2.5] + ([1.75] if b % 2 else [3.5])
        for kb in ks:
            t = tb + kb * beat
            if t < t_end: drums.add(t, K, 0.85); kicks.append(t)
        for sb in (1, 3):
            t = tb + sb * beat
            if t < t_end: drums.add(t, SN[(b + sb) % 3], 0.42, 0.05); send.add(t, SN[0], 0.08)
        for e in range(8):
            t = tb + e * beat / 2 + (0.035 * beat if e % 2 else 0)
            if t >= t_end: break
            if e == 7 and b % 2 == 1: drums.add(t, HO, 0.12, 0.3)
            else: drums.add(t, HC[e % 4], 0.16 if e % 2 == 0 else 0.1, 0.3)
        for bt, iv, du in ((0, 0, 0.9), (1.5, 0, 0.35), (2, 0, 0.45), (2.75, 7, 0.25), (3.5, 12, 0.3)):
            t = tb + bt * beat
            if t < t_end: mel.add(t, bass(root + iv, du * beat), 0.5)
        if tb < t_end:
            for k, nn in enumerate(ch):
                y = ep(nn, 1.7 * beat, 0.8); mel.add(tb, y, 0.16, -0.4 + 0.25 * k); send.add(tb, y, 0.04)
                if tb + 2.5 * beat < t_end:
                    y2 = ep(nn, 0.8 * beat, 0.6); mel.add(tb + 2.5 * beat, y2, 0.12, -0.4 + 0.25 * k)
        if b >= 2:
            mot = MOT_A if b % 4 in (0, 1) else MOT_B; off = (b % 2) * 4
            for bt, nn in mot:
                if off <= bt < off + 4:
                    t = tb + (bt - off) * beat
                    if t < t_end:
                        y = mallet(nn + 12, 0.9); mel.add(t, y, 0.11, 0.25); send.add(t, y, 0.05)
        b += 1
    # sidechain the melodic bus to the kick
    tt = np.arange(n) / SR; sc = np.ones(n)
    for tk in kicks:
        i = int(tk * SR); j = min(n, i + int(0.35 * SR)); x = np.arange(j - i) / SR
        sc[i:j] = np.minimum(sc[i:j], 1 - 0.45 * np.exp(-x / 0.09))
    mel.x *= sc
    # impact at the very start + whooshes at cuts + crash on the cheer
    drums.add(0.0, kick(1.6, 2.2), 0.9); drums.add(0.0, crash(), 0.25); send.add(0.0, crash(), 0.1)
    for t in M['cuts']:
        w = whoosh(0.6); h = len(w) // 2
        sfx.add(t - 0.3, w[:h], 0.22, -0.6); sfx.add(t - 0.3 + h / SR, w[h:], 0.22, 0.6)
    tc = M['cheer']
    drums.add(tc, crash(), 0.35, 0.2); send.add(tc, crash(), 0.12)
    for k in range(4): drums.add(tc - 0.4 + k * 0.1, SN[k % 3], 0.25 + 0.05 * k)
    # tape stop into the sad section
    groove = drums.x + mel.x
    ts0 = t_end - 0.8; i0 = int(ts0 * SR); L = int(0.8 * SR)
    pos = np.cumsum(np.linspace(1, 0, L)); src = i0 + pos
    for c in range(2):
        seg = np.interp(src, np.arange(n), groove[c]) * np.linspace(1, 0.3, L)
        groove[c, i0:i0 + L] = seg; groove[c, i0 + L:] = 0
    # ===== ballad =====
    bb = 60 / 70; bar2 = 4 * bb
    def section(t0, t1, prog, mel_map, pv, sv, bells=False):
        t = t0; k = 0
        while t < t1 - 0.2:
            name = prog[k % len(prog)]; root, chord = CH[name]
            ballad.add(t, piano(root, 0.55), 0.5, -0.2); ballad.add(t, piano(root + 12, 0.45), 0.35, -0.1)
            tones = [c + 12 for c in chord] + [chord[0] + 24]
            for e, idx in enumerate((0, 1, 2, 3, 2, 1, 2, 3)):
                te = t + e * bb / 2
                if te >= t1: break
                y = piano(tones[idx], pv, 2.5); ballad.add(te, y, 0.32, 0.1 + 0.1 * (idx - 1.5)); send.add(te, y, 0.08)
            for j, mn in enumerate(mel_map.get(name, [])):
                te = t + j * 2 * bb
                if te < t1:
                    y = piano(mn, min(1, pv + 0.25), 3.0); ballad.add(te, y, 0.4, 0.15); send.add(te, y, 0.12)
                    if bells: yb = bell(mn + 12, 0.5); ballad.add(te, yb, 0.08, 0.4); send.add(te, yb, 0.08)
            if sv > 0:
                ys = strings([root + 12] + chord, bar2, sv); ballad.add(t, ys, 1.0); send.add(t, ys, 0.35)
            t += bar2; k += 1
    t_sad = M['stop'] + 0.35
    section(t_sad, M['warm'], ['Am', 'F', 'C', 'G', 'Am', 'F', 'C', 'E'], MEL_SAD, 0.45, 0.0)
    section(t_sad + 2 * bar2, M['warm'], ['C', 'G', 'Am', 'F', 'C', 'E'], {}, 0.0, 0.35)  # strings enter on 3rd bar
    final = M['final']
    section(M['warm'], final, ['F', 'C', 'G', 'Am', 'F', 'G'], MEL_WARM, 0.55, 0.5, bells=M.get('bells_from', 1e9) < final)
    # heartbeat kick once Biscuit stands
    t = M['stand']
    while t < final:
        drums.add(t, kick(0.6, 9), 0.0); ballad.add(t, kick(0.6, 9), 0.35); t += 2 * bb
    for nn in (36, 48): ballad.add(final, piano(nn, 0.7, 5), 0.5)
    for nn in (55, 60, 64, 67, 72): ballad.add(final + 0.03, piano(nn, 0.6, 5), 0.3)
    ys = strings([48, 55, 60, 64, 67], 3.0, 0.7); ballad.add(final, ys, 1.0); send.add(final, ys, 0.4)
    for k, nn in enumerate((79, 84, 88)): ballad.add(final + 0.25 * k + 0.3, bell(nn, 0.6), 0.1, 0.3 * (k - 1)); send.add(final + 0.25 * k + 0.3, bell(nn, 0.6), 0.1)
    # ===== sound effects =====
    for _ in range(30): sfx.add(tc + rs.uniform(0.0, 1.4), bark(rs.uniform(300, 760)), rs.uniform(0.05, 0.13), rs.uniform(-0.8, 0.8))
    ts = M['siren']; x = ar(1.6); fs = 650 + 260 * (np.sin(2 * np.pi * 1.3 * x) > 0)
    sir = np.sign(np.sin(np.cumsum(2 * np.pi * fs / SR))) * np.sin(np.pi * x / 1.6) ** 0.5
    sfx.add(ts, bandpass(sir, 300, 4000), 0.06, -0.3)
    r0, r1 = M['rain']
    for c, pan in ((0, -0.7), (1, 0.7)):
        rain = bandpass(rs.randn(n), 1500, 9000); rain /= np.abs(rain).max()
        m = np.clip((tt - r0) / 0.4, 0, 1) * np.clip((r1 - tt) / 0.4, 0, 1)
        sfx.add(0, rain * m, 0.07, pan)
        wind = bandpass(rs.randn(n), 150, 700); wind /= np.abs(wind).max()
        wm = np.clip((tt - r1) / 1.0, 0, 1) * (0.7 + 0.3 * np.sin(2 * np.pi * tt / 5 + c))
        sfx.add(0, wind * wm, 0.05, pan)
    b0, bstop, bkid = M['bus']
    eng = bandpass(rs.randn(n), 25, 200); eng /= np.abs(eng).max()
    em = np.clip((tt - b0) / 1.0, 0, 1) * np.clip((bkid + 2.5 - tt) / 1.0, 0, 1) * (1 + 0.3 * (tt > bkid + 1.8))
    sfx.add(0, eng * em, 0.2, -0.2)
    x = ar(0.9); sq = np.sin(2 * np.pi * (2600 + 80 * np.sin(2 * np.pi * 7 * x)) * x) * np.sin(np.pi * x / 0.9) * 0.4
    sfx.add(bstop - 0.5, sq + bandpass(rs.randn(len(x)), 2000, 6000) * np.sin(np.pi * x / 0.9) * 0.4, 0.07)
    x = ar(0.7); sfx.add(bstop + 0.4, bandpass(rs.randn(len(x)), 1500, 9000) * np.sin(np.pi * x / 0.7) ** 0.5, 0.12, 0.2)
    # ===== reverb + master buses =====
    rev = np.zeros((2, n)); d = 2.4; x = ar(d)
    for c in range(2):
        ir = bandpass(rs.randn(len(x)), 200, 7000) * np.exp(-x * 6.9 / d); ir[:int(0.015 * SR)] = 0
        ir /= np.sqrt(np.sum(ir ** 2)); rev[c] = fftconv(send.x[c], ir)[:n]
    music = groove + ballad.x + rev * 0.9
    return music[:, :int(total * SR)], sfx.x[:, :int(total * SR)]
