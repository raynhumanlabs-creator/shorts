"""Score + SFX for 'What your dog does on Christmas Eve' (sampled piano engine from music4.py)."""
import numpy as np
from music4 import SR, Bus, piano, chord, kick, snare, hat, rim, bass, noise_burst, whoosh, bandpass, fftconv, ar

rs = np.random.RandomState(56)

def bell(n, vel=1.0, d=2.5):
    f = 440 * 2 ** ((n - 69) / 12); x = ar(d)
    y = np.sin(2 * np.pi * f * x + 1.4 * np.exp(-x * 3) * np.sin(2 * np.pi * 3.5 * f * x)) * np.exp(-x * 1.6)
    return y * np.minimum(1, x / 0.002) * vel

def jingle(d=0.35):
    x = ar(d); y = np.zeros(len(x))
    for k in range(4):
        for f in (2600, 3750, 5150, 6900):
            ff = f * rs.uniform(0.96, 1.04); t0 = rs.uniform(0, 0.03)
            y += np.sin(2 * np.pi * ff * np.maximum(0, x - t0)) * np.exp(-np.maximum(0, x - t0) * rs.uniform(14, 22)) * (x > t0)
    y += 0.3 * bandpass(rs.randn(len(x)), 5000, 11000) * np.exp(-x * 25)
    return y / np.abs(y).max()

def bark(f0=470):
    d = 0.16; x = ar(d); f = f0 * (1 + 0.5 * np.exp(-x * 30)) * (1 - 0.25 * x / d)
    ph = np.cumsum(2 * np.pi * f / SR)
    y = sum(np.sin(k * ph) / k ** 0.9 for k in range(1, 9)) + 0.6 * rs.randn(len(x))
    y = bandpass(np.pad(y, (0, 512)), 280, 4000)[:len(x)] * (1 - np.exp(-x * 300)) * np.exp(-x * 5 / d)
    return y / np.abs(y).max()

def page(d=0.4):
    x = ar(d); env = np.sin(np.pi * x / d) ** 2 * (1 + 0.6 * np.sin(2 * np.pi * 9 * x))
    return bandpass(rs.randn(len(x)), 1200, 8000) * env

def tink(f=2900):
    x = ar(0.5); y = sum(np.sin(2 * np.pi * f * r * x) * np.exp(-x * (9 + 5 * i)) for i, r in enumerate((1, 2.41, 3.9)))
    return y * np.minimum(1, x / 0.001) / 2

def make(total, M):
    n = int(total * SR) + SR
    mus, send, sfx = Bus(n), Bus(n), Bus(n)
    # ---------- sneaky holiday groove: D major, 100 bpm, pizzicato-style piano + sleigh bells ----------
    beat = 60 / 100; t_end = M['soft'] - 0.1
    prog = [(38, [62, 66, 69]), (43, [62, 67, 71]), (45, [61, 64, 69]), (38, [62, 66, 69])]
    melA = [74, None, 78, None, 76, 74, None, 71]; melB = [74, None, 78, 81, None, 78, 76, None]
    b = 0
    while b * 4 * beat < t_end:
        tb = b * 4 * beat; root, ch = prog[b % 4]
        for e in range(8):
            t = tb + e * beat / 2 + (0.04 * beat if e % 2 else 0)
            if t >= t_end: break
            if e in (0, 4): mus.add(t, piano(root, 0.55, 0.22), 0.8, -0.2)
            if e in (2, 6): chord(mus, t, ch, 0.36, 0.09, 0.003, 0.1, send, 0.12)
            nn = (melA if b % 2 == 0 else melB)[e]
            if nn and b >= 1: y = piano(nn, 0.45, 0.11); mus.add(t, y, 0.7, 0.3); send.add(t, y, 0.2)
            mus.add(t, jingle(), 0.045 if e % 2 == 0 else 0.025, 0.4)
        for kb in (0, 2):
            if tb + kb * beat < t_end: mus.add(tb + kb * beat, kick(), 0.28)
        for sb in (1, 3):
            if tb + sb * beat < t_end: mus.add(tb + sb * beat, rim(), 0.1, -0.2)
        b += 1
    # "Rude." : a deflated two-note sting
    for i, nn in enumerate((62, 61)):
        y = piano(nn, 0.5, 0.5); mus.add(M['rude'] + 0.18 + i * 0.28, y, 0.6, 0.0)
    # ---------- the toy: soft music box, then warm ----------
    t = M['soft'] + 0.05
    for root, ch, mel_n in [(43, [62, 67, 71], 79), (38, [62, 66, 69], 78), (40, [62, 67, 71], 76), (45, [61, 64, 69], 76)]:
        if t >= M['end'] - 0.2: break
        mus.add(t, piano(root, 0.42, 2.4), 0.85, -0.2)
        chord(mus, t + 0.05, [c + 12 for c in ch], 0.3, 2.0, 0.09, 0.1, send, 0.35)
        y = bell(mel_n + 12, 0.5); mus.add(t + 0.35, y, 0.08, 0.3); send.add(t + 0.35, y, 0.12)
        t += 1.3
    t = M['end']
    for root, ch, mel_n in [(38, [62, 66, 69], 78), (43, [62, 67, 71], 79), (45, [61, 64, 69], 76), (38, [62, 66, 69], 74)]:
        if t >= total - 0.3: break
        mus.add(t, piano(root, 0.5, 2.4), 0.9, -0.2)
        chord(mus, t + 0.04, [c + 12 for c in ch], 0.38, 2.0, 0.07, 0.1, send, 0.35)
        y = piano(mel_n, 0.5, 1.6); mus.add(t + 0.45, y, 0.75, 0.2); send.add(t + 0.45, y, 0.4)
        yb = bell(mel_n + 12, 0.45); mus.add(t + 0.45, yb, 0.08, 0.4); send.add(t + 0.45, yb, 0.12)
        t += 1.35
    for i in range(3):
        tt = M['loop'] + 0.4 + i * 0.22
        if tt < total - 0.05: mus.add(tt, jingle(), 0.035 + 0.012 * i, 0.4)
    # ---------- sound effects ----------
    for t in M['sniffs']: sfx.add(t, noise_burst(0.06, 2000, 7000, 40), 0.05, 0.2)
    for t in M['chomps']:
        for k in range(3): sfx.add(t + k * 0.07, noise_burst(0.05, 900, 5000, 55), 0.09, 0.2)
    sfx.add(M['milk'] + 0.2, tink(2600), 0.08, 0.3)
    x = ar(0.5); spl = bandpass(rs.randn(len(x)), 400, 3000) * np.exp(-x * 9); sfx.add(M['milk'] + 0.25, spl / np.abs(spl).max(), 0.07, 0.3)
    for t in M['steps']: sfx.add(t, noise_burst(0.04, 1500, 6000, 90), 0.02, 0.3)
    x = ar(0.3); f = 1500 + 900 * np.sin(np.pi * x / 0.3); sq = np.sin(np.cumsum(2 * np.pi * f / SR)) * np.sin(np.pi * x / 0.3) ** 0.5
    sfx.add(M['squeak'], sq, 0.07, 0.0)
    for t in M['cuts']:
        w = whoosh(0.5); h = len(w) // 2
        sfx.add(t - 0.25, w[:h], 0.05, -0.5); sfx.add(t - 0.25 + h / SR, w[h:], 0.05, 0.5)
    sfx.add(0, np.vstack([bandpass(rs.randn(n), 80, 400)] * 2) / 70, 1.0)
    rev = np.zeros((2, n)); d = 2.0; x = ar(d)
    for c in range(2):
        ir = bandpass(rs.randn(len(x)), 200, 7000) * np.exp(-x * 6.9 / d); ir[:int(0.012 * SR)] = 0
        ir /= np.sqrt(np.sum(ir ** 2)); rev[c] = fftconv(send.x[c], ir)[:n]
    m = int(total * SR)
    return (mus.x + rev * 0.8)[:, :m], sfx.x[:, :m]
