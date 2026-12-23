"""Score + SFX for 'A rescue dog's first Christmas' (sampled piano engine from music4.py)."""
import numpy as np
from music4 import SR, Bus, piano, chord, kick, snare, hat, rim, bass, noise_burst, whoosh, bandpass, fftconv, ar

rs = np.random.RandomState(55)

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
    # ---------- playful holiday groove: F major, 104 bpm, piano + sleigh bells ----------
    beat = 60 / 104; t_end = M['face'] - 0.15
    prog = [(41, [65, 69, 72]), (38, [65, 69, 74]), (34, [65, 70, 74]), (36, [64, 67, 72])]
    melA = [77, None, 76, 77, 79, None, 77, None]; melB = [81, None, 79, 77, 74, None, 76, None]
    b = 0
    while b * 4 * beat < t_end:
        tb = b * 4 * beat; root, ch = prog[b % 4]
        for e in range(8):
            t = tb + e * beat / 2 + (0.035 * beat if e % 2 else 0)
            if t >= t_end: break
            if e % 2 == 1: chord(mus, t, ch, 0.4, 0.1, 0.004, 0.1, send, 0.15)
            if e in (0, 4): mus.add(t, piano(root, 0.55, 0.3), 0.8, -0.2)
            if e in (3, 6): mus.add(t, piano(root + 7, 0.42, 0.2), 0.6, -0.2)
            nn = (melA if b % 2 == 0 else melB)[e]
            if nn and b >= 1: y = piano(nn, 0.48, 0.15); mus.add(t, y, 0.72, 0.3); send.add(t, y, 0.22)
            mus.add(t, jingle(), 0.05 if e % 2 == 0 else 0.03, 0.4)
        for kb in (0, 2):
            if tb + kb * beat < t_end: mus.add(tb + kb * beat, kick(), 0.32)
        b += 1
    # ---------- the shelter line: soft piano ----------
    t = M['face'] + 0.05; bb = 60 / 66
    for root, ch, mel_n in [(38, [57, 62, 65], 74), (34, [58, 62, 65], 72), (36, [55, 60, 64], 72)]:
        if t >= M['end'] - 0.3: break
        mus.add(t, piano(root, 0.45, 2.4), 0.9, -0.2)
        chord(mus, t + 0.05, [c + 12 for c in ch], 0.3, 2.0, 0.09, 0.1, send, 0.35)
        y = piano(mel_n, 0.45, 1.6); mus.add(t + 0.6, y, 0.7, 0.2); send.add(t + 0.6, y, 0.4)
        t += 2 * bb
    # ---------- "I'm staying": warm, music box ----------
    t = M['end']
    for root, ch, mel_n in [(41, [57, 60, 65], 77), (34, [58, 62, 65], 79), (36, [55, 60, 64], 76), (41, [57, 60, 65], 77)]:
        if t >= total - 0.3: break
        mus.add(t, piano(root, 0.55, 2.4), 0.9, -0.2)
        chord(mus, t + 0.04, [c + 12 for c in ch], 0.4, 2.0, 0.07, 0.1, send, 0.35)
        y = piano(mel_n, 0.55, 1.6); mus.add(t + 0.45, y, 0.8, 0.2); send.add(t + 0.45, y, 0.4)
        yb = bell(mel_n + 12, 0.5); mus.add(t + 0.45, yb, 0.09, 0.4); send.add(t + 0.45, yb, 0.12)
        t += 1.35
    for i in range(3):
        tt = M['loop'] + 0.5 + i * 0.22
        if tt < total - 0.05: mus.add(tt, jingle(), 0.04 + 0.015 * i, 0.4)
    # ---------- sound effects ----------
    for t in M['pages']: sfx.add(t - 0.05, page(), 0.12, 0.2)
    for t in M['barks']: sfx.add(t, bark(rs.uniform(440, 500)), 0.1, -0.1)
    a, z = M['drag']; d = z - a; x = ar(d)
    scr = bandpass(rs.randn(len(x)), 300, 3000) * (0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 1.4 * x))) * np.minimum(1, x / 0.3) * np.clip((d - x) / 0.3, 0, 1)
    sfx.add(a, scr / np.abs(scr).max(), 0.05, 0.3)
    to = M['orn'] + np.sqrt(2 * 0.7 / 9.8)
    sfx.add(to, tink(), 0.12, 0.2); sfx.add(to + 0.25, tink(3100), 0.05, 0.25); sfx.add(to + 0.42, tink(3300), 0.025, 0.3)
    x = ar(1.6); roll = bandpass(rs.randn(len(x)), 150, 1200) * np.exp(-x * 1.5) * np.minimum(1, x / 0.05)
    sfx.add(to + 0.1, roll / np.abs(roll).max(), 0.03, 0.35)
    for t in M['sniffs']:
        for k in range(3): sfx.add(t + k * 0.09, noise_burst(0.06, 2000, 7000, 40), 0.05, -0.1)
    sfx.add(M['tilt'], bell(96, 0.5, 0.8), 0.04, 0.3)
    for t in M['cuts']:
        w = whoosh(0.5); h = len(w) // 2
        sfx.add(t - 0.25, w[:h], 0.06, -0.5); sfx.add(t - 0.25 + h / SR, w[h:], 0.06, 0.5)
    sfx.add(0, np.vstack([bandpass(rs.randn(n), 80, 400)] * 2) / 70, 1.0)
    rev = np.zeros((2, n)); d = 2.0; x = ar(d)
    for c in range(2):
        ir = bandpass(rs.randn(len(x)), 200, 7000) * np.exp(-x * 6.9 / d); ir[:int(0.012 * SR)] = 0
        ir /= np.sqrt(np.sum(ir ** 2)); rev[c] = fftconv(send.x[c], ir)[:n]
    m = int(total * SR)
    return (mus.x + rev * 0.8)[:, :m], sfx.x[:, :m]
