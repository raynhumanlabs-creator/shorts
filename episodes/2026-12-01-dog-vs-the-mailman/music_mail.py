"""Score + SFX for 'Your dog vs. the mailman' (sampled Salamander piano via music4)."""
import numpy as np
from music4 import SR, Bus, piano, chord, kick, snare, hat, rim, bass, noise_burst, whoosh, bandpass, fftconv, ar

rs = np.random.RandomState(8)

def bark(f0=560):
    d = 0.16; x = ar(d); f = f0 * (1 + 0.5 * np.exp(-x * 30)) * (1 - 0.25 * x / d)
    ph = np.cumsum(2 * np.pi * f / SR)
    y = sum(np.sin(k * ph) / k ** 0.9 for k in range(1, 9)) + 0.6 * rs.randn(len(x))
    y = bandpass(np.pad(y, (0, 512)), 300, 4000)[:len(x)] * (1 - np.exp(-x * 300)) * np.exp(-x * 5 / d)
    return y / np.abs(y).max()

def squeak(d=0.22, f0=1700, f1=2600):
    x = ar(d); f = np.linspace(f0, f1, len(x)) * (1 + 0.03 * np.sin(2 * np.pi * 28 * x))
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.3 * np.sin(4 * np.pi * np.cumsum(f) / SR)
    return y * np.sin(np.pi * x / d) ** 0.6

def chirp():
    d = 0.09; x = ar(d); f = 3200 + 1600 * np.sin(np.pi * x / d) + 300 * np.sin(2 * np.pi * 40 * x)
    return np.sin(np.cumsum(2 * np.pi * f / SR)) * np.sin(np.pi * x / d) ** 2

def make(total, M):
    n = int(total * SR) + SR
    mus, send, sfx = Bus(n), Bus(n), Bus(n)
    # ---------- 1. guard-dog groove: G major, 124 bpm, staccato piano + bass + drums ----------
    beat = 60 / 124; t_end = M['sick'] - 0.1
    prog = [(43, [59, 62, 67]), (40, [59, 64, 67]), (36, [60, 64, 67]), (38, [57, 62, 66])]
    riff = [79, None, 78, 79, None, 74, 76, None]
    b = 0
    while b * 4 * beat < t_end:
        tb = b * 4 * beat; root, ch = prog[b % 4]
        for e in range(8):
            t = tb + e * beat / 2 + (0.025 * beat if e % 2 else 0)
            if t >= t_end: break
            if e % 2 == 1: chord(mus, t, ch, 0.4, 0.09, 0.003, 0.05, send, 0.12)
            if e in (0, 3, 4, 6): mus.add(t, bass(root + (7 if e == 6 else 0), beat * 0.4), 0.33)
            nn = riff[e] if b % 2 == 0 else [81, None, 79, 78, None, 76, 74, None][e]
            if nn and b >= 1: y = piano(nn, 0.5, 0.11); mus.add(t, y, 0.75, 0.25); send.add(t, y, 0.15)
            mus.add(t, hat(), 0.05 if e % 2 else 0.08, 0.35)
        for kb in (0, 2.5):
            if tb + kb * beat < t_end: mus.add(tb + kb * beat, kick(), 0.45)
        for sb in (1, 3):
            if tb + sb * beat < t_end: mus.add(tb + sb * beat, snare(), 0.2, -0.1)
        b += 1
    # ---------- 2. sick: slow sad piano, D minor ----------
    bb = 60 / 64; t = M['sick'] + 0.1; k = 0
    sprog = [(38, [57, 62, 65], 74), (34, [58, 62, 65], 72), (36, [55, 60, 64], 69), (33, [57, 61, 64], 69)]
    while t < M['knock_scene'] - 0.15:
        root, ch, ml = sprog[k % 4]
        mus.add(t, piano(root, 0.45, 2.6), 0.85, -0.2)
        chord(mus, t + 0.04, ch, 0.3, 2.2, 0.08, 0.1, send, 0.35)
        y = piano(ml, 0.42, 1.4); mus.add(t + bb, y, 0.7, 0.2); send.add(t + bb, y, 0.4)
        t += 2 * bb; k += 1
    # ---------- 3. next morning: gentle, waiting (sparse F major) ----------
    t = M['knock_scene'] + 0.05
    for k, (nn, d) in enumerate(((72, 0.6), (77, 0.6), (81, 0.6), (79, 1.2))):
        y = piano(nn, 0.42, d); mus.add(t + k * 0.45, y, 0.6, 0.2); send.add(t + k * 0.45, y, 0.4)
    chord(mus, t, [41, 53, 60, 65], 0.35, 2.4, 0.03, -0.1, send, 0.3)
    # ---------- 4. the gift + ending: warm F major groove ----------
    t = M['gift'] - 0.2; beat = 60 / 92; k = 0
    eprog = [(41, [60, 65, 69], 77), (36, [60, 64, 67], 76), (38, [62, 65, 69], 74), (34, [62, 65, 70], 77)]
    while t < total - 0.15:
        root, ch, ml = eprog[k % 4]
        mus.add(t, piano(root, 0.55, 2.4), 0.9, -0.2)
        for e in range(4):
            te = t + e * beat
            if te >= total - 0.05: break
            chord(mus, te + beat / 2, ch, 0.34, 0.25, 0.004, 0.1, send, 0.2)
            if te > M['end'] - 0.3:
                mus.add(te, kick(0.45, 9), 0.3 if e % 2 == 0 else 0.0)
                if e % 2 == 1: mus.add(te, snare(), 0.12, -0.1)
                mus.add(te + beat / 2, hat(), 0.05, 0.4)
        y = piano(ml, 0.5, 1.2); mus.add(t, y, 0.7, 0.2); send.add(t, y, 0.35)
        y = piano(ml + 2 if k % 2 else ml - 3, 0.45, 0.8); mus.add(t + 2 * beat, y, 0.6, 0.2); send.add(t + 2 * beat, y, 0.3)
        t += 4 * beat; k += 1
    # ---------- SFX ----------
    for tb in M['barks']: sfx.add(tb, bark(rs.uniform(520, 600)), 0.13, 0.1)
    sfx.add(M['drop'], noise_burst(0.12, 300, 3000, 30), 0.2, -0.2)
    sfx.add(M['drop'] + 0.02, np.sin(2 * np.pi * 1100 * ar(0.25)) * np.exp(-ar(0.25) * 18), 0.06, -0.2)
    for tt in M['steps']:
        sfx.add(tt, noise_burst(0.06, 150, 1500, 50), 0.12, 0.2)
    for tt in M['knocks']:
        sfx.add(tt, noise_burst(0.09, 90, 900, 35), 0.45, 0.1); sfx.add(tt, noise_burst(0.03, 900, 4000, 120), 0.12, 0.1)
    x = ar(0.7); cr = np.sin(2 * np.pi * np.cumsum(280 + 120 * np.sin(2 * np.pi * 2.5 * x) + 60 * rs.randn(len(x))) / SR) * np.sin(np.pi * x / 0.7)
    sfx.add(M['door'], bandpass(cr, 200, 2500), 0.05, 0.1)
    sfx.add(M['squeak'], squeak(), 0.12, 0.1); sfx.add(M['squeak'] + 0.35, squeak(0.18, 2000, 2800), 0.1, 0.1)
    for k in range(14):   # birds outdoors
        tt = rs.uniform(0, M['sick'] - 0.3) if k < 7 else rs.uniform(M['knock_scene'], total - 0.2)
        sfx.add(tt, chirp(), 0.03, rs.uniform(-0.8, 0.8))
    for t in M['cuts']:
        w = whoosh(0.45); h = len(w) // 2
        sfx.add(t - 0.22, w[:h], 0.08, -0.5); sfx.add(t - 0.22 + h / SR, w[h:], 0.08, 0.5)
    sfx.add(0, np.vstack([bandpass(rs.randn(n), 80, 400)] * 2) / 70, 1.0)
    rev = np.zeros((2, n)); d = 2.0; x = ar(d)
    for c in range(2):
        ir = bandpass(rs.randn(len(x)), 200, 7000) * np.exp(-x * 6.9 / d); ir[:int(0.012 * SR)] = 0
        ir /= np.sqrt(np.sum(ir ** 2)); rev[c] = fftconv(send.x[c], ir)[:n]
    m = int(total * SR)
    return (mus.x + rev * 0.8)[:, :m], sfx.x[:, :m]
