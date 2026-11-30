"""Score + SFX for 'Rule #1' (sampled Salamander piano via music4)."""
import numpy as np
from music4 import SR, Bus, piano, chord, kick, snare, hat, rim, bass, noise_burst, whoosh, bandpass, fftconv, ar

rs = np.random.RandomState(5)

def bark(f0=520):
    d = 0.17; x = ar(d); f = f0 * (1 + 0.5 * np.exp(-x * 30)) * (1 - 0.25 * x / d)
    ph = np.cumsum(2 * np.pi * f / SR)
    y = sum(np.sin(k * ph) / k ** 0.9 for k in range(1, 9)) + 0.6 * rs.randn(len(x))
    y = bandpass(np.pad(y, (0, 512)), 300, 4000)[:len(x)] * (1 - np.exp(-x * 300)) * np.exp(-x * 5 / d)
    return y / np.abs(y).max()

def chirp():
    d = 0.09; x = ar(d); f = 3200 + 1600 * np.sin(np.pi * x / d) + 300 * np.sin(2 * np.pi * 40 * x)
    return np.sin(np.cumsum(2 * np.pi * f / SR)) * np.sin(np.pi * x / d) ** 2

def make(total, M):
    n = int(total * SR) + SR
    mus, send, sfx = Bus(n), Bus(n), Bus(n)
    rain0, rain1 = M['rain'][0]
    # ---------- 1. school rules: bouncy staccato piano, C major, 112 bpm ----------
    beat = 60 / 112; t_end = rain0 - 0.05
    prog = [(36, [60, 64, 67]), (41, [60, 65, 69]), (43, [59, 62, 67]), (36, [60, 64, 67])]
    mel = [79, None, 76, 77, 79, None, 84, None]
    b = 0
    while b * 4 * beat < t_end:
        tb = b * 4 * beat; root, ch = prog[b % 4]
        for e in range(8):
            t = tb + e * beat / 2
            if t >= t_end: break
            if e % 2 == 1: chord(mus, t, ch, 0.38, 0.08, 0.003, 0.05, send, 0.12)
            if e in (0, 4): mus.add(t, piano(root, 0.6, 0.25), 0.8, -0.2)
            nn = mel[e] if b % 2 == 0 else [77, None, 74, 76, 77, None, 72, None][e]
            if nn: y = piano(nn, 0.5, 0.1); mus.add(t, y, 0.7, 0.25); send.add(t, y, 0.15)
            mus.add(t, hat(), 0.04, 0.4)
        b += 1
    # ---------- 2. the stray in the rain: slow A minor piano, 68 bpm ----------
    bb = 60 / 68; t = rain0 + 0.15; k = 0
    sprog = [(45, [57, 60, 64], 76), (41, [57, 60, 65], 72), (36, [55, 60, 64], 71), (40, [56, 59, 64], 68)]
    while t < M['leo'] - 0.2:
        root, ch, ml = sprog[k % 4]
        mus.add(t, piano(root, 0.45, 2.6), 0.85, -0.2)
        chord(mus, t + 0.04, ch, 0.3, 2.2, 0.08, 0.1, send, 0.35)
        y = piano(ml, 0.42, 1.4); mus.add(t + bb, y, 0.7, 0.2); send.add(t + bb, y, 0.4)
        t += 2 * bb; k += 1
    # ---------- 3. Leo breaks the rule: hopeful F major arpeggio ----------
    t = M['leo']; bb2 = 60 / 84; k = 0
    hprog = [(41, [65, 69, 72, 77]), (36, [64, 67, 72, 76]), (38, [65, 69, 74, 77]), (34, [65, 70, 74, 77])]
    while t < M['caught'] - 0.15:
        root, ar_ = hprog[k % 4]
        mus.add(t, piano(root, 0.5, 2.2), 0.85, -0.2)
        for e in range(8):
            te = t + e * bb2 / 2
            if te >= M['caught'] - 0.15: break
            y = piano(ar_[e % 4] + (12 if e >= 4 and e % 2 else 0), 0.38, 0.5); mus.add(te, y, 0.6, 0.2 * (e % 2 * 2 - 1)); send.add(te, y, 0.3)
        t += 4 * bb2; k += 1
    # ---------- 4. caught: hard stop + low sting, tense pulse under the principal ----------
    tc = M['caught']
    x = ar(0.3); sc = bandpass(rs.randn(len(x)), 400, 5000) * np.sin(np.pi * x / 0.3) * (1 + np.sin(2 * np.pi * 16 * x))
    sfx.add(tc - 0.12, sc / np.abs(sc).max(), 0.12)
    chord(mus, tc + 0.15, [28, 35, 40, 43], 0.95, 1.6, 0.0, 0, send, 0.5)
    mus.add(tc + 0.15, kick(1.0, 3), 0.8)
    t = tc + 1.1
    while t < M['morning'] - 0.2:
        mus.add(t, piano(33, 0.45, 0.4), 0.7); mus.add(t + 0.5, piano(33, 0.35, 0.3), 0.6)
        t += 1.0
    mus.add(M['sub_caught'], kick(0.8, 4), 0.55); chord(mus, M['sub_caught'], [40, 46, 52], 0.7, 1.2, 0.02, 0, send, 0.4)
    # ---------- 5. next morning: light C major, then the new rule: warm groove to the end ----------
    t = M['morning'] + 0.05
    for k, (nn, d) in enumerate(((72, 0.4), (76, 0.4), (79, 0.4), (84, 0.9))):
        y = piano(nn, 0.45, d); mus.add(t + k * 0.3, y, 0.6, 0.2); send.add(t + k * 0.3, y, 0.4)
    chord(mus, t, [48, 55, 64], 0.35, 1.6, 0.03, -0.1, send, 0.3)
    t = M['board2']; beat = 60 / 96; k = 0
    eprog = [(36, [64, 67, 72], 79), (43, [62, 67, 71], 79), (45, [64, 69, 72], 76), (41, [65, 69, 72], 77)]
    while t < total - 0.15:
        root, ch, ml = eprog[k % 4]
        mus.add(t, piano(root, 0.55, 2.4), 0.9, -0.2)
        for e in range(4):
            te = t + e * beat
            if te >= total - 0.05: break
            chord(mus, te + beat / 2, ch, 0.36, 0.25, 0.004, 0.1, send, 0.2)
            mus.add(te, kick(0.45, 9), 0.32 if e % 2 == 0 else 0.0)
            if e % 2 == 1: mus.add(te, snare(), 0.13, -0.1)
            mus.add(te + beat / 2, hat(), 0.05, 0.4)
        y = piano(ml, 0.5, 1.2); mus.add(t, y, 0.7, 0.2); send.add(t, y, 0.35)
        y = piano(ml - 3 if k % 2 else ml + 2, 0.45, 0.8); mus.add(t + 2 * beat, y, 0.6, 0.2); send.add(t + 2 * beat, y, 0.3)
        t += 4 * beat; k += 1
    # ---------- SFX ----------
    # rain bed with drips, faded in/out
    d = rain1 - rain0 + 0.6; x = ar(d)
    env = np.clip(x / 0.25, 0, 1) * np.clip((d - x) / 0.35, 0, 1)
    rn = bandpass(rs.randn(len(x)), 900, 9000) * 0.6 + bandpass(rs.randn(len(x)), 150, 900) * 0.35
    rn = rn / np.abs(rn).max()
    drips = np.zeros(len(x))
    for t0 in rs.uniform(0, d, int(d * 30)):
        i = int(t0 * SR); g = noise_burst(0.02, 2500, 9000, 260) * rs.uniform(0.2, 0.7)
        drips[i:i + len(g)] += g[:len(drips) - i]
    sfx.add(rain0 - 0.1, np.vstack([(rn + 0.25 * drips) * env, (bandpass(rs.randn(len(x)), 900, 9000) / 3.5 + 0.25 * np.roll(drips, 911)) * env]), 0.16)
    # pointer taps on the chalkboard
    for tt in M['taps']:
        sfx.add(tt, noise_burst(0.03, 1500, 7000, 200), 0.35, 0.1)
        sfx.add(tt, noise_burst(0.08, 120, 900, 50), 0.4, 0.1)
    # wet footsteps
    for tt in M['steps']:
        sfx.add(tt, noise_burst(0.07, 200, 1800, 45), 0.12, 0.3)
        sfx.add(tt + 0.01, noise_burst(0.05, 2000, 8000, 80), 0.05, 0.3)
    # chomp + happy bark
    for k in range(3):
        sfx.add(M['chomp'] + k * 0.13, noise_burst(0.06, 600, 5000, 60), 0.16, 0.2)
    sfx.add(M['bark'], bark(560), 0.16, 0.0)
    # birds in the morning
    for k in range(9):
        sfx.add(M['morning'] + 0.2 + k * 0.23 + rs.uniform(0, 0.08), chirp(), 0.035, rs.uniform(-0.8, 0.8))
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
