"""Score + SFX for 'Your dog explains his weird habits' (sampled piano engine from music4.py)."""
import numpy as np
from music4 import SR, Bus, piano, chord, kick, snare, hat, rim, bass, noise_burst, whoosh, bandpass, fftconv, ar

rs = np.random.RandomState(21)

def bell(n, vel=1.0):
    f = 440 * 2 ** ((n - 69) / 12); x = ar(2.5)
    y = np.sin(2 * np.pi * f * x + 1.5 * np.exp(-x * 2.5) * np.sin(2 * np.pi * 3.5 * f * x)) * np.exp(-x * 1.4)
    return y * np.minimum(1, x / 0.002) * vel

def make(total, M):
    n = int(total * SR) + SR
    mus, send, sfx = Bus(n), Bus(n), Bus(n)
    # ---------- playful groove: F major, 112 bpm (habits 1-3) ----------
    beat = 60 / 112; t_end = M['sad']
    prog = [(41, [65, 69, 72]), (36, [64, 67, 72]), (38, [65, 69, 74]), (34, [65, 70, 74])]
    mel = [77, None, 76, 74, 72, None, 74, None]
    b = 0
    while b * 4 * beat < t_end:
        tb = b * 4 * beat; root, ch = prog[b % 4]
        for e in range(8):
            t = tb + e * beat / 2 + (0.035 * beat if e % 2 else 0)
            if t >= t_end: break
            if e % 2 == 1: chord(mus, t, ch, 0.45, 0.1, 0.004, 0.1, send, 0.15)
            if e in (0, 4): mus.add(t, piano(root, 0.55, 0.3), 0.8, -0.2)
            if e in (3, 6): mus.add(t, piano(root + 7, 0.45, 0.2), 0.6, -0.2)
            nn = mel[e] if b % 2 == 0 else [74, None, 72, None, 69, 72, None, None][e]
            if nn and b >= 1: y = piano(nn, 0.5, 0.14); mus.add(t, y, 0.75, 0.3); send.add(t, y, 0.2)
            mus.add(t, hat(), 0.06 if e % 2 == 0 else 0.04, 0.35)
        for kb in (0, 2):
            if tb + kb * beat < t_end: mus.add(tb + kb * beat, kick(), 0.4)
        for sb in (1, 3):
            if tb + sb * beat < t_end: mus.add(tb + sb * beat, rim(), 0.16, -0.2)
        b += 1
    # ---------- the secret one: sad piano, then warm ----------
    t = M['sad'] + 0.15; bb = 60 / 70
    for root, ch, mel_n in [(38, [57, 62, 65], 74), (34, [58, 62, 65], 72), (36, [55, 60, 64], 69)]:
        if t >= M['warm'] - 0.1: break
        mus.add(t, piano(root, 0.45, 2.4), 0.9, -0.2)
        chord(mus, t + 0.05, [c + 12 for c in ch], 0.32, 2.0, 0.09, 0.1, send, 0.35)
        y = piano(mel_n, 0.45, 1.6); mus.add(t + 0.6, y, 0.7, 0.2); send.add(t + 0.6, y, 0.4)
        t += 2 * bb
    t = M['warm']
    for k, (root, ch, mel_n) in enumerate([(41, [57, 60, 65], 77), (36, [55, 60, 64], 76), (34, [58, 62, 65], 74)]):
        if t >= M['loop'] + 0.2: break
        mus.add(t, piano(root, 0.55, 2.4), 0.9, -0.2)
        chord(mus, t + 0.04, [c + 12 for c in ch], 0.42, 2.0, 0.07, 0.1, send, 0.35)
        y = piano(mel_n, 0.55, 1.6); mus.add(t + 0.5, y, 0.8, 0.2); send.add(t + 0.5, y, 0.4)
        yb = bell(mel_n + 12, 0.5); mus.add(t + 0.5, yb, 0.07, 0.4); send.add(t + 0.5, yb, 0.1)
        t += 1.6
    # ---------- loop: playful reprise leading back into the groove ----------
    tl = M['loop'] + 0.1
    for i, nn in enumerate([72, 74, 77, 81]):
        if tl + i * 0.18 < total - 0.1: y = piano(nn, 0.5, 0.18); mus.add(tl + 0.6 + i * 0.18, y, 0.8, 0.3); send.add(tl + 0.6 + i * 0.18, y, 0.2)
    # ---------- sound effects ----------
    for i, t in enumerate(M['tilts']):
        y = piano(84 + (i % 3) * 3, 0.55, 0.25); sfx.add(t, y, 0.35, 0.4); send.add(t, y, 0.25)
    x = ar(2.2); sw = bandpass(rs.randn(len(x)), 400, 5000) * (0.5 + 0.5 * np.sin(2 * np.pi * 1.36 * x)) * np.sin(np.pi * x / 2.2)
    sfx.add(M['spin'], sw / np.abs(sw).max(), 0.06, 0.0)
    sfx.add(M['flop'], noise_burst(0.3, 60, 600, 14), 0.3, 0.0)
    sfx.add(M['door_open'], noise_burst(0.04, 2500, 9000, 140), 0.12, 0.5)
    sfx.add(M['door_close'], noise_burst(0.35, 40, 400, 14), 0.4, 0.5)
    sfx.add(M['door_close'] + 0.06, noise_burst(0.04, 2500, 9000, 150), 0.12, 0.5)
    for t in M['scratches']:
        x = ar(0.18); sc = bandpass(rs.randn(len(x)), 1500, 7000) * (0.6 + 0.4 * np.sin(2 * np.pi * 40 * x)) * np.sin(np.pi * x / 0.18)
        sfx.add(t, sc / np.abs(sc).max(), 0.1, 0.5)
    for t in M['cuts']:
        w = whoosh(0.5); h = len(w) // 2
        sfx.add(t - 0.25, w[:h], 0.11, -0.5); sfx.add(t - 0.25 + h / SR, w[h:], 0.11, 0.5)
    sfx.add(0, np.vstack([bandpass(rs.randn(n), 80, 400)] * 2) / 60, 1.0)
    rev = np.zeros((2, n)); d = 2.0; x = ar(d)
    for c in range(2):
        ir = bandpass(rs.randn(len(x)), 200, 7000) * np.exp(-x * 6.9 / d); ir[:int(0.012 * SR)] = 0
        ir /= np.sqrt(np.sum(ir ** 2)); rev[c] = fftconv(send.x[c], ir)[:n]
    m = int(total * SR)
    return (mus.x + rev * 0.8)[:, :m], sfx.x[:, :m]
