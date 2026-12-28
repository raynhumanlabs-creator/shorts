"""Score + SFX for 'Your dog vs. the bath' (sampled piano engine from music4.py)."""
import numpy as np
from music4 import SR, Bus, piano, chord, kick, snare, hat, rim, bass, noise_burst, whoosh, bandpass, fftconv, ar

rs = np.random.RandomState(29)

def bell(n, vel=1.0):
    f = 440 * 2 ** ((n - 69) / 12); x = ar(2.5)
    y = np.sin(2 * np.pi * f * x + 1.5 * np.exp(-x * 2.5) * np.sin(2 * np.pi * 3.5 * f * x)) * np.exp(-x * 1.4)
    return y * np.minimum(1, x / 0.002) * vel

def groove(mus, send, t0, t1, key=0):
    beat = 60 / 116
    prog = [(43 + key, [62, 67, 71]), (40 + key, [64, 67, 71]), (36 + key, [64, 67, 72]), (38 + key, [62, 66, 69])]
    mel = [79, None, 78, 76, 74, None, 76, None]
    b = 0
    while t0 + b * 4 * beat < t1:
        tb = t0 + b * 4 * beat; root, ch = prog[b % 4]
        for e in range(8):
            t = tb + e * beat / 2 + (0.04 * beat if e % 2 else 0)
            if t >= t1: break
            if e % 2 == 1: chord(mus, t, [c + key for c in ch], 0.42, 0.1, 0.004, 0.1, send, 0.15)
            if e in (0, 4): mus.add(t, piano(root, 0.55, 0.28), 0.8, -0.2)
            if e in (3, 6): mus.add(t, piano(root + 7, 0.45, 0.2), 0.6, -0.2)
            nn = mel[e] if b % 2 == 0 else [81, None, 79, None, 76, 78, None, None][e]
            if nn and b >= 1: y = piano(nn + key, 0.48, 0.14); mus.add(t, y, 0.72, 0.3); send.add(t, y, 0.2)
            mus.add(t, hat(), 0.06 if e % 2 == 0 else 0.035, 0.35)
        for kb in (0, 2):
            if tb + kb * beat < t1: mus.add(tb + kb * beat, kick(), 0.4)
        for sb in (1, 3):
            if tb + sb * beat < t1: mus.add(tb + sb * beat, rim(), 0.15, -0.2)
        b += 1

def make(total, M):
    n = int(total * SR) + SR
    mus, send, sfx = Bus(n), Bus(n), Bus(n)
    # bouncy groove, cut dead by the record scratch on "bath", back in for the hide and drag
    groove(mus, send, 0.0, M['scratch'] - 0.02)
    groove(mus, send, M['cuts'][0], M['tub'] - 0.1)
    # the look: sad piano
    t = M['tub'] + 0.1; bb = 60 / 70
    for root, ch, mel_n in [(40, [59, 64, 67], 76), (36, [60, 64, 67], 72), (38, [62, 66, 69], 74)]:
        if t >= M['shake'] - 0.2: break
        mus.add(t, piano(root, 0.45, 2.4), 0.9, -0.2)
        chord(mus, t + 0.05, [c + 12 for c in ch], 0.3, 2.0, 0.09, 0.1, send, 0.35)
        y = piano(mel_n, 0.45, 1.6); mus.add(t + 0.6, y, 0.7, 0.2); send.add(t + 0.6, y, 0.4)
        t += 2 * bb
    # the shake: groove again, up a step
    groove(mus, send, M['shake'], M['towel'] - 0.1, key=2)
    # the towel: warm, then a playful pickup into the loop
    t = M['towel']
    for root, ch, mel_n in [(43, [59, 62, 67], 79), (36, [60, 64, 67], 76), (38, [62, 66, 69], 78), (43, [59, 62, 67], 79)]:
        if t >= total - 0.3: break
        mus.add(t, piano(root, 0.55, 2.4), 0.9, -0.2)
        chord(mus, t + 0.04, [c + 12 for c in ch], 0.4, 2.0, 0.07, 0.1, send, 0.35)
        y = piano(mel_n, 0.55, 1.6); mus.add(t + 0.5, y, 0.8, 0.2); send.add(t + 0.5, y, 0.4)
        yb = bell(mel_n + 12, 0.45); mus.add(t + 0.5, yb, 0.07, 0.4); send.add(t + 0.5, yb, 0.1)
        t += 1.5
    for i, nn in enumerate([74, 76, 78, 79]):
        tt = M['loop'] + 0.5 + i * 0.17
        if tt < total - 0.05: y = piano(nn, 0.5, 0.16); mus.add(tt, y, 0.8, 0.3); send.add(tt, y, 0.2)
    # ---- sound effects ----
    x = ar(0.4); sc = bandpass(rs.randn(len(x)), 400, 5000) * np.sin(np.pi * x / 0.4) * (1 + np.sin(2 * np.pi * 14 * x))
    sfx.add(M['scratch'] - 0.04, sc / np.abs(sc).max(), 0.18, 0.0)
    for k in range(6):
        x = ar(0.12); sw = bandpass(rs.randn(len(x)), 600, 3000) * np.sin(np.pi * x / 0.12)
        sfx.add(M['wag'] + 0.2 * k, sw / np.abs(sw).max(), 0.035, 0.3 * (-1) ** k)
    a, z = M['drag']; d = z - a; x = ar(d)
    f = 900 + 300 * np.sin(2 * np.pi * 2.2 * x); sq = np.sin(np.cumsum(2 * np.pi * f / SR)) * (0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 1.1 * x)))
    sq *= np.minimum(1, x / 0.2) * np.clip((d - x) / 0.2, 0, 1)
    sfx.add(a, sq, 0.025, 0.2)
    x = ar(0.3); f = 1300 + 700 * np.sin(np.pi * x / 0.3); dk = np.sin(np.cumsum(2 * np.pi * f / SR)) * np.sin(np.pi * x / 0.3) ** 0.5
    sfx.add(M['squeak'], dk, 0.06, 0.2)
    for k in range(8): sfx.add(M['tub'] + 0.5 + 0.55 * k, noise_burst(0.03, 1500, 6000, 120), 0.03, rs.uniform(-0.4, 0.4))
    a, z = M['spray']; d = z - a; x = ar(d)
    sp = bandpass(rs.randn(len(x)), 1200, 9000) * (0.6 + 0.4 * np.abs(np.sin(2 * np.pi * 5.4 * x))) * np.minimum(1, x / 0.08) * np.clip((d - x) / 0.25, 0, 1)
    sfx.add(a, sp / np.abs(sp).max(), 0.09, 0.0)
    for t in M['cuts']:
        w = whoosh(0.45); h = len(w) // 2
        sfx.add(t - 0.22, w[:h], 0.06, -0.5); sfx.add(t - 0.22 + h / SR, w[h:], 0.06, 0.5)
    sfx.add(0, np.vstack([bandpass(rs.randn(n), 80, 400)] * 2) / 70, 1.0)
    rev = np.zeros((2, n)); d = 1.6; x = ar(d)
    for c in range(2):
        ir = bandpass(rs.randn(len(x)), 200, 7000) * np.exp(-x * 6.9 / d); ir[:int(0.012 * SR)] = 0
        ir /= np.sqrt(np.sum(ir ** 2)); rev[c] = fftconv(send.x[c], ir)[:n]
    m = int(total * SR)
    return (mus.x + rev * 0.8)[:, :m], sfx.x[:, :m]
