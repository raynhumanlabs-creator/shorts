"""Score + SFX for 'We put a translator on our dog' (sampled piano engine from music4.py)."""
import numpy as np
from music4 import SR, Bus, piano, chord, kick, snare, hat, rim, bass, noise_burst, whoosh, bandpass, fftconv, ar

rs = np.random.RandomState(44)

def bell(n, vel=1.0, d=2.5):
    f = 440 * 2 ** ((n - 69) / 12); x = ar(d)
    y = np.sin(2 * np.pi * f * x + 1.4 * np.exp(-x * 3) * np.sin(2 * np.pi * 3.5 * f * x)) * np.exp(-x * 1.6)
    return y * np.minimum(1, x / 0.002) * vel

def blip(f0, f1, d=0.06):
    x = ar(d); f = np.linspace(f0, f1, len(x))
    y = np.sign(np.sin(np.cumsum(2 * np.pi * f / SR))) * 0.5 + np.sin(np.cumsum(2 * np.pi * f / SR)) * 0.5
    return bandpass(y * np.minimum(1, x / 0.003) * np.clip((d - x) / 0.01, 0, 1), 300, 6000)

def bark(f0=420):
    d = 0.17; x = ar(d); f = f0 * (1 + 0.5 * np.exp(-x * 30)) * (1 - 0.25 * x / d)
    ph = np.cumsum(2 * np.pi * f / SR)
    y = sum(np.sin(k * ph) / k ** 0.9 for k in range(1, 9)) + 0.6 * rs.randn(len(x))
    y = bandpass(np.pad(y, (0, 512)), 250, 4000)[:len(x)] * (1 - np.exp(-x * 300)) * np.exp(-x * 5 / d)
    return y / np.abs(y).max()

def chitter(n=7):
    out = []
    for k in range(n):
        d = 0.035; x = ar(d); f = rs.uniform(3200, 4200) * (1 - 0.3 * x / d)
        out.append(np.sin(np.cumsum(2 * np.pi * f / SR)) * np.sin(np.pi * x / d)); out.append(np.zeros(int(0.025 * SR)))
    return np.concatenate(out)

def make(total, M):
    n = int(total * SR) + SR
    mus, send, sfx = Bus(n), Bus(n), Bus(n)
    # ---------- bouncy groove: G major, 116 bpm ----------
    beat = 60 / 116; t_end = M['sad']
    prog = [(43, [67, 71, 74]), (40, [67, 71, 76]), (36, [67, 72, 76]), (38, [66, 69, 74])]
    melA = [79, None, 78, 76, 74, None, 76, 79]; melB = [81, None, 79, None, 76, 74, None, None]
    b = 0
    while b * 4 * beat < t_end:
        tb = b * 4 * beat; root, ch = prog[b % 4]
        for e in range(8):
            t = tb + e * beat / 2 + (0.03 * beat if e % 2 else 0)
            if t >= t_end: break
            if e % 2 == 1: chord(mus, t, ch, 0.42, 0.1, 0.004, 0.1, send, 0.15)
            if e in (0, 3, 4): mus.add(t, piano(root, 0.55, 0.28), 0.8, -0.2)
            nn = (melA if b % 2 == 0 else melB)[e]
            if nn and b >= 1: y = piano(nn, 0.48, 0.14); mus.add(t, y, 0.72, 0.3); send.add(t, y, 0.2)
            mus.add(t, hat(), 0.06 if e % 2 == 0 else 0.035, 0.35)
        for kb in (0, 1.5, 2):
            if tb + kb * beat < t_end: mus.add(tb + kb * beat, kick(), 0.42)
        for sb in (1, 3):
            if tb + sb * beat < t_end: mus.add(tb + sb * beat, snare(), 0.17, -0.1)
        b += 1
    # ---------- the gate closes: sad piano ----------
    t = M['sad'] + 0.1; bb = 60 / 70
    for root, ch, mel_n in [(40, [64, 67, 71], 76), (36, [64, 67, 72], 74), (38, [62, 66, 69], 71), (43, [62, 67, 71], 74)]:
        if t >= M['warm'] - 0.2: break
        mus.add(t, piano(root, 0.45, 2.4), 0.9, -0.2)
        chord(mus, t + 0.05, [c + 12 for c in ch], 0.3, 2.0, 0.09, 0.1, send, 0.35)
        y = piano(mel_n, 0.45, 1.6); mus.add(t + 0.6, y, 0.7, 0.2); send.add(t + 0.6, y, 0.4)
        t += 2 * bb
    # ---------- "I'm here": warm ----------
    t = M['warm']
    for root, ch, mel_n in [(43, [62, 67, 71], 79), (36, [64, 67, 72], 76), (40, [64, 67, 71], 74), (38, [62, 66, 69], 78)]:
        if t >= M['loop'] - 0.1: break
        mus.add(t, piano(root, 0.55, 2.4), 0.9, -0.2)
        chord(mus, t + 0.04, [c + 12 for c in ch], 0.4, 2.0, 0.07, 0.1, send, 0.35)
        y = piano(mel_n, 0.55, 1.6); mus.add(t + 0.5, y, 0.8, 0.2); send.add(t + 0.5, y, 0.4)
        yb = bell(mel_n + 12, 0.5); mus.add(t + 0.5, yb, 0.06, 0.4); send.add(t + 0.5, yb, 0.1)
        t += 1.5
    # ---------- loop: playful pickup back into the groove ----------
    tl = M['loop'] + 0.55
    for i, nn in enumerate([74, 76, 78, 79, 83]):
        tt = tl + i * 0.16
        if tt < total - 0.05: y = piano(nn, 0.5, 0.18); mus.add(tt, y, 0.8, 0.3); send.add(tt, y, 0.2)
    # ---------- sound effects ----------
    sfx.add(0.0, blip(500, 1400, 0.09), 0.05, 0.0); sfx.add(0.2, blip(1400, 2000, 0.06), 0.05, 0.0)
    for t in M['tstarts']: sfx.add(max(0, t - 0.1), blip(1600, 2200, 0.04), 0.025, 0.2)
    for t in M['barks']: sfx.add(t, bark(rs.uniform(390, 450)), 0.08, -0.1)
    for t in M['chitter']: sfx.add(t, chitter(), 0.05, 0.4)
    sfx.add(M['gate'], noise_burst(0.05, 1500, 7000, 120), 0.16, 0.0); sfx.add(M['gate'] + 0.03, noise_burst(0.2, 80, 900, 25), 0.18, 0.0)
    for t in M['cuts']:
        w = whoosh(0.5); h = len(w) // 2
        sfx.add(t - 0.25, w[:h], 0.1, -0.5); sfx.add(t - 0.25 + h / SR, w[h:], 0.1, 0.5)
    # outdoor air + a few birds in the daytime
    sfx.add(0, np.vstack([bandpass(rs.randn(n), 120, 2500)] * 2) / 90, 1.0)
    for t in np.arange(1.0, M['sad'], 2.7):
        x = ar(0.12); f = 3800 + 900 * np.sin(2 * np.pi * 9 * x)
        sfx.add(t + rs.uniform(0, 1), np.sin(np.cumsum(2 * np.pi * f / SR)) * np.sin(np.pi * x / 0.12), 0.012, rs.uniform(-0.6, 0.6))
    rev = np.zeros((2, n)); d = 2.0; x = ar(d)
    for c in range(2):
        ir = bandpass(rs.randn(len(x)), 200, 7000) * np.exp(-x * 6.9 / d); ir[:int(0.012 * SR)] = 0
        ir /= np.sqrt(np.sum(ir ** 2)); rev[c] = fftconv(send.x[c], ir)[:n]
    m = int(total * SR)
    return (mus.x + rev * 0.8)[:, :m], sfx.x[:, :m]
