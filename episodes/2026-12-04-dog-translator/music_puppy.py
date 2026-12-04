"""Score + SFX for 'POV: You're a puppy on your first night home' (sampled piano engine from music4.py)."""
import numpy as np
from music4 import SR, Bus, piano, chord, kick, snare, hat, rim, bass, noise_burst, whoosh, bandpass, fftconv, ar

rs = np.random.RandomState(33)

def bell(n, vel=1.0, d=2.5):
    f = 440 * 2 ** ((n - 69) / 12); x = ar(d)
    y = np.sin(2 * np.pi * f * x + 1.4 * np.exp(-x * 3) * np.sin(2 * np.pi * 3.5 * f * x)) * np.exp(-x * 1.6)
    return y * np.minimum(1, x / 0.002) * vel

def yip(f0=950):
    d = 0.12; x = ar(d); f = f0 * (1 + 0.35 * np.exp(-x * 40)) * (1 - 0.2 * x / d)
    ph = np.cumsum(2 * np.pi * f / SR); y = sum(np.sin(k * ph) / k for k in range(1, 7)) + 0.3 * rs.randn(len(x))
    y = bandpass(np.pad(y, (0, 256)), 500, 5000)[:len(x)] * (1 - np.exp(-x * 400)) * np.exp(-x * 5 / d)
    return y / np.abs(y).max()

def whimper(d=0.9):
    x = ar(d); f = 820 - 260 * (x / d) + 25 * np.sin(2 * np.pi * 7 * x)
    y = np.sin(np.cumsum(2 * np.pi * f / SR)) + 0.35 * np.sin(2 * np.cumsum(2 * np.pi * f / SR))
    y += 0.25 * bandpass(rs.randn(len(x)), 600, 3000)
    return y * np.sin(np.pi * x / d) ** 1.5 / 1.6

def make(total, M):
    n = int(total * SR) + SR
    mus, send, sfx = Bus(n), Bus(n), Bus(n)
    tt = np.arange(n) / SR
    # hook: music-box lullaby (bells) over the sleepy close-up
    for i, nn in enumerate([84, 81, 77, 81]):
        y = bell(nn, 0.5); mus.add(0.15 + i * 0.55, y, 0.12, 0.3); send.add(0.15 + i * 0.55, y, 0.12)
    # day: curious bouncy piano, Bb major, 108 bpm
    beat = 60 / 108; t0 = M['cuts'][0] - 0.1; t_end = M['dark']
    prog = [(46, [62, 65, 70]), (41, [60, 65, 69]), (43, [62, 67, 70]), (39, [63, 67, 70])]
    mel = [77, None, 74, 77, 79, None, 77, None]
    b = 0
    while t0 + b * 4 * beat < t_end:
        tb = t0 + b * 4 * beat; root, ch = prog[b % 4]
        for e in range(8):
            t = tb + e * beat / 2 + (0.03 * beat if e % 2 else 0)
            if t >= t_end: break
            if e % 2 == 1: chord(mus, t, ch, 0.42, 0.1, 0.004, 0.1, send, 0.15)
            if e in (0, 4): mus.add(t, piano(root, 0.5, 0.3), 0.8, -0.2)
            nn = mel[e] if b % 2 == 0 else [74, None, 72, None, 70, 74, None, None][e]
            if nn: y = piano(nn, 0.48, 0.14); mus.add(t, y, 0.7, 0.3); send.add(t, y, 0.2)
            mus.add(t, hat(), 0.05 if e % 2 == 0 else 0.035, 0.35)
        for kb in (0, 2):
            if tb + kb * beat < t_end: mus.add(tb + kb * beat, kick(), 0.35)
        b += 1
    # night: lonely sparse piano + crickets
    t = M['dark'] + 0.4
    for root, ch, mel_n in [(38, [57, 62, 65], 74), (34, [58, 62, 65], 72), (36, [55, 60, 64], 67), (33, [57, 61, 64], 69)]:
        if t >= M['found'] - 0.1: break
        mus.add(t, piano(root, 0.4, 2.4), 0.8, -0.2)
        y = piano(mel_n, 0.4, 1.8); mus.add(t + 0.7, y, 0.7, 0.2); send.add(t + 0.7, y, 0.45)
        t += 1.9
    cr_t = M['dark']
    while cr_t < M['end']:
        for j in range(3):
            x = ar(0.03); c = np.sin(2 * np.pi * 4300 * x) * np.sin(np.pi * x / 0.03)
            sfx.add(cr_t + j * 0.05, c, 0.012, 0.6 if int(cr_t * 3) % 2 else -0.6)
        cr_t += rs.uniform(0.45, 0.9)
    # found: warm piano; end: lullaby with bells
    t = M['found'] + 0.6
    for k, (root, ch, mel_n) in enumerate([(41, [57, 60, 65], 77), (46, [58, 62, 65], 74), (41, [57, 60, 65], 72), (36, [55, 60, 64], 72), (41, [57, 60, 65], 77)]):
        if t >= total - 0.6: break
        mus.add(t, piano(root, 0.5, 2.4), 0.85, -0.2)
        chord(mus, t + 0.05, [c + 12 for c in ch], 0.36, 2.0, 0.08, 0.1, send, 0.35)
        y = piano(mel_n, 0.5, 1.6); mus.add(t + 0.55, y, 0.75, 0.2); send.add(t + 0.55, y, 0.4)
        if t > M['end']: yb = bell(mel_n + 12, 0.45); mus.add(t + 0.55, yb, 0.1, 0.4); send.add(t + 0.55, yb, 0.12)
        t += 1.7
    # sfx
    for t in M['tilts']:
        y = piano(86, 0.5, 0.25); sfx.add(t, y, 0.3, 0.4); send.add(t, y, 0.2)
    for t in M['yips']: sfx.add(t, yip(rs.uniform(900, 1050)), 0.1, 0.1)
    sfx.add(M['gulp'] + 0.2, np.sin(2 * np.pi * np.cumsum(np.linspace(500, 220, int(0.18 * SR))) / SR) * np.sin(np.pi * ar(0.18) / 0.18), 0.08, 0.0)
    sfx.add(M['click'], noise_burst(0.03, 2500, 9000, 180), 0.14, 0.4)
    sfx.add(M['click'] + 0.02, noise_burst(0.25, 40, 300, 14), 0.12, 0.0)
    sfx.add(M['whimper'], whimper(), 0.06, 0.1)
    for t in M['steps']: sfx.add(t, noise_burst(0.12, 50, 500, 30), 0.22, 0.5)
    for t in M['cuts']:
        w = whoosh(0.5); h = len(w) // 2
        sfx.add(t - 0.25, w[:h], 0.1, -0.5); sfx.add(t - 0.25 + h / SR, w[h:], 0.1, 0.5)
    sfx.add(0, np.vstack([bandpass(rs.randn(n), 80, 400)] * 2) / 60, 1.0)
    rev = np.zeros((2, n)); d = 2.2; x = ar(d)
    for c in range(2):
        ir = bandpass(rs.randn(len(x)), 200, 7000) * np.exp(-x * 6.9 / d); ir[:int(0.012 * SR)] = 0
        ir /= np.sqrt(np.sum(ir ** 2)); rev[c] = fftconv(send.x[c], ir)[:n]
    m = int(total * SR)
    return (mus.x + rev * 0.8)[:, :m], sfx.x[:, :m]
