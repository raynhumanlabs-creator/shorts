"""Score + SFX for 'Why your dog hates the vacuum' (reuses the sampled-piano engine in music4.py)."""
import numpy as np
from music4 import SR, Bus, piano, chord, kick, snare, hat, rim, bass, noise_burst, whoosh, bandpass, fftconv, ar

rs = np.random.RandomState(11)

def squeak(d=0.22, f0=1700, f1=2600):
    x = ar(d); f = np.linspace(f0, f1, len(x)) * (1 + 0.03 * np.sin(2 * np.pi * 28 * x))
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.3 * np.sin(4 * np.pi * np.cumsum(f) / SR)
    return y * np.sin(np.pi * x / d) ** 0.6

def bark(f0=520):
    d = 0.16; x = ar(d); f = f0 * (1 + 0.5 * np.exp(-x * 30)) * (1 - 0.25 * x / d)
    ph = np.cumsum(2 * np.pi * f / SR)
    y = sum(np.sin(k * ph) / k ** 0.9 for k in range(1, 9)) + 0.6 * rs.randn(len(x))
    y = bandpass(np.pad(y, (0, 512)), 300, 4000)[:len(x)] * (1 - np.exp(-x * 300)) * np.exp(-x * 5 / d)
    return y / np.abs(y).max()

def make(total, M):
    n = int(total * SR) + SR
    mus, send, sfx = Bus(n), Bus(n), Bus(n)
    tt = np.arange(n) / SR
    # ---------- "monster" groove: D minor, 104 bpm, low piano ostinato ----------
    beat = 60 / 104; t_end = M['squeak']
    prog = [(38, [62, 65, 69]), (38, [62, 65, 70]), (34, [62, 65, 70]), (33, [61, 64, 69])]
    b = 0
    while b * 4 * beat < t_end:
        tb = b * 4 * beat; root, ch = prog[b % 4]
        for e in range(8):
            t = tb + e * beat / 2
            if t >= t_end: break
            nn = root + 12 + (12 if e % 4 == 3 else 0)
            y = piano(nn, 0.6, 0.16); mus.add(t, y, 0.8, -0.25); send.add(t, y, 0.12)
            mus.add(t + (0.03 * beat if e % 2 else 0), hat(), 0.08 if e % 2 == 0 else 0.05, 0.35)
        if tb + 1.5 * beat < t_end: chord(mus, tb + 1.5 * beat, ch, 0.55, 0.12, 0.004, 0.15, send, 0.15)
        if tb + 3.5 * beat < t_end: chord(mus, tb + 3.5 * beat, ch, 0.5, 0.12, 0.004, 0.15, send, 0.15)
        for kb in (0, 2.5):
            if tb + kb * beat < t_end: mus.add(tb + kb * beat, kick(), 0.5)
        for sb in (1, 3):
            if tb + sb * beat < t_end: mus.add(tb + sb * beat, snare(), 0.24, -0.1)
        b += 1
    # record-scratch stop on Mister Squeaks
    x = ar(0.35); sc = bandpass(rs.randn(len(x)), 400, 5000) * np.sin(np.pi * x / 0.35) * (1 + np.sin(2 * np.pi * 14 * x))
    sfx.add(t_end - 0.05, sc / np.abs(sc).max(), 0.16)
    # ---------- sad piano ----------
    t = t_end + 0.25
    for k, (root, ch, mel) in enumerate([(38, [57, 62, 65], 74), (34, [58, 62, 65], 72), (36, [55, 60, 64], 69)]):
        if t >= M['rescue'] - 0.2: break
        mus.add(t, piano(root, 0.45, 2.4), 0.9, -0.2)
        chord(mus, t + 0.05, [c + 12 for c in ch], 0.32, 2.0, 0.09, 0.1, send, 0.35)
        y = piano(mel, 0.45, 1.6); mus.add(t + 0.6, y, 0.7, 0.2); send.add(t + 0.6, y, 0.4)
        t += 1.7
    # ---------- warm rescue + ending: F major ----------
    t = M['rescue']; k = 0
    wprog = [(41, [57, 60, 65], 77), (36, [55, 60, 64], 76), (38, [57, 62, 65], 74), (34, [58, 62, 65], 72)]
    bb = 60 / 76
    while t < total - 0.3:
        root, ch, mel = wprog[k % 4]
        mus.add(t, piano(root, 0.5, 2.6), 0.9, -0.2)
        for e, idx in enumerate((0, 1, 2, 1)):
            te = t + e * bb * 0.5
            if te < total: y = piano(ch[idx] + 12, 0.4, 0.9); mus.add(te, y, 0.7, 0.15); send.add(te, y, 0.3)
        y = piano(mel, 0.52, 1.6); mus.add(t + bb, y, 0.8, 0.2); send.add(t + bb, y, 0.35)
        if M['rescue'] + 1.0 < t < M['end_scene']: mus.add(t, kick(0.5, 9), 0.25)
        t += 2 * bb; k += 1
    # ---------- sound effects ----------
    for td in M['doors']:
        sfx.add(td + 0.02, noise_burst(0.04, 2500, 9000, 140), 0.12, 0.5)
        x = ar(0.45); cr = np.sin(2 * np.pi * np.cumsum(320 + 90 * np.sin(2 * np.pi * 3 * x) + 40 * rs.randn(len(x))) / SR) * np.sin(np.pi * x / 0.45)
        sfx.add(td + 0.03, bandpass(cr, 200, 2500), 0.03, 0.5)
    for a, z in M['vac']:
        d = z - a; x = ar(d); env = np.minimum(1, x / 0.35) * np.clip((d - x) / 0.25, 0, 1)
        hum = sum(np.sin(2 * np.pi * 118 * k * x * (1 + 0.002 * np.sin(2 * np.pi * 0.7 * x))) / k for k in range(1, 7))
        whine = np.sin(2 * np.pi * (2150 + 40 * np.sin(2 * np.pi * 0.5 * x)) * x)
        roar = bandpass(rs.randn(len(x)), 350, 5500)
        y = (0.5 * hum / np.abs(hum).max() + 0.12 * whine + 0.6 * roar / np.abs(roar).max()) * env
        sfx.add(a, y, 0.11, 0.35)
    ts = M['suck']
    x = ar(0.5); sl = bandpass(rs.randn(len(x)), 600, 7000) * np.sin(np.pi * x / 0.5) ** 0.5
    sfx.add(ts - 0.3, sl / np.abs(sl).max(), 0.22, 0.1); sfx.add(ts - 0.1, squeak(0.18, 2300, 1500), 0.12, 0.1)
    sfx.add(M['pop'], noise_burst(0.12, 300, 2500, 25), 0.18, 0.1)
    sfx.add(M['land'], squeak(0.2), 0.14, 0.0); sfx.add(M['land'], noise_burst(0.1, 80, 600, 30), 0.15, 0.0)
    for tb in M['barks']: sfx.add(tb, bark(rs.uniform(480, 560)), 0.1, -0.1)
    for t in M['cuts']:
        w = whoosh(0.5); h = len(w) // 2
        sfx.add(t - 0.25, w[:h], 0.12, -0.5); sfx.add(t - 0.25 + h / SR, w[h:], 0.12, 0.5)
    sfx.add(0, np.vstack([bandpass(rs.randn(n), 80, 400)] * 2) / 60, 1.0)
    rev = np.zeros((2, n)); d = 2.0; x = ar(d)
    for c in range(2):
        ir = bandpass(rs.randn(len(x)), 200, 7000) * np.exp(-x * 6.9 / d); ir[:int(0.012 * SR)] = 0
        ir /= np.sqrt(np.sum(ir ** 2)); rev[c] = fftconv(send.x[c], ir)[:n]
    m = int(total * SR)
    return (mus.x + rev * 0.8)[:, :m], sfx.x[:, :m]
