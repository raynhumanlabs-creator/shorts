"""Beat + SFX for 'What if every man turned into a good boy'.

A groove built on what music-cognition research links to sustained attention and the urge to move:
- tempo in the 100-125 BPM band that listeners rate highest for 'groove' (118 BPM here);
- medium syncopation (an offbeat kick and bass), which Witek et al. (2014) found maximises pleasure and wanting to move;
- swung 16th hats with accents, so the pulse is predictable but never flat;
- a pattern break every 4 bars (drop-out or fill), riser-and-drop at the climax, and hits synced to cuts,
  because small surprises in a predictable pattern keep re-capturing attention.
"""
import numpy as np
from music4 import SR, Bus, piano, chord, kick, snare, hat, rim, bass, noise_burst, whoosh, bandpass, fftconv, ar

rs = np.random.RandomState(77)

def clap():
    out = np.zeros(int(0.3 * SR))
    for k, d in enumerate((0.0, 0.011, 0.023)):
        x = ar(0.25 if k == 2 else 0.02); y = bandpass(rs.randn(len(x)), 900, 6000) * np.exp(-x * (18 if k == 2 else 160))
        i = int(d * SR); out[i:i + len(y)] += y[:len(out) - i]
    return out / np.abs(out).max()

def sub(f=45, d=1.6):
    x = ar(d); fr = f * (1 + 1.5 * np.exp(-x * 12))
    return np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-x * 2.2) * np.minimum(1, x / 0.003)

def boing(d=0.45):
    x = ar(d); f = 180 + 520 * (1 - np.exp(-x * 9)) * (1 + 0.15 * np.sin(2 * np.pi * 18 * x) * np.exp(-x * 5))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-x * 5) * np.minimum(1, x / 0.004)

def ding(n=88):
    f = 440 * 2 ** ((n - 69) / 12); x = ar(1.2)
    return (np.sin(2 * np.pi * f * x) + 0.4 * np.sin(2 * np.pi * 2.76 * f * x) * np.exp(-x * 6)) * np.exp(-x * 3.5) * np.minimum(1, x / 0.002)

def bark(f0=470):
    d = 0.16; x = ar(d); f = f0 * (1 + 0.5 * np.exp(-x * 30)) * (1 - 0.25 * x / d)
    ph = np.cumsum(2 * np.pi * f / SR)
    y = sum(np.sin(k * ph) / k ** 0.9 for k in range(1, 9)) + 0.6 * rs.randn(len(x))
    y = bandpass(np.pad(y, (0, 512)), 280, 4000)[:len(x)] * (1 - np.exp(-x * 300)) * np.exp(-x * 5 / d)
    return y / np.abs(y).max()

PROG = [(45, [57, 60, 64, 67]), (41, [57, 60, 64, 65]), (48, [55, 60, 64, 67]), (43, [55, 59, 62, 67])]   # Am7 Fmaj7 C G
PROG_END = [(48, [55, 60, 64, 67]), (43, [55, 59, 62, 67]), (45, [57, 60, 64, 67]), (41, [57, 60, 64, 65])]  # C G Am F
HOOK = [(0, 76), (3, 79), (6, 81), (8, 79), (10, 76), (11, 74), (14, 72)]

def make(total, M):
    n = int(total * SR) + SR
    mus, send, sfx = Bus(n), Bus(n), Bus(n)
    beat = 60 / 118; st = beat / 4
    def groove(t0, t1, prog, energy=1.0, bar0=0):
        b = 0
        while True:
            tb = t0 + b * 16 * st
            if tb >= t1 - 0.05: break
            root, ch = prog[(b + bar0) % 4]
            last = (b + bar0) % 4 == 3; brk = 'drop' if ((b + bar0) // 4) % 2 else 'fill'
            for s in range(16):
                t = tb + s * st + (0.055 * st if s % 2 else 0)
                if t >= t1: break
                dropped = last and brk == 'drop' and s >= 12
                if s in (0, 3, 8, 10) and not dropped: mus.add(t, kick(), 0.55 * energy)
                if s in (4, 12) and not dropped:
                    mus.add(t, clap(), 0.26 * energy, 0.05); mus.add(t, snare(), 0.1 * energy, -0.05)
                if s in (7, 15) and not dropped: mus.add(t, rim(), 0.05 * energy, -0.3)
                if not dropped: mus.add(t, hat(), (0.07 if s % 4 == 2 else 0.035) * energy, 0.35)
                if last and brk == 'fill' and s >= 12: mus.add(t, snare(), 0.06 + 0.03 * (s - 12), -0.1)
                bn = {0: root, 3: root, 6: root + 12, 8: root, 10: root + 7, 14: root + 12}.get(s)
                if bn is not None and not dropped: mus.add(t, bass(bn - 12, st * 1.6), 0.42 * energy, 0.0)
                if s in (2, 10) and not dropped:
                    chord(mus, t, ch, 0.38 * energy, 0.14, 0.003, 0.15, send, 0.12)
            if b % 2 == 1:
                for s, nn in HOOK:
                    t = tb + s * st
                    if t < t1 - 0.05 and not (last and brk == 'drop' and s >= 12):
                        y = piano(nn, 0.5 * energy, 0.18); mus.add(t, y, 0.6, 0.3); send.add(t, y, 0.18)
            b += 1
        return b
    # ---- main groove: from frame 1 up to the jealous dogs ----
    groove(0.0, M['jealous'], PROG)
    # ---- the jealous dogs: half-time suspense ----
    t = M['jealous']
    while t < M['rise0'] - 0.05:
        mus.add(t, kick(0.6, 5), 0.5); mus.add(t, bass(33, beat * 1.8), 0.45)
        chord(mus, t, [57, 60, 64], 0.3, beat * 1.8, 0.01, 0.0, send, 0.3)
        mus.add(t + beat, clap(), 0.18)
        t += 2 * beat
    # ---- the wave: riser, accelerating roll, drop ----
    r0, tc = M['rise0'], M['crash']; d = tc - r0; x = ar(d)
    nz = rs.randn(len(x)); out = np.zeros(len(x)); seg = int(0.05 * SR)
    for i in range(0, len(x), seg):
        p = i / len(x); lo = 300 + 5000 * p ** 2
        out[i:i + seg] = bandpass(nz[i:i + seg + 2048], lo, lo * 2.2)[:len(out[i:i + seg])]
    out *= (x / d) ** 1.6
    mus.add(r0, out / np.abs(out).max(), 0.22, 0.0)
    for i, f in enumerate(np.linspace(45, 33, 6)): mus.add(r0 + i * d / 6, bass(int(f), d / 6), 0.35 + 0.05 * i)
    t = tc - 2.2
    while t < tc - 0.02:
        p = (t - (tc - 2.2)) / 2.2; mus.add(t, snare(), 0.06 + 0.12 * p, 0.0); t += beat / (2 + 6 * p)
    mus.add(tc, kick(0.8, 3), 1.0); mus.add(tc, sub(), 0.9); sfx.add(tc, noise_burst(1.6, 2000, 12000, 2.5), 0.35, 0.0)
    for i in range(26):
        tb = r0 + 0.8 + (d - 0.8) * (i / 26) ** 0.7 + rs.uniform(-0.1, 0.1)
        sfx.add(tb, bark(rs.uniform(380, 650)), 0.02 + 0.06 * (i / 26), rs.uniform(-0.8, 0.8))
    x = ar(d + 0.6); rum = bandpass(rs.randn(len(x)), 30, 400) * np.minimum(1, (x / d) ** 2)
    sfx.add(r0, rum / np.abs(rum).max(), 0.25, 0.0)
    # ---- the ending: groove back, brighter ----
    groove(M['end'], total, PROG_END, energy=0.85)
    # ---- sound effects ----
    for t in M['pops']: sfx.add(t, boing(), 0.18, 0.0); sfx.add(t, noise_burst(0.25, 800, 6000, 18), 0.08, 0.0)
    for t in M['perks']: sfx.add(t, ding(88), 0.1, 0.3); sfx.add(t + 0.09, ding(93), 0.08, 0.3)
    for t in M['hops']: sfx.add(t, boing(0.25), 0.06, 0.0)
    for k, t in enumerate(M['barks']): sfx.add(t, bark(430 if k % 2 == 0 else 520), 0.13, -0.3 if k % 2 == 0 else 0.3)
    sfx.add(M['bin'], noise_burst(0.25, 60, 900, 16), 0.2, 0.3)
    for t in M['cuts']:
        w = whoosh(0.45); h = len(w) // 2
        sfx.add(t - 0.22, w[:h], 0.07, -0.5); sfx.add(t - 0.22 + h / SR, w[h:], 0.07, 0.5)
    sfx.add(0, np.vstack([bandpass(rs.randn(n), 120, 2500)] * 2) / 110, 1.0)
    rev = np.zeros((2, n)); d = 1.6; x = ar(d)
    for c in range(2):
        ir = bandpass(rs.randn(len(x)), 200, 7000) * np.exp(-x * 6.9 / d); ir[:int(0.012 * SR)] = 0
        ir /= np.sqrt(np.sum(ir ** 2)); rev[c] = fftconv(send.x[c], ir)[:n]
    m = int(total * SR)
    return (mus.x + rev * 0.6)[:, :m], sfx.x[:, :m]
