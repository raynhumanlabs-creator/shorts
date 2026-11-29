import sys, json, numpy as np, soundfile as sf
sys.path.insert(0,'.')
from script import LINES
from kokoro_onnx import Kokoro
import os
K=os.environ.get('KOKORO_DIR', os.path.expanduser('~/.cache/shorts/kokoro')) + '/'
k=Kokoro(K+'kokoro-v1.0.onnx',K+'voices-v1.0.bin')
NARR = k.get_voice_style('af_heart')
DOG = 0.6*k.get_voice_style('am_puck') + 0.4*k.get_voice_style('am_michael')
SR=24000
def stft(x,n=1024,h=256):
    w=np.hanning(n); x=np.pad(x,(n,n)); fr=[np.fft.rfft(w*x[i:i+n]) for i in range(0,len(x)-n,h)]; return np.array(fr)
def istft(X,L,n=1024,h=256):
    w=np.hanning(n); y=np.zeros(L+3*n); ws=np.zeros_like(y)
    for i,f in enumerate(X):
        y[i*h:i*h+n]+=w*np.fft.irfft(f,n); ws[i*h:i*h+n]+=w*w
    return (y/np.maximum(ws,1e-3))[n:n+L]
def whisper(a):
    X=stft(a); mag=np.abs(X)
    ker=np.hanning(31); ker/=ker.sum()
    env=np.array([np.convolve(m,ker,'same') for m in mag])
    f=np.fft.rfftfreq(1024,1/SR)
    tilt=np.clip((f-250)/600,0,1)*(1+0.6*np.exp(-((f-3500)/1800)**2))
    Nz=stft(np.random.RandomState(0).randn(len(a)))
    Y=env*tilt*Nz/np.maximum(np.abs(Nz),1e-9)
    return istft(Y,len(a))
def room(a):
    n=int(0.35*SR); ir=np.random.RandomState(1).randn(n)*np.exp(-np.arange(n)/(0.06*SR))
    ir=np.convolve(ir,np.ones(8)/8,'same'); ir/=np.sqrt(np.sum(ir**2))
    wet=np.convolve(a,ir)[:len(a)+n]; out=np.pad(a,(0,n)); out[:len(wet)]+=0.07*wet; return out
meta=[]
for i,(sc,sp,tx,spd) in enumerate(LINES):
    a,sr=k.create(tx,voice=DOG if sp=='D' else NARR,speed=spd,lang='en-us')
    nz=np.where(np.abs(a)>0.01)[0]; a=a[max(0,nz[0]-400):nz[-1]+800]
    if sp=='W': a=whisper(a)
    a=room(a); a=a/np.sqrt(np.mean(a**2))*(0.05 if sp=='W' else 0.075)
    nz=np.where(np.abs(a)>0.004)[0]; a=a[:nz[-1]+1200]
    sf.write(f'vo/{i:02d}.wav',a,sr); meta.append(dict(i=i,scene=sc,sp=sp,text=tx,dur=len(a)/sr))
    print(i,sp,round(len(a)/sr,2))
json.dump(meta,open('vo/meta.json','w'),indent=1)
print('total',sum(m['dur'] for m in meta))
