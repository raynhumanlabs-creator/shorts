import sys, re, json, numpy as np, soundfile as sf
sys.path.insert(0,'.')
from script import LINES
from kokoro_onnx import Kokoro
import os
K=os.environ.get('KOKORO_DIR', os.path.expanduser('~/.cache/shorts/kokoro')) + '/'
k=Kokoro(K+'kokoro-v1.0.onnx',K+'voices-v1.0.bin'); g=k.get_voice_style
VO={'N': g('af_heart'), 'F': 0.7*g('af_bella')+0.3*g('af_nicole'), 'M': 0.6*g('am_adam')+0.4*g('am_puck')}
PITCH={}
SR=24000; rs=np.random.RandomState(3)
def bp(x,lo,hi):
    X=np.fft.rfft(x); f=np.fft.rfftfreq(len(x),1/SR); g_=np.ones_like(f)
    if lo: g_*=1/(1+(lo/np.maximum(f,1))**4)
    if hi: g_*=1/(1+(f/hi)**4)
    return np.fft.irfft(X*g_,len(x))
def eq(a):
    a=bp(a,85,None)
    X=np.fft.rfft(a); f=np.fft.rfftfreq(len(a),1/SR)
    X*=1+0.25*np.exp(-((f-3200)/1500)**2)-0.12*np.exp(-((f-300)/150)**2)
    return np.fft.irfft(X,len(a))
def comp(a):
    env=np.sqrt(np.convolve(a**2,np.ones(240)/240,'same'))+1e-6
    thr=np.percentile(env,90)*0.6; gain=np.where(env>thr,(thr/env)**0.35,1.0)
    return a*np.convolve(gain,np.ones(120)/120,'same')
def room(a):
    n=int(0.3*SR); ir=rs.randn(n)*np.exp(-np.arange(n)/(0.045*SR)); ir=np.convolve(ir,np.ones(10)/10,'same'); ir/=np.sqrt(np.sum(ir**2))
    w=np.convolve(a,ir)[:len(a)+n]; o=np.pad(a,(0,n)); o[:len(w)]+=0.06*w; return o
def breath(d=0.28):
    n=int(d*SR); x=np.linspace(0,1,n); y=bp(rs.randn(n),400,2600)*np.sin(np.pi*x)**2
    return y/np.abs(y).max()*0.012
def say(text, sp, spd):
    f=PITCH.get(sp,1.0)
    a,_=k.create(text,voice=VO[sp],speed=spd*rs.uniform(0.97,1.03)/f,lang='en-us')
    nz=np.where(np.abs(a)>0.01)[0]; a=a[max(0,nz[0]-300):nz[-1]+600]
    if f!=1.0: a=np.interp(np.arange(0,len(a)-1,1/f),np.arange(len(a)),a)
    return a
meta=[]
for i,(sc,sp,tx,spd) in enumerate(LINES):
    parts=[p.strip() for p in re.split(r'(?<=[.?!])\s+', tx) if p.strip()]
    out=[]
    if sp=='N' and i>0: out.append(breath())
    for j,p in enumerate(parts):
        out.append(say(p,sp,spd))
        if j<len(parts)-1:
            gap=0.32 if p.endswith('...') else rs.uniform(0.1,0.2)
            out.append(np.zeros(int(gap*SR)))
    a=np.concatenate(out)
    if sp=='T':
        tt=np.arange(len(a))/SR
        a=0.85*a+0.15*a*np.sin(2*np.pi*60*tt)
        a=bp(a,260,4200)
        pk=np.abs(a).max(); a=np.round(a/pk*96)/96*pk
    a=room(comp(eq(a))); a=a/np.sqrt(np.mean(a[np.abs(a)>0.005]**2))*0.085
    nz=np.where(np.abs(a)>0.004)[0]; a=a[:nz[-1]+1200]
    sf.write(f'vo/{i:02d}.wav',a,SR); meta.append(dict(i=i,scene=sc,sp=sp,text=tx,dur=len(a)/SR))
    print(i,sp,round(len(a)/SR,2))
json.dump(meta,open('vo/meta.json','w'),indent=1)
print('total',round(sum(m['dur'] for m in meta),2))
