import sys, json, numpy as np, soundfile as sf
sys.path.insert(0,'.')
from script import LINES
from kokoro_onnx import Kokoro
import os
K=os.environ.get('KOKORO_DIR', os.path.expanduser('~/.cache/shorts/kokoro')) + '/'
k=Kokoro(K+'kokoro-v1.0.onnx',K+'voices-v1.0.bin')
g=k.get_voice_style
VO = {'N': g('af_heart'),
      'M': 0.6*g('am_puck')+0.4*g('am_michael'),
      'Y': 0.6*g('am_fenrir')+0.4*g('am_michael'),
      'B': 0.5*g('am_michael')+0.5*g('am_fenrir'),
      'K': 0.7*g('af_bella')+0.3*g('af_heart')}
PITCH = {'B': 1.07, 'K': 0.9}   # resample factor: >1 lower/slower, <1 higher/faster
SR=24000
def room(a):
    n=int(0.35*SR); ir=np.random.RandomState(1).randn(n)*np.exp(-np.arange(n)/(0.06*SR))
    ir=np.convolve(ir,np.ones(8)/8,'same'); ir/=np.sqrt(np.sum(ir**2))
    wet=np.convolve(a,ir)[:len(a)+n]; out=np.pad(a,(0,n)); out[:len(wet)]+=0.07*wet; return out
ONLY=set(int(x) for x in sys.argv[1].split(',')) if len(sys.argv)>1 else None
meta=[]
for i,(sc,sp,tx,spd) in enumerate(LINES):
    if ONLY is not None and i not in ONLY:
        a,_=sf.read(f'vo/{i:02d}.wav'); meta.append(dict(i=i,scene=sc,sp=sp,text=tx,dur=len(a)/SR)); continue
    f=PITCH.get(sp,1.0)
    a,sr=k.create(tx,voice=VO[sp],speed=spd/f,lang='en-us')
    nz=np.where(np.abs(a)>0.01)[0]; a=a[max(0,nz[0]-400):nz[-1]+800]
    if f!=1.0:
        x=np.arange(0,len(a)-1,1/f); a=np.interp(x,np.arange(len(a)),a)
    a=room(a); a=a/np.sqrt(np.mean(a**2))*0.075
    nz=np.where(np.abs(a)>0.004)[0]; a=a[:nz[-1]+1200]
    sf.write(f'vo/{i:02d}.wav',a,sr); meta.append(dict(i=i,scene=sc,sp=sp,text=tx,dur=len(a)/sr))
    print(i,sp,round(len(a)/sr,2))
json.dump(meta,open('vo/meta.json','w'),indent=1)
print('total',sum(m['dur'] for m in meta))
