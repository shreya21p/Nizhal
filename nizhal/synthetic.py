import numpy as np
from .config import Cfg

def make_scene(seed=0, seconds=30, fps=5):
    rng=np.random.default_rng(seed); n=int(seconds*fps); tracks={}
    for tid in range(6):
        p=np.cumsum(rng.normal(0,.18,(n,2)),axis=0); p-=p.min(0); p*=np.array([20/max(p[:,0].max(),1),10/max(p[:,1].max(),1)])
        tracks[tid]=[[i,p[i,0]*50,p[i,1]*50,p[i,0]*50+30,p[i,1]*50+70,.9] for i in range(n) if rng.random()>.03]
    base=np.c_[np.linspace(2,18,n),np.ones(n)*5]
    lead=20; follow=21
    tracks[lead]=[[i,base[i,0]*50,base[i,1]*50,base[i,0]*50+30,base[i,1]*50+70,.95] for i in range(n)]
    lag=round(3*fps); fp=np.vstack([base[:1].repeat(lag,0),base[:-lag]])+rng.normal(0,.08,(n,2)); tracks[follow]=[[i,fp[i,0]*50,fp[i,1]*50,fp[i,0]*50+30,fp[i,1]*50+70,.95] for i in range(n)]
    return {'tracks':tracks,'fps':fps,'width':1000,'height':700}
