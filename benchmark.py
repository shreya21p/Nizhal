"""Constructed movement cases reusing the existing simulator's schema."""
import numpy as np
from .synthetic import make_scene


def cases(seed):
    raw=make_scene(seed,seconds=60); n=len(raw['tracks'][20]); t=np.arange(n)/raw['fps']
    leader=np.c_[100+10*t,320+160*np.sin(t/4)]
    lag=15
    follower=np.vstack([leader[:1].repeat(lag,axis=0),leader[:-lag]])
    follower+=np.random.default_rng(seed).normal(0,2,follower.shape)
    def scene(points):
        return {**raw,'tracks':{tid:[[i,float(x-15),float(y-70),float(x+15),float(y),.95]
                                   for i,(x,y) in enumerate(p)] for tid,p in points.items()}}
    yield 'delayed_bends',scene({20:leader,21:follower}),[[21,20]]
    yield 'companions',scene({20:leader,21:leader+[20,0]}),[]
    yield 'opposite_direction',scene({20:leader,21:leader[::-1]}),[]
    line=np.c_[100+10*t,np.full(n,320.)]
    yield 'queue',scene({i:line+[i*60,0] for i in range(4)}),[]
    yield 'legacy_crowd',raw,[[21,20]]
    sparse=scene({20:leader,21:follower}); sparse['tracks'][21]=sparse['tracks'][21][::20]
    yield 'sparse_copy',sparse,[[21,20]]
