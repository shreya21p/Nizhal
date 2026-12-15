import math
import numpy as np
from .config import Cfg

def _dist(a,b): return np.linalg.norm(a-b,axis=1)

def _same_direction(a,b):
    va,vb=a['velocity'],b['velocity']; sa,sb=a['speed'],b['speed']; ok=(sa>.4)&(sb>.4)&a['valid']&b['valid']
    if ok.sum()<3:return 0.
    dot=(va[ok]*vb[ok]).sum(1)/(np.linalg.norm(va[ok],axis=1)*np.linalg.norm(vb[ok],axis=1)+1e-6)
    return float((dot>.35).mean())

def candidates(tracks,cfg=Cfg()):
    ids=list(tracks); pairs=[]
    for i,a in enumerate(ids):
      for b in ids[i+1:]:
        ov=tracks[a]['valid']&tracks[b]['valid']; d=_dist(tracks[a]['pos'],tracks[b]['pos'])
        if ov.sum()*cfg.dt>=cfg.overlap_s and (d[ov]<cfg.candidate_radius_m).mean()>=.3 and _same_direction(tracks[a],tracks[b])>=.35: pairs.append((a,b))
    return pairs

def scene_prior(tracks,cfg=Cfg()):
    result={}
    for aid,a in tracks.items():
      for e in a['events']:
        n=c=0
        for bid,b in tracks.items():
          if bid==aid: continue
          if (_dist(b['pos'],np.asarray(e['location']))<1.5).any():
            n+=1; c+=any(x['kind']==e['kind'] and np.linalg.norm(np.asarray(x['location'])-e['location'])<1.5 for x in b['events'])
        result[(aid,e['kind'],round(e['time'],2))]=-math.log(np.clip((c+cfg.alpha*cfg.p0)/(n+cfg.alpha),.02,1))
    return result

def _group_probability(F,L,idx,cfg=Cfg()):
    d=_dist(F['pos'][idx],L['pos'][idx]); together=float(np.median(d)<2.5)
    fi=np.where(F['valid'])[0]; li=np.where(L['valid'])[0]
    common=float(len(fi)>0 and len(li)>0 and abs(fi[0]-li[0])*cfg.dt<3 and np.linalg.norm(F['pos'][idx[0]]-L['pos'][idx[0]])<2.5 and together)
    return max(common,float(np.clip((1.2-np.median(d))/.6,0,1)))

def score_window(F,L,start,end,prior,cfg=Cfg()):
    t=F['time']; window=(t>=start)&(t<end); overlap=F['valid']&L['valid']
    if (window&overlap).sum()<.6*window.sum(): return None
    idx=np.where(window&overlap)[0]
    if len(idx)<3:return None
    d0=float(_dist(F['pos'][idx],L['pos'][idx]).mean()); best=(float('inf'),0)
    for tau in np.arange(cfg.lag_min_s,cfg.lag_max_s+cfg.dt/2,cfg.dt):
      j=np.round(idx-tau/cfg.dt).astype(int); safe=np.clip(j,0,len(t)-1); ok=(j>=0)&(j<len(t))&F['valid'][idx]&L['valid'][safe]
      if ok.mean()<.6:continue
      d=float(_dist(F['pos'][idx[ok]],L['pos'][j[ok]]).mean())
      if d<best[0]:best=(d,tau)
    if not np.isfinite(best[0]) or d0<1e-3:return None
    ds,tau=best; gain=max(0,1-ds/d0); clos=float(np.clip((3-ds)/2,0,1)); j=np.round(idx-tau/cfg.dt).astype(int)
    ok=(j>=0)&(j<len(t))&F['valid'][idx]&L['valid'][np.clip(j,0,len(t)-1)]
    leader=L['pos'][j[ok]]; disp=np.linalg.norm(leader[-1]-leader[0]); path=np.linalg.norm(np.diff(leader,axis=0),axis=1).sum(); info=float(np.clip((path/max(disp,1e-6)-1)/.25,0,1))
    trail=gain*clos*(.25+.75*info); persist=float((_dist(F['pos'][idx],L['pos'][idx])<=8).mean()); echo=[]; ew=0
    for e in L['events']:
      if start<=e['time']<end:
        matches=[x for x in F['events'] if x['kind']==e['kind'] and e['time']+cfg.lag_min_s<=x['time']<=min(end,e['time']+cfg.lag_max_s) and np.linalg.norm(np.asarray(x['location'])-e['location'])<=1.6]
        if matches: echo.append(e); ew+=prior.get((next((k for k,v in tracks_global.items() if v is L),-1),e['kind'],round(e['time'],2)),0)
    group=_group_probability(F,L,idx,cfg); raw=.55*ew+2*trail+.8*persist-1.6; q=min(F['quality'],L['quality'])
    return {'e':raw*(1-group)*q if raw>0 else raw,'lag':tau,'path_gap':ds,'echoed':len(echo),'trail':float(trail),'persist':persist,'group':float(group),'direction':_same_direction(F,L)}

tracks_global={}
def pair_scores(tracks,pair,cfg=Cfg()):
    global tracks_global; tracks_global=tracks; prior=scene_prior(tracks,cfg); a,b=pair; t=tracks[a]['time']; out=[]
    for start in np.arange(t[0],t[-1]-cfg.window_s+cfg.dt,cfg.step_s):
      for f,l in [(a,b),(b,a)]:
        z=score_window(tracks[f],tracks[l],start,start+cfg.window_s,prior,cfg)
        if z: out.append({'start':float(start),'follower':f,'leader':l,**z})
    return out
