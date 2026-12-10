import numpy as np
from scipy.signal import savgol_filter
from .config import Cfg

def _events(pos, speed, cfg):
    n=len(pos); ev=[]; stop_n=max(1,round(cfg.stop_s/cfg.dt)); turn_n=max(1,round(cfg.turn_window_s/cfg.dt))
    low=speed<cfg.stop_speed
    i=0
    while i<n:
        if low[i]:
            j=i
            while j<n and low[j]: j+=1
            if j-i>=stop_n: ev.append({'kind':'stop','time':(i+j-1)*cfg.dt,'location':pos[min(n-1,(i+j-1)//2)].tolist()})
            i=j
        else:i+=1
    heading=np.unwrap(np.arctan2(np.diff(pos[:,1],prepend=pos[0,1]),np.diff(pos[:,0],prepend=pos[0,0])))
    hits=[]
    for i in range(turn_n,n):
        if speed[i]>cfg.turn_speed and abs(np.angle(np.exp(1j*(heading[i]-heading[i-turn_n]))))>np.deg2rad(cfg.turn_deg): hits.append(i)
    for i in hits:
        if not ev or ev[-1]['kind']!='turn' or i-(ev[-1]['time']/cfg.dt)>turn_n: ev.append({'kind':'turn','time':i*cfg.dt,'location':pos[i].tolist()})
    return ev

def make_grid(tracks, fps, width, height, cfg=Cfg(), coords='pixel', calib=None):
    from .geometry import foot_points, pixels_to_world
    maxf=max((max(v[0] for v in rows) for rows in tracks.values()), default=0); t=np.arange(0,(maxf+1)/fps,cfg.dt); out={}
    all_heights=[float(row[4]-row[2]) for rows in tracks.values() for row in rows if len(row)>=5 and row[4]>row[2]]
    global_px_per_m=float(np.median(all_heights)/1.7) if all_heights else 1.
    for tid, rows in tracks.items():
        a=np.asarray(rows,float); times=a[:,0]/fps; xy=pixels_to_world(foot_points(a[:,1:5]),calib,px_per_m=global_px_per_m if not calib else None)
        if times[-1]-times[0]<cfg.min_track_s: continue
        valid=(t>=times[0])&(t<=times[-1]); x=np.full((len(t),2),np.nan); x[valid]=np.c_[np.interp(t[valid],times,xy[:,0]),np.interp(t[valid],times,xy[:,1])]
        real=np.zeros(len(t),bool); real[np.searchsorted(t,times.clip(t[0],t[-1]))]=True; q=np.convolve(real.astype(float),np.ones(max(1,round(cfg.max_gap_s/(2*cfg.dt)))),'same')>0
        if len(t)>=7: smooth=savgol_filter(np.nan_to_num(x,nan=0),7,2,axis=0)
        else: smooth=x
        vel=np.gradient(smooth,cfg.dt,axis=0); speed=np.linalg.norm(vel,axis=1)
        out[int(tid)]={'time':t,'pos':smooth,'velocity':vel,'speed':speed,'quality':float(q[valid].mean() if valid.any() else 0),'events':_events(smooth,speed,cfg),'valid':valid}
    return out
