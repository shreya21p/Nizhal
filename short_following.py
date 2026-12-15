"""Optional short-horizon movement-pattern detector; no activity labels as inputs.

Uses two seconds of co-visible motion, ordered trailing geometry and delayed path
agreement. This emits a review candidate, not the original 20-second alert.
"""
from dataclasses import replace
import numpy as np
from .config import Cfg
from .trajectories import make_grid


def analyze_short(raw):
    cfg=replace(Cfg(),dt=.1,min_track_s=1.,max_gap_s=.4)
    tracks=make_grid(raw['tracks'],raw['fps'],raw['width'],raw['height'],cfg,calib=raw.get('calib'))
    windows=[]; alerts=[]; runs={}; last_alert={}
    for f,F in tracks.items():
        for l,L in tracks.items():
            if f==l: continue
            t=F['time']; valid=F['valid']&L['valid']; key=(f,l)
            for end in np.arange(2.,t[-1]+.01,.2):
                idx=np.flatnonzero((t>=end-2)&(t<end)&valid)
                if len(idx)<18: runs[key]=0; continue
                fv=F['velocity'][idx]; lv=L['velocity'][idx]
                fs=np.linalg.norm(fv,axis=1); ls=np.linalg.norm(lv,axis=1)
                direction=lv/(ls[:,None]+1e-8); separation=F['pos'][idx]-L['pos'][idx]
                behind=-(separation*direction).sum(1)
                lateral=np.abs(separation[:,0]*direction[:,1]-separation[:,1]*direction[:,0])
                agreement=(fv*lv).sum(1)/(fs*ls+1e-8)
                base=np.linalg.norm(separation,axis=1).mean(); best=(np.inf,0.)
                for lag in np.arange(.4,3.01,.1):
                    j=np.rint(idx-lag/cfg.dt).astype(int); safe=np.clip(j,0,len(t)-1)
                    ok=(j>=0)&L['valid'][safe]
                    if ok.mean()<.7: continue
                    gap=np.linalg.norm(F['pos'][idx[ok]]-L['pos'][j[ok]],axis=1).mean()
                    if gap<best[0]: best=(float(gap),float(lag))
                gap,lag=best
                hit=bool(np.median(fs)>.6 and np.median(ls)>.6 and
                         (agreement>.8).mean()>=.85 and (behind>1.).mean()>=.85 and
                         np.median(behind)<6 and np.median(lateral)<.8 and
                         gap<.8 and gap/max(base,1e-8)<.55)
                runs[key]=runs.get(key,0)+1 if hit else 0
                w={'start':float(end-2),'end':float(end),'follower':f,'leader':l,
                   'score':float(min(runs[key],3)*2),'trail':float(max(0,1-gap/max(base,1e-8))) if np.isfinite(gap) else 0.,
                   'lag':lag,'path_gap':gap if np.isfinite(gap) else None,'echoed':0,'group':0.,
                   'decision':'scored','motion_match':hit,'suppression_reasons':[],
                   'rejection_reasons':[] if hit else ['short_motion_requirements'],
                   'behind_m':float(np.median(behind)),'lateral_m':float(np.median(lateral))}
                windows.append(w)
                if runs[key]>=3:
                    if key in last_alert and end-last_alert[key]['end']<.41:
                        last_alert[key]['end']=float(end)
                    else:
                        alert={'follower':f,'leader':l,'start':float(end-2),'end':float(end),
                               'emitted_at':float(end),'peak':6.,'decision':'human_review',
                               'kind':'short_following_candidate','reasons':{'lag_s':lag,'path_gap_m':gap,
                               'behind_m':float(np.median(behind)),'lateral_m':float(np.median(lateral))}}
                        alerts.append(alert);last_alert[key]=alert
    from .pipeline import analysis_health
    return {'tracks':tracks,'windows':windows,'alerts':alerts,'analysis':analysis_health(windows,alerts),
            'mode':'short_following_candidate','window_s':2.,'threshold':6.,
            'diagnostics':{'input_tracks':len(raw['tracks']),'usable_tracks':len(tracks)},
            'limitations':['Short trailing motion is a review candidate, not evidence of intent.',
                           'Development/demo detector, not independently validated accuracy.']}
