"""Scene-level heuristics corresponding to the flowchart's innocent explanations."""
import numpy as np
from .config import Cfg

def _unit(v):
    n=np.linalg.norm(v); return v/n if n>1e-6 else np.zeros(2)

def classify_scene(tracks,cfg=Cfg()):
    ids=list(tracks); positions=[]; velocities=[]; starts=[]
    for tid in ids:
        t=tracks[tid]; ok=t['valid']&(t['speed']>.25)
        if ok.any(): positions.append(t['pos'][ok]); velocities.append(t['velocity'][ok]); starts.append(t['pos'][np.where(t['valid'])[0][0]])
    if len(positions)<3:
        return {'queue_like':False,'elevator_or_escalator':False,'corridor_forced':False,'people':len(positions),'reasons':[]}
    p=np.vstack(positions); v=np.vstack(velocities); direction=_unit(np.nanmedian(v,axis=0));
    if np.linalg.norm(direction)<1e-6: direction=np.array([1.,0.])
    lateral=p-np.outer(p@direction,direction)
    spread=float(np.percentile(np.linalg.norm(lateral-np.median(lateral,axis=0),axis=1),90))
    moving_dirs=[_unit(np.nanmedian(x,axis=0)) for x in velocities]; agreement=float(np.mean([abs(np.dot(x,direction))>.65 for x in moving_dirs]))
    queue_like=bool(len(ids)>=cfg.queue_min_people and spread<=cfg.queue_width_m and agreement>=.65)
    # Elevator/escalator proxy: several tracks begin within one compact region and
    # then leave in a common direction. This is deliberately labelled heuristic.
    s=np.asarray(starts); origin=float(np.median(np.linalg.norm(s-np.median(s,axis=0),axis=1))) if len(s) else 999
    elevator=bool(len(ids)>=cfg.queue_min_people and origin<=cfg.common_origin_radius_m and agreement>=.5)
    corridor=bool(len(ids)>=3 and spread<=cfg.corridor_width_m and agreement>=.75)
    reasons=[]
    if queue_like: reasons.append('queue_or_escalator_like_scene')
    if elevator: reasons.append('common_origin_elevator_or_group_like_scene')
    if corridor: reasons.append('narrow_corridor_forced_path')
    return {'queue_like':queue_like,'elevator_or_escalator':elevator,'corridor_forced':corridor,'people':len(ids),'lateral_spread_m':spread,'direction_agreement':agreement,'reasons':reasons}
