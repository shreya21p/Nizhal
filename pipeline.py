import json
from pathlib import Path
from .config import Cfg
from .trajectories import make_grid
from .features import candidates,pair_scores
from .scene import classify_scene

def analyze(raw,cfg=Cfg()):
    tracks=make_grid(raw['tracks'],raw['fps'],raw.get('width',0),raw.get('height',0),cfg,calib=raw.get('calib'))
    pairs=candidates(tracks,cfg); scene=classify_scene(tracks,cfg); alerts=[]; windows=[]; accum={}
    for pair in pairs:
      for w in pair_scores(tracks,pair,cfg):
        key=(w['follower'],w['leader']); w={**w,'end':w['start']+cfg.window_s,'decision':'candidate'}; windows.append(w)
    # Flowchart branch: suppress a person who appears to copy many different
    # people. This is usually a crowd/guard/group explanation, not target-specific following.
    leader_sets={}
    for w in windows:
        if w['trail']>=.25 and w['path_gap']<=4: leader_sets.setdefault(w['follower'],set()).add(w['leader'])
    many={k for k,v in leader_sets.items() if len(v)>=cfg.follows_many_min_leaders}
    for w in windows:
        reasons=[]; factor=1.
        # Echoed turns/stops alone are common in crowds. Require actual path copying.
        if w['trail']<cfg.min_trail_score: reasons.append('insufficient_path_copying'); factor*=0.
        if w['follower'] in many: reasons.append('follows_many_people'); factor*=0.
        if scene['queue_like'] or scene['elevator_or_escalator']: reasons.append('queue_or_group_scene'); factor*=cfg.queue_penalty
        if scene['corridor_forced']: reasons.append('forced_narrow_corridor'); factor*=cfg.corridor_penalty
        w['suppression_reasons']=reasons; w['decision']='suppressed' if reasons else 'scored'; w['e']*=factor
        key=(w['follower'],w['leader']); s=max(0,.97*accum.get(key,0)+w['e']); accum[key]=s; w['score']=s
        if s>=cfg.threshold and not reasons: alerts.append({'follower':key[0],'leader':key[1],'start':w['start'],'end':w['start']+cfg.window_s,'peak':s,'reasons':{'median_lag':w['lag'],'mean_path_gap':w['path_gap'],'echoed_events':w['echoed'],'max_trail_score':w['trail']},'decision':'human_review'})
    # collapse duplicate overlapping alert windows
    compact=[]
    for a in sorted(alerts,key=lambda a:(a['follower'],a['leader'],a['start'])):
      if compact and compact[-1]['follower']==a['follower'] and compact[-1]['leader']==a['leader'] and a['start']<=compact[-1]['end']+cfg.step_s: compact[-1]['end']=a['end']; compact[-1]['peak']=max(compact[-1]['peak'],a['peak'])
      else: compact.append(a)
    return {'tracks':tracks,'windows':windows,'alerts':compact,'analysis':analysis_health(windows,compact), 'baseline':baseline(tracks,cfg),'scene_context':scene,'diagnostics':{'input_tracks':len(raw['tracks']),'usable_tracks':len(tracks),'candidate_pairs':len(pairs),'track_quality':{str(k):v['quality'] for k,v in tracks.items()},'follows_many_suppressed':sorted(many)}}

def analysis_health(windows,alerts):
    """Distinguish unavailable/suppressed analysis from an evaluated negative."""
    from collections import Counter
    suppressed=sum(w.get('decision')=='suppressed' for w in windows)
    warnings=[]
    if not windows:
        status='not_assessed'; warnings.append('No eligible following windows. Zero alerts cannot establish absence of a pattern.')
    elif suppressed==len(windows):
        status='all_suppressed'; warnings.append('Every following window was suppressed by heuristic rules. Review suppression reasons.')
    elif alerts: status='review'
    else: status='no_following_alert'
    return {'target':'persistent_following_only','status':status,'warnings':warnings,
            'windows':len(windows),'suppressed_windows':suppressed,'scored_windows':len(windows)-suppressed,
            'suppression_counts':dict(Counter(reason for w in windows for reason in w.get('suppression_reasons',[])))}
def baseline(tracks,cfg=Cfg()):
    out=[]; ids=list(tracks)
    import numpy as np
    for i,a in enumerate(ids):
      for b in ids[i+1:]:
        d=np.linalg.norm(tracks[a]['pos']-tracks[b]['pos'],axis=1); sec=float(((d>=.8)&(d<=6)&tracks[a]['valid']&tracks[b]['valid']).sum()*cfg.dt)
        if sec>=15: out.append({'pair':[a,b],'seconds':sec})
    return out
def save_report(result,path):
    serial={k:v for k,v in result.items() if k not in ('tracks',)}
    Path(path).write_text(json.dumps(serial,indent=2,default=float))
