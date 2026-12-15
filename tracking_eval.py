"""Associate detector IDs to annotation IDs for evaluation only (not inference)."""
from collections import Counter, defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment


def associate(detected, truth, min_iou=.3, min_purity=.6):
    def by_frame(raw):
        frames=defaultdict(list)
        for tid,rows in raw['tracks'].items():
            for row in rows: frames[int(row[0])].append((int(tid),np.array(row[1:5],float)))
        return frames
    det=by_frame(detected); gt=by_frame(truth); votes=defaultdict(Counter)
    matched=annotated=0
    start=detected.get('start_frame',0)
    end=detected.get('end_frame',max(det,default=0)+1)
    for frame in range(start,end,detected.get('stride',1)):
        a=det.get(frame,[]); b=gt.get(frame,[]); annotated+=len(b)
        if not a or not b: continue
        boxes_a=np.array([box for _,box in a]); boxes_b=np.array([box for _,box in b])
        low=np.maximum(boxes_a[:,None,:2],boxes_b[None,:,:2]); high=np.minimum(boxes_a[:,None,2:],boxes_b[None,:,2:])
        intersection=np.maximum(0,high-low).prod(2)
        areas_a=(boxes_a[:,2:]-boxes_a[:,:2]).prod(1); areas_b=(boxes_b[:,2:]-boxes_b[:,:2]).prod(1)
        iou=intersection/(areas_a[:,None]+areas_b[None,:]-intersection+1e-9)
        # Threshold-aware assignment maximizes valid matches before IoU.
        cost=(iou>=min_iou).astype(float)*1000+iou
        ai,bi=linear_sum_assignment(-cost)
        for i,j in zip(ai,bi):
            if iou[i,j]>=min_iou: votes[a[i][0]][b[j][0]]+=1; matched+=1
    mapping={}; details={}
    for tid,count in votes.items():
        target,n=count.most_common(1)[0]; purity=n/sum(count.values())
        details[str(tid)]={'annotation_id':target,'matched_frames':sum(count.values()),'purity':purity}
        if purity>=min_purity and n>=5: mapping[tid]=target
    return mapping,{'mapping':mapping,'tracks':details,'matched_annotated_boxes':matched,
                    'annotated_boxes_at_sampled_frames':annotated,
                    'annotated_box_coverage':matched/annotated if annotated else None,
                    'iou_threshold':min_iou,'purity_threshold':min_purity,
                    'note':'Diagnostic IoU assignment, not official tracking metrics. Incomplete ground truth prevents detection precision claims.'}


def remap_alerts(result,mapping):
    alerts=[]; unmapped=0
    for alert in result['alerts']:
        f=mapping.get(alert['follower']); l=mapping.get(alert['leader'])
        if f is None or l is None or f==l: unmapped+=1; continue
        alerts.append({**alert,'follower':f,'leader':l})
    return {**result,'alerts':alerts},unmapped


def associate_centres(detected,truth):
    """Evaluation-only identity association for loose boxes; not localization accuracy.

    Require a dominant reference ID over several common frames. Keep IoU metrics
    alongside this diagnostic so loose annotations do not appear perfectly localized.
    """
    votes=defaultdict(Counter)
    gt=defaultdict(list)
    for tid,rows in truth['tracks'].items():
        for r in rows: gt[int(r[0])].append((int(tid),np.array(r[1:5],float)))
    frames=defaultdict(list)
    for tid,rows in detected['tracks'].items():
        for r in rows: frames[int(r[0])].append((int(tid),np.array(r[1:5],float)))
    for frame,items in frames.items():
        targets=gt.get(frame,[])
        if not targets: continue
        a=np.array([b for _,b in items]); b=np.array([b for _,b in targets])
        centres_a=(a[:,:2]+a[:,2:])/2; centres_b=(b[:,:2]+b[:,2:])/2
        cost=np.linalg.norm(centres_a[:,None]-centres_b[None,:],axis=2)/np.maximum(1,b[:,3]-b[:,1])[None,:]
        ai,bi=linear_sum_assignment(cost)
        for i,j in zip(ai,bi):
            if cost[i,j]<=1.: votes[items[i][0]][targets[j][0]]+=1
    mapping={}; details={}
    for tid,count in votes.items():
        target,n=count.most_common(1)[0]; purity=n/sum(count.values())
        details[str(tid)]={'reference_id':target,'votes':n,'purity':purity}
        if n>=3 and purity>=.9: mapping[tid]=target
    return mapping,{'method':'nearest-centroid Hungarian association, distance <= one reference box height, >=3 votes and >=90% purity',
                    'mapping':mapping,'details':details,'purpose':'identity check only; not IoU localization accuracy'}
