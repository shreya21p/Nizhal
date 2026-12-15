"""Self-contained renderer import for the standalone folder."""
from pathlib import Path
import cv2, numpy as np

def _active_window(result,now):
    latest={}
    for w in result['windows']:
        if w.get('end',w['start']+20)<=now:
            if result.get('mode')=='short_following_candidate' and now-w['end']>.401: continue
            key=(w['follower'],w['leader'])
            if key not in latest or w['start']>latest[key]['start']: latest[key]=w
    return max(latest.values(),key=lambda w:w['score'],default=None)

def _panel(frame,result,now):
    h,w=frame.shape[:2]; p=np.zeros((h,330,3),np.uint8); p[:]=(28,30,34); a=_active_window(result,now); state='NO EVIDENCE' if a is None else ('SUPPRESSED' if a.get('decision')=='suppressed' else ('REVIEW' if a['score']>=6 else ('WATCH' if a['score']>=3 else 'MONITORING'))); col=(0,80,255) if state=='REVIEW' else (0,210,255); cv2.putText(p,state,(18,35),0,.8,col,2); cv2.putText(p,f't={now:.1f}s',(18,62),0,.55,(220,220,220),1); cv2.putText(p,'Evidence',(18,93),0,.55,(200,200,200),1); s=float(a['score']) if a else 0; cv2.rectangle(p,(18,104),(300,124),(70,70,70),-1); cv2.rectangle(p,(18,104),(18+min(282,int(s/6*282)),124),col,-1)
    if a is None:
        cv2.putText(p,'Following not assessed yet',(18,155),0,.49,(0,210,255),1)
    if a is None:
        for i,notice in enumerate(result.get('display_warnings',[])[:2]):
            cv2.putText(p,notice,(18,180+i*23),0,.45,(0,210,255),1)
    if a:
        details=([f"behind {a['behind_m']:.2f}m",f"lateral {a['lateral_m']:.2f}m"] if result.get('mode')=='short_following_candidate' else [f"echoed {a['echoed']}",f"group {a['group']:.2f}"])
        gap=f"gap {a['path_gap']:.2f}m" if a['path_gap'] is not None else 'gap unavailable'
        for i,x in enumerate([f"pair {a['follower']} -> {a['leader']}",f"lag {a['lag']:.1f}s",gap,*details]): cv2.putText(p,x,(18,155+i*23),0,.52,(230,230,230),1)
    label='Short following candidate' if result.get('mode')=='short_following_candidate' else 'Following analysis only.'
    cv2.putText(p,label,(18,h-38),0,.46,(190,190,190),1); cv2.putText(p,'Human review required.',(18,h-18),0,.46,(190,190,190),1); return np.hstack([frame,p]),a

def replay(raw,result,out_dir='out',video=None,play=False,speed=1.0,start_s=0,end_s=None,codec='mp4v'):
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True); cap=cv2.VideoCapture(str(video)) if video else None; fps=float(raw.get('fps') or 5); width=int(raw.get('width') or 1000); height=int(raw.get('height') or 700); by={}
    for tid,rows in raw['tracks'].items():
        for row in rows: by.setdefault(int(row[0]),{})[int(tid)]=row
    last=max(by,default=-1); writer=None; i=round(start_s*fps); delay=max(1,int(1000/(max(speed,.05)*fps)))
    if cap and i: cap.set(cv2.CAP_PROP_POS_FRAMES,i)
    try:
        while True:
            if end_s is not None and i>=round(end_s*fps): break
            if cap:
                ok,base=cap.read()
                if not ok: break
                rows=by.get(i,{})
            else:
                if i>last: break
                base=np.zeros((height,width,3),np.uint8); base[:]=(42,48,54); rows=by.get(i,{})
                cv2.putText(base,'NIZHAL SYNTHETIC TOP-DOWN REPLAY',(25,40),0,.8,(220,220,220),2)
            if not rows and i:
                previous=max((x for x in by if x<=i),default=-100000)
                if i-previous<=raw.get('stride',1): rows=by.get(previous,{})
            active=_active_window(result,i/fps); view=base.copy(); centers={}
            for tid,b in rows.items():
                x1,y1,x2,y2=map(int,b[1:5]); c=(0,0,255) if active and tid==active['follower'] else ((0,165,255) if active and tid==active['leader'] else (80,220,80)); cv2.rectangle(view,(x1,y1),(x2,y2),c,2); cv2.putText(view,str(tid),(x1,y1-5),0,.6,c,2); centers[tid]=((x1+x2)//2,y2)
            if active and active['follower'] in centers and active['leader'] in centers: cv2.line(view,centers[active['follower']],centers[active['leader']],(0,0,255),2)
            shown,_=_panel(view,result,i/fps)
            if writer is None:
                writer=cv2.VideoWriter(str(out/'overlay.mp4'),cv2.VideoWriter_fourcc(*codec),fps,(shown.shape[1],shown.shape[0]))
                if not writer.isOpened(): raise RuntimeError('Cannot open overlay video writer')
            writer.write(shown)
            if play:
                cv2.imshow('Nizhal - human review',shown); k=cv2.waitKey(delay)&255
                if k in (27,ord('q')): break
                if k==ord(' '): cv2.waitKey(0)
            i+=1
    finally:
        if writer: writer.release()
        if cap: cap.release()
        if play: cv2.destroyAllWindows()
