"""Self-contained renderer import for the standalone folder."""
from pathlib import Path
import cv2, numpy as np

def _panel(frame,result,now):
    h,w=frame.shape[:2]; p=np.zeros((h,330,3),np.uint8); p[:]=(28,30,34); ws=[x for x in result['windows'] if x['start']+20<=now]; a=max(ws,key=lambda x:x['score'],default=None); state='ALERT' if a and a['score']>=6 else ('WATCH' if a and a['score']>=3 else 'MONITORING'); col=(0,80,255) if state=='ALERT' else (0,210,255); cv2.putText(p,state,(18,35),0,1,col,2); cv2.putText(p,f't={now:.1f}s',(18,62),0,.55,(220,220,220),1); cv2.putText(p,'Evidence',(18,93),0,.55,(200,200,200),1); s=float(a['score']) if a else 0; cv2.rectangle(p,(18,104),(300,124),(70,70,70),-1); cv2.rectangle(p,(18,104),(18+min(282,int(s/6*282)),124),col,-1)
    if a:
        for i,x in enumerate([f"pair {a['follower']} -> {a['leader']}",f"lag {a['lag']:.1f}s",f"gap {a['path_gap']:.2f}m",f"echoed {a['echoed']}",f"group {a['group']:.2f}"]): cv2.putText(p,x,(18,155+i*23),0,.52,(230,230,230),1)
    cv2.putText(p,'Pattern for human review.',(18,h-38),0,.46,(190,190,190),1); cv2.putText(p,'Not an accusation.',(18,h-18),0,.46,(190,190,190),1); return np.hstack([frame,p]),a

def replay(raw,result,out_dir='out',video=None,play=False,speed=1.0):
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True); cap=cv2.VideoCapture(str(video)) if video else None; fps=float(raw.get('fps') or 5); width=int(raw.get('width') or 1000); height=int(raw.get('height') or 700); by={}
    for tid,rows in raw['tracks'].items():
        for row in rows: by.setdefault(int(row[0]),{})[int(tid)]=row
    last=max(by,default=-1); writer=None; i=0; delay=max(1,int(1000/(max(speed,.05)*fps)))
    try:
        while True:
            if cap:
                ok,base=cap.read()
                if not ok: break
                rows=by.get(i,{})
            else:
                if i>last: break
                base=np.zeros((height,width,3),np.uint8); base[:]=(42,48,54); rows=by.get(i,{})
                cv2.putText(base,'NIZHAL SYNTHETIC TOP-DOWN REPLAY',(25,40),0,.8,(220,220,220),2)
            if not rows and i: rows=by.get(max((x for x in by if x<=i),default=0),{})
            active=max((x for x in result['windows'] if x['start']+20<=i/fps),key=lambda x:x['score'],default=None); view=base.copy(); centers={}
            for tid,b in rows.items():
                x1,y1,x2,y2=map(int,b[1:5]); c=(0,0,255) if active and tid==active['follower'] else ((0,165,255) if active and tid==active['leader'] else (80,220,80)); cv2.rectangle(view,(x1,y1),(x2,y2),c,2); cv2.putText(view,str(tid),(x1,y1-5),0,.6,c,2); centers[tid]=((x1+x2)//2,y2)
            if active and active['follower'] in centers and active['leader'] in centers: cv2.line(view,centers[active['follower']],centers[active['leader']],(0,0,255),2)
            shown,_=_panel(view,result,i/fps)
            if writer is None: writer=cv2.VideoWriter(str(out/'overlay.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(shown.shape[1],shown.shape[0]))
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
