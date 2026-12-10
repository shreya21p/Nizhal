"""Standalone YOLO + ByteTrack extractor."""
import argparse,json
from pathlib import Path
def main():
    p=argparse.ArgumentParser(); p.add_argument('video'); p.add_argument('--weights',default='yolov8n.pt'); p.add_argument('--out',default='out'); p.add_argument('--stride',type=int,default=1); p.add_argument('--conf',type=float,default=.25); p.add_argument('--imgsz',type=int,default=960); p.add_argument('--device',default=None); a=p.parse_args()
    import cv2
    from ultralytics import YOLO
    cap=cv2.VideoCapture(a.video)
    if not cap.isOpened(): raise SystemExit(f'Cannot open video: {a.video}')
    fps=float(cap.get(cv2.CAP_PROP_FPS) or 30); width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
    model=YOLO(a.weights); tracks={}; detections=0; frames=0; kw={'source':a.video,'classes':[0],'conf':a.conf,'imgsz':a.imgsz,'tracker':'bytetrack.yaml','persist':True,'stream':True,'vid_stride':a.stride,'verbose':False}
    if a.device is not None: kw['device']=a.device
    for sample_no,r in enumerate(model.track(**kw)):
        frames+=1
        if r.boxes.id is None: continue
        for box,tid,conf in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.id.int().cpu().tolist(),r.boxes.conf.cpu().tolist()):
            detections+=1; tracks.setdefault(int(tid),[]).append([sample_no*a.stride,*box,float(conf)])
    Path(a.out).mkdir(parents=True,exist_ok=True); payload={'coords':'pixel','fps':fps,'stride':a.stride,'width':width,'height':height,'tracks':tracks}; Path(a.out,'tracks.json').write_text(json.dumps(payload,indent=2))
    print(f'Processed {frames} sampled frames; detections={detections}; tracks={len(tracks)}; fps={fps:g}; size={width}x{height}')
    if detections==0: raise SystemExit('No person detections. Check video, weights, device, and --conf.')
if __name__=='__main__': main()
