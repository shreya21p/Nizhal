"""Standalone YOLO + ByteTrack extractor."""
import argparse,json
from pathlib import Path
def extract_tracks(video, weights='yolov8n.pt', stride=1, conf=.25, imgsz=960, device=None, start_frame=0, end_frame=None, tracker='bytetrack.yaml', rotation=0):
    """Reusable extractor; frame IDs always refer to the original video."""
    from types import SimpleNamespace
    if stride < 1 or start_frame < 0: raise ValueError('Invalid stride or start frame')
    if end_frame is not None and end_frame <= start_frame: raise ValueError('end_frame must exceed start_frame')
    return _extract(SimpleNamespace(video=str(video),weights=weights,stride=stride,conf=conf,imgsz=imgsz,
                                   device=device,start_frame=start_frame,end_frame=end_frame,tracker=tracker,rotation=rotation))

def main():
    p=argparse.ArgumentParser(); p.add_argument('video'); p.add_argument('--weights',default='yolov8n.pt'); p.add_argument('--out',default='out'); p.add_argument('--stride',type=int,default=1); p.add_argument('--conf',type=float,default=.25); p.add_argument('--imgsz',type=int,default=960); p.add_argument('--device',default=None); p.add_argument('--start-frame',type=int,default=0); p.add_argument('--end-frame',type=int); a=p.parse_args()
    payload=extract_tracks(a.video,a.weights,a.stride,a.conf,a.imgsz,a.device,a.start_frame,a.end_frame)
    Path(a.out).mkdir(parents=True,exist_ok=True); Path(a.out,'tracks.json').write_text(json.dumps(payload,indent=2))
    print(f"Extracted {len(payload['tracks'])} tracks; fps={payload['fps']:g}; size={payload['width']}x{payload['height']}")
    if not payload['tracks']: raise SystemExit('No person detections. Check video, weights, device, and --conf.')

def _extract(a):
    import time
    started=time.perf_counter()
    import cv2
    from detection_geometry import rotate_frame,restore_boxes
    from ultralytics import YOLO
    cap=cv2.VideoCapture(a.video)
    if not cap.isOpened(): raise SystemExit(f'Cannot open video: {a.video}')
    fps=float(cap.get(cv2.CAP_PROP_FPS) or 30); width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
    model=YOLO(a.weights); tracks={}; frames=0
    # Decode explicitly so stride/start offsets remain correct across Ultralytics versions.
    cap=cv2.VideoCapture(a.video)
    if a.start_frame: cap.set(cv2.CAP_PROP_POS_FRAMES,a.start_frame)
    kw={'classes':[0],'conf':a.conf,'imgsz':a.imgsz,'tracker':a.tracker,'persist':True,'verbose':False}
    if a.device is not None: kw['device']=a.device
    frame_no=a.start_frame
    try:
        while a.end_frame is None or frame_no<a.end_frame:
            ok,frame=cap.read()
            if not ok: break
            if (frame_no-a.start_frame)%a.stride==0:
                frames+=1
                r=model.track(rotate_frame(frame,a.rotation),**kw)[0]
                if r.boxes is not None and r.boxes.id is not None:
                    boxes=restore_boxes(r.boxes.xyxy.cpu().tolist(),width,height,a.rotation)
                    for box,tid,confidence in zip(boxes.tolist(),r.boxes.id.int().cpu().tolist(),r.boxes.conf.cpu().tolist()):
                        tracks.setdefault(int(tid),[]).append([frame_no,*box,float(confidence)])
            frame_no+=1
    finally: cap.release()
    return {'coords':'pixel','fps':fps,'stride':a.stride,'width':width,'height':height,'tracks':tracks,
            'sampled_frames':frames,'start_frame':a.start_frame,'end_frame':frame_no,
            'extraction':{'elapsed_s':time.perf_counter()-started,'weights':a.weights,'imgsz':a.imgsz,
                          'confidence':a.conf,'device':a.device,'sampled_frames':frames,
                          'ultralytics_version':__import__('ultralytics').__version__,'rotation':a.rotation,'tracker':a.tracker}}
if __name__=='__main__': main()
