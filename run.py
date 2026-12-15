"""Standalone Nizhal CLI. Run this file from inside the nizhal folder."""
import argparse, json, sys
from pathlib import Path
from bootstrap import bootstrap
bootstrap()
from nizhal.config import Cfg
from nizhal.pipeline import analyze, save_report
from nizhal.synthetic import make_scene
from nizhal.plots import plot_result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--synthetic',action='store_true'); p.add_argument('--seed',type=int,default=0)
    p.add_argument('--tracks'); p.add_argument('--video'); p.add_argument('--calib'); p.add_argument('--out',default='out')
    p.add_argument('--play',action='store_true'); p.add_argument('--no-render',action='store_true')
    p.add_argument('--speed',type=float,default=1.0); p.add_argument('--weights',default='yolov8n.pt')
    p.add_argument('--stride',type=int,default=1); p.add_argument('--device'); p.add_argument('--imgsz',type=int,default=960)
    p.add_argument('--mode',choices=['standard','short'],default='standard')
    p.add_argument('--conf',type=float,default=.25); p.add_argument('--tracker',default='bytetrack.yaml')
    p.add_argument('--rotation',type=int,choices=[0,90,180,270],default=0)
    a=p.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if a.synthetic: raw=make_scene(a.seed)
    elif a.tracks: raw=json.loads(Path(a.tracks).read_text())
    elif a.video:
        from track import extract_tracks
        raw=extract_tracks(a.video,a.weights,a.stride,conf=a.conf,imgsz=a.imgsz,device=a.device,tracker=a.tracker,rotation=a.rotation)
    else: raise SystemExit('Choose --synthetic, --tracks, or --video')
    if a.calib: raw['calib']=json.loads(Path(a.calib).read_text())
    if a.mode=='short':
        from nizhal.short_following import analyze_short
        result=analyze_short(raw)
    else: result=analyze(raw,Cfg())
    (out/'tracks.json').write_text(json.dumps(raw,indent=2)); save_report(result,out/'report.json'); plot_result(result,out/'evidence_plots.png')
    if not a.no_render:
        from render import replay
        replay(raw,result,out,video=a.video,play=a.play,speed=a.speed,codec='avc1' if a.mode=='short' else 'mp4v')
    print(json.dumps({'diagnostics':result['diagnostics'],'alerts':result['alerts']},indent=2))
if __name__=='__main__': main()
