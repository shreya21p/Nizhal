"""Standalone Nizhal CLI. Run this file from inside the nizhal folder."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from nizhal.config import Cfg
from nizhal.pipeline import analyze, save_report
from nizhal.synthetic import make_scene
from nizhal.plots import plot_result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--synthetic',action='store_true'); p.add_argument('--seed',type=int,default=0); p.add_argument('--tracks'); p.add_argument('--video'); p.add_argument('--calib'); p.add_argument('--out',default='out'); p.add_argument('--play',action='store_true'); p.add_argument('--no-render',action='store_true'); p.add_argument('--speed',type=float,default=1.0); a=p.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if a.synthetic: raw=make_scene(a.seed)
    elif a.tracks: raw=json.loads(Path(a.tracks).read_text())
    else: raise SystemExit('Choose --synthetic or --tracks')
    if a.calib: raw['calib']=json.loads(Path(a.calib).read_text())
    result=analyze(raw,Cfg()); (out/'tracks.json').write_text(json.dumps(raw,indent=2)); save_report(result,out/'report.json'); plot_result(result,out/'evidence_plots.png')
    if not a.no_render:
        from render import replay
        replay(raw,result,out,video=a.video,play=a.play,speed=a.speed)
    print(json.dumps({'diagnostics':result['diagnostics'],'alerts':result['alerts']},indent=2))
if __name__=='__main__': main()
