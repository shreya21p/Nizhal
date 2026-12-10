import argparse, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from nizhal.synthetic import make_scene
from nizhal.pipeline import analyze
def main():
    p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,default=12); a=p.parse_args(); r=analyze(make_scene(a.seed)); print(f"usable tracks={r['diagnostics']['usable_tracks']} candidates={r['diagnostics']['candidate_pairs']} alerts={len(r['alerts'])}")
if __name__=='__main__': main()
