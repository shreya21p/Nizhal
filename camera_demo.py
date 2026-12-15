"""Small CAVIAR real-camera gallery, reusing Nizhal's detector and scorer."""
import argparse
import hashlib
import html
import json
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

SOURCE='https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/'
CLIPS=[
    {'id':'fight_chase','name':'Fight_Chase','set':1,'xml':'fcgt.xml',
     'title':'Fight and chase','situation':'Two people meet, fight, then chase.',
     'scope':'Stress test: fighting recognition is outside the following scorer.'},
    {'id':'fall','name':'Rest_FallOnFloor','set':1,'xml':'rffgt.xml',
     'title':'Person falls on the floor','situation':'A person falls and remains on the floor.',
     'scope':'Stress test: fall recognition is outside the following scorer.'},
    {'id':'companions_split','name':'Meet_WalkSplit','set':1,'xml':'mws1gt.xml',
     'title':'Companions meet, walk and split','situation':'People meet, walk together, then separate.',
     'scope':'Relevant negative example: group walking should not imply persistent following.'},
    {'id':'crossing_paths','name':'EnterExitCrossingPaths1cor','set':2,'xml':'ceecp1gt.xml',
     'title':'Crossing paths at a shop','situation':'People cross paths near a shop entrance.',
     'scope':'Relevant negative example: brief proximity should not imply persistent following.'},
    {'id':'corridor','name':'WalkByShop1cor','set':2,'xml':'cwbs1gt.xml',
     'title':'Shared corridor walking','situation':'A couple browses while others enter or leave shops.',
     'scope':'Relevant negative example: a shared route can explain similar trajectories.'},
]


def file_url(clip,name):
    return f"https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA{clip['set']}/{clip['name']}/{name}"


def fetch(data):
    data.mkdir(parents=True,exist_ok=True)
    provenance={}
    for clip in CLIPS:
        directory=data/clip['id']; directory.mkdir(exist_ok=True)
        for name in (clip['name']+'.mpg',clip['xml']):
            target=directory/name; url=file_url(clip,name)
            if not target.exists() or not target.stat().st_size:
                print(f'Downloading {clip["id"]}/{name}',flush=True)
                temporary=target.with_suffix(target.suffix+'.part')
                with urllib.request.urlopen(url,timeout=120) as response,temporary.open('wb') as output:
                    import shutil
                    shutil.copyfileobj(response,output)
                temporary.replace(target)
            provenance[f'{clip["id"]}/{name}']={'url':url,'bytes':target.stat().st_size,
                'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
    (data/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=Path('data/caviar'))
    p.add_argument('--out',type=Path,default=Path('out/camera-demo')); p.add_argument('--download',action='store_true')
    p.add_argument('--download-only',action='store_true'); p.add_argument('--weights',default='data/yolov8n.pt')
    p.add_argument('--stride',type=int,default=2); p.add_argument('--device',default='cpu'); p.add_argument('--refresh',action='store_true')
    a=p.parse_args()
    if a.download or a.download_only: fetch(a.data)
    if a.download_only: return
    build(a)


def build(args):
    from bootstrap import bootstrap
    bootstrap()
    from track import extract_tracks
    from nizhal.pipeline import analyze,save_report
    from nizhal.plots import plot_result
    from nizhal.config import Cfg
    from render import replay
    import cv2
    args.out.mkdir(parents=True,exist_ok=True); records=[]
    for clip in CLIPS:
        directory=args.out/clip['id']; directory.mkdir(exist_ok=True)
        source=args.data/clip['id']/(clip['name']+'.mpg')
        print(f'Processing {clip["title"]}',flush=True)
        started=time.perf_counter()
        metadata=video_info(source)
        gt,labels=read_annotations(args.data/clip['id']/clip['xml'],metadata,args.stride)
        # Homography published for the lobby only. Corridor uses the original global-scale fallback.
        calib={'image_pts':[[64,88],[211,40],[349,184],[39,187]],
               'world_pts':[[0,6.715],[11.16,6.70],[15.45,1.90],[0,0]]} if clip['set']==1 else None
        fingerprint={'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                     'weights_sha256':hashlib.sha256(Path(args.weights).read_bytes()).hexdigest(),
                     'stride':args.stride,'imgsz':960,'conf':.20,'device':args.device}
        cache=directory/'extraction.json'
        raw=None
        if not args.refresh and cache.exists() and json.loads(cache.read_text())==fingerprint:
            cached=json.loads((directory/'tracks.json').read_text())
            if cached.get('end_frame')==metadata['frames']: raw=cached
        if raw is None:
            raw=extract_tracks(source,args.weights,stride=args.stride,conf=.20,imgsz=960,device=args.device)
            (directory/'tracks.json').write_text(json.dumps(raw,indent=2))
            cache.write_text(json.dumps(fingerprint,indent=2))
        if calib: raw['calib']=calib
        result=analyze(raw,Cfg()); save_report(result,directory/'report.json')
        plot_result(result,directory/'evidence_plots.png')
        convert_video(source,directory/'source.mp4')
        # Use an annotated nontrivial activity as the poster when possible.
        notable=next((e for e in labels if e['label'] in ('fighting','drop down','falling','collapse','fallen','running')),None)
        poster_frame=round((notable['start_s']+notable['end_s'])/2*metadata['fps']) if notable else metadata['frames']//2
        cap=cv2.VideoCapture(str(source)); cap.set(cv2.CAP_PROP_POS_FRAMES,poster_frame); ok,frame=cap.read(); cap.release()
        if not ok: raise ValueError(f'Cannot decode poster for {source}')
        cv2.imwrite(str(directory/'poster.jpg'),frame)
        from tracking_eval import associate
        _,association=associate(raw,gt)
        record={**clip,'video':metadata,'annotation_intervals':labels,
                'following_alerts':len(result['alerts']),'diagnostics':result['diagnostics'],
                'analysis_windows':len(result['windows']),
                'following_status':('Review following-pattern alerts' if result['alerts'] else
                    ('No persistent following pattern flagged' if result['windows'] else
                     'Insufficient continuous evidence for the 20-second following window')),
                'scene_context':result['scene_context'],'extraction':raw['extraction'],
                'association':association,'calibration':'published lobby homography' if calib else 'approximate global scale',
                'elapsed_s':time.perf_counter()-started,'fingerprint':fingerprint}
        from camera_audit import add_diagnostics,comparison_image
        add_diagnostics(record,result); comparison_image(record,raw,gt,directory)
        save_report(result,directory/'report.json')
        replay(raw,result,directory,video=directory/'source.mp4',codec='avc1')
        records.append(record)
        (directory/'inspection.json').write_text(json.dumps(record,indent=2))
        write_gallery(records,args.out)
    summary={'dataset':'CAVIAR','source_page':SOURCE,'clips':records,
             'scope':'Detector and following-pattern scorer only; no fight or fall classifier.',
             'evaluation':'Activity labels are dataset annotations. Diagnostic tracking coverage uses IoU assignment, not official MOT metrics.'}
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps([{'clip':r['id'],'seconds':r['video']['duration_s'],
                      'tracks':r['diagnostics']['input_tracks'],'following_alerts':r['following_alerts']} for r in records],indent=2))
    print(f'Gallery: {args.out/"index.html"}',flush=True)


def video_info(path):
    import cv2
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened(): raise ValueError(f'Cannot open {path}')
    fps=cap.get(cv2.CAP_PROP_FPS); frames=0
    if fps<=0: cap.release(); raise ValueError(f'Invalid video FPS: {path}')
    # MPEG container frame-count estimates can be wildly wrong (4 vs hundreds).
    # Count actual decoded camera frames before aligning annotation timestamps.
    while True:
        ok,_=cap.read()
        if not ok: break
        frames+=1
    if not frames: cap.release(); raise ValueError(f'No decoded frames: {path}')
    info={'fps':fps,'frames':frames,'width':int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
          'height':int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),'duration_s':frames/fps}
    cap.release(); return info


def read_annotations(path,metadata,stride):
    tracks=defaultdict(list); labelled_frames=defaultdict(set)
    root=ET.parse(path).getroot()
    for frame in root.findall('frame'):
        number=int(frame.attrib['number'])
        if number<0 or number>=metadata['frames']: continue
        for obj in frame.findall('objectlist/object'):
            box=obj.find('box')
            if box is None: continue
            x,y,w,h=(float(box.attrib[k]) for k in ('xc','yc','w','h'))
            if number%stride==0: tracks[obj.attrib['id']].append([number,x-w/2,y-h/2,x+w/2,y+h/2,1.])
        for element in frame.iter():
            label=(element.text or '').strip().lower()
            if element.tag in ('context','situation') and label not in ('','immobile','walking','moving','inactive'):
                labelled_frames[label].add(number)
            if element.tag=='movement' and label=='running': labelled_frames[label].add(number)
    intervals=[]
    for label,frames in labelled_frames.items():
        runs=[]
        for number in sorted(frames):
            if runs and number==runs[-1][1]+1: runs[-1][1]=number
            else: runs.append([number,number])
        for start,end in runs:
            intervals.append({'label':label,'start_s':start/metadata['fps'],'end_s':(end+1)/metadata['fps'],
                              'source':'CAVIAR annotation, not a Nizhal prediction'})
    return {**metadata,'tracks':dict(tracks),'stride':stride},sorted(intervals,key=lambda e:e['start_s'])


def convert_video(source,destination):
    """H.264 copy of the actual camera frames for browser/QuickTime playback."""
    import cv2
    metadata=video_info(source)
    writer=cv2.VideoWriter(str(destination),cv2.VideoWriter_fourcc(*'avc1'),metadata['fps'],
                           (metadata['width'],metadata['height']))
    if not writer.isOpened(): raise RuntimeError('H.264 encoder unavailable; install an OpenCV build with avc1 support')
    cap=cv2.VideoCapture(str(source)); count=0
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            writer.write(frame); count+=1
    finally: cap.release(); writer.release()
    if not count: raise ValueError(f'No decoded frames in {source}')


def write_gallery(records,out):
    cards=[]
    for r in records:
        cid=r['id']; esc=html.escape
        warnings=''.join(f'<li>{esc(w)}</li>' for w in r.get('health_warnings',[]))
        coverage=r['association']['annotated_box_coverage']
        coverage_text=f'{coverage:.1%}' if coverage is not None else 'unavailable'
        comparison=(f'<details><summary>Inspect annotated people versus tracked detections</summary><p>Reference annotations appear on the left; actual tracked detections on the right.</p><img style="width:100%" src="{cid}/detection_comparison.jpg" alt="Annotation versus detection comparison"></details>' if r.get('inspection_frame') else '')
        buttons=''.join(f'<button data-video="source-{cid}" data-time="{e["start_s"]:.2f}">'
                        f'{esc(e["label"])} · {e["start_s"]:.1f}s</button>'
                        for e in r['annotation_intervals'] if e['end_s']-e['start_s']>=.4)
        cards.append(f'''<article id="{cid}"><h2>{esc(r['title'])}</h2><p>{esc(r['situation'])}</p>
<div class="players"><section><h3>Camera footage</h3><video id="source-{cid}" controls playsinline preload="metadata" poster="{cid}/poster.jpg" src="{cid}/source.mp4"></video></section>
<section><h3>Nizhal tracking + following score</h3><video controls playsinline preload="metadata" poster="{cid}/poster.jpg" src="{cid}/overlay.mp4"></video></section></div>
<div class="events"><span>Jump to dataset-labelled activity:</span> {buttons or 'No nontrivial activity intervals in this annotation.'}</div>
<p class="scope">{esc(r['scope'])}</p><p><strong>{esc(r['following_status'])}</strong></p><p>{r['following_alerts']} following alerts · {r['video']['duration_s']:.1f}s · {r['diagnostics']['input_tracks']} tracked IDs · {r['diagnostics']['usable_tracks']} tracks pass duration filter · {r['analysis_windows']} analysis windows</p>
<p><strong>{r.get('health_warning_count',0)} analysis warnings</strong> · Annotated person-box matching coverage: {coverage_text} (diagnostic, not overall detection accuracy).</p><ul class="scope">{warnings}</ul>{comparison}
<p><a href="{cid}/source.mp4">Open camera video</a> · <a href="{cid}/overlay.mp4">Open tracked video</a> · <a href="{cid}/report.json">Model report</a> · <a href="{cid}/evidence_plots.png">Evidence plot</a> · <a href="{cid}/inspection.json">Labels and diagnostics</a></p></article>''')
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Nizhal · Real camera scenarios</title>
<style>body{font:16px system-ui;background:#101820;color:#edf3f7;max-width:1400px;margin:36px auto;padding:0 24px}p{line-height:1.6}a{color:#9adcf8}article{background:#1b2934;border:1px solid #40535f;border-radius:16px;padding:24px;margin:28px 0}.players{display:grid;grid-template-columns:1fr 1fr;gap:24px}video{display:block;width:100%;height:360px;object-fit:contain;background:#080d12}button{background:#293d4d;color:#eaf3f7;border:1px solid #6e8799;border-radius:8px;padding:8px;margin:4px;cursor:pointer}.events{margin-top:16px}.scope{color:#ffdc9b}nav a{display:inline-block;margin:8px 18px 8px 0}@media(max-width:850px){.players{grid-template-columns:1fr}video{height:auto;min-height:200px}}</style>
<h1>Nizhal · Real camera scenarios</h1><p><a href="../working-demo/index.html">Open the improved, ground-truth-checked following and companions demos</a></p><p>Five surveillance-camera examples from CAVIAR. Watch the actual footage beside the existing detector and following-pattern analysis.</p>
<p class="scope">Fight, fall and other activity names below come from the dataset. Nizhal currently scores persistent following; its output does not classify fighting or falling.</p><nav>'''+''.join(f'<a href="#{r["id"]}">{html.escape(r["title"])}</a>' for r in records)+'''</nav>'''+''.join(cards)+'''
<footer><p>Data: EC Funded CAVIAR project / IST 2001 37540. <a href="https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/">Original source and attribution terms</a>. Staged research scenarios. Incomplete annotations and short clips limit evaluation. <a href="summary.json">Run summary</a>.</p></footer>
<script>document.querySelectorAll('button[data-video]').forEach(b=>b.addEventListener('click',()=>{const v=document.getElementById(b.dataset.video);v.currentTime=Number(b.dataset.time);v.play().catch(()=>{});}));</script></html>'''
    (out/'index.html').write_text(page)


if __name__=='__main__': main()
