"""Build explicit, ground-truth-checked positive/negative real-video demos."""
import argparse
import html
import json
import hashlib
from pathlib import Path
from bootstrap import bootstrap
bootstrap()
from nizhal.short_following import analyze_short
from nizhal.pipeline import save_report,analyze
from tracking_eval import associate,associate_centres
from camera_demo import read_annotations,video_info


def export_excerpt(source,target,start,end):
    import cv2
    cap=cv2.VideoCapture(str(source)); fps=cap.get(cv2.CAP_PROP_FPS)
    if start: cap.set(cv2.CAP_PROP_POS_FRAMES,start)
    writer=cv2.VideoWriter(str(target),cv2.VideoWriter_fourcc(*'avc1'),fps,
                           (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
    if not writer.isOpened(): raise ValueError('H.264 encoder unavailable')
    try:
        frame=start
        while end is None or frame<end:
            ok,image=cap.read()
            if not ok: break
            writer.write(image);frame+=1
    finally: cap.release();writer.release()


def extract():
    from track import extract_tracks
    for name,source,start,end,rotation in [
        ('following','data/behave/1-11200.avi',6000,6600,0),
        ('companions','out/camera-demo/companions_split/source.mp4',0,None,270),
        ('fight','out/camera-demo/fight_chase/source.mp4',0,None,270)]:
        directory=Path('out/improved')/name;directory.mkdir(parents=True,exist_ok=True)
        print(f'Extracting {name}',flush=True)
        raw=extract_tracks(source,'data/yolov8s.pt',stride=2,conf=.05,imgsz=960,device='cpu',
                           start_frame=start,end_frame=end,tracker='bytetrack_sensitive.yaml',rotation=rotation)
        (directory/'tracks.json').write_text(json.dumps(raw,indent=2))


def build(out):
    from render import replay,_active_window
    from nizhal.plots import plot_result
    out.mkdir(parents=True,exist_ok=True)
    reference=json.loads(Path('data/behave/processed/tracks.json').read_text())
    events=json.loads(Path('data/behave/processed/events.json').read_text())
    positive=next(e for e in events if e['label']=='Following')
    records=[]
    for name,source,start,end in [('following','data/behave/1-11200.avi',6000,6600),
                                  ('companions','out/camera-demo/companions_split/source.mp4',0,None)]:
        directory=out/name;directory.mkdir(exist_ok=True)
        raw=json.loads((Path('out/improved')/name/'tracks.json').read_text())
        if name=='following':
            raw['calib']=reference['calib'];gt=reference
        else:
            raw['calib']={'image_pts':[[64,88],[211,40],[349,184],[39,187]],
                          'world_pts':[[0,6.715],[11.16,6.70],[15.45,1.90],[0,0]]}
            gt,_=read_annotations(Path('data/caviar/companions_split/mws1gt.xml'),video_info(source),2)
        result=analyze_short(raw)
        standard=analyze(raw)
        mapping,identity=associate_centres(raw,gt)
        _,localization=associate(raw,gt)
        if name=='following':
            source_pair=sorted(i for group in positive['groups'] for i in group)
            matching=[a for a in result['alerts'] if
                      sorted([mapping.get(a['follower'],-1),mapping.get(a['leader'],-1)])==source_pair and
                      positive['start']<=a['emitted_at']<positive['end']]
            passed=bool(matching)
            expected={'activity':'Following','participants':source_pair,'start_s':positive['start'],
                      'end_s':positive['end'],'source':'Original BEHAVE markup, groups retained in source order',
                      'direction_policy':'Participant-pair match; source actor-order wording is ambiguous. Model direction follows measured trailing motion.'}
            first=min((a['emitted_at'] for a in matching),default=None)
            delay=first-positive['start'] if first is not None else None
            if matching:
                active=_active_window(result,first+.05)
                assert active and active['score']>=6,'Positive result must actually appear in the replay'
        else:
            passed=not result['alerts'] and bool(result['windows']);first=None;delay=None
            expected={'activity':'Meet / walk together / split','following_alert_expected':False,
                      'source':'CAVIAR Meet_WalkSplit scenario; no-following is the declared demo expectation, not a dedicated CAVIAR stalking label'}
        save_report(result,directory/'report.json')
        save_report(standard,directory/'standard_report.json')
        (directory/'tracks.json').write_text(json.dumps(raw,indent=2));plot_result(result,directory/'evidence_plots.png')
        export_excerpt(source,directory/'source.mp4',start,end)
        replay(raw,result,directory,video=source,start_s=start/raw['fps'],
               end_s=end/raw['fps'] if end else None,codec='avc1')
        record={'case':name,'passed_demo_expectation':passed,'reference':expected,
                'short_following_review_candidates':len(result['alerts']),'standard_20s_alerts':len(standard['alerts']),
                'analysis_windows':len(result['windows']),'first_matched_emission_s':first,
                'delay_from_source_event_s':delay,'source_video_offset_s':start/raw['fps'],
                'alerts':result['alerts'],'identity_association':identity,'iou_localization_diagnostic':localization,
                'extraction':raw['extraction']}
        records.append(record)
        (directory/'evaluation.json').write_text(json.dumps(record,indent=2))
    comparisons=[]
    for name,cid,xml in [('companions','companions_split','mws1gt.xml'),('fight','fight_chase','fcgt.xml')]:
        raw=json.loads((Path('out/improved')/name/'tracks.json').read_text())
        gt,_=read_annotations(Path('data/caviar')/cid/xml,video_info(Path('out/camera-demo')/cid/'source.mp4'),2)
        _,metric=associate(raw,gt); before=json.loads((Path('out/camera-demo')/cid/'inspection.json').read_text())['association']
        comparisons.append({'clip':cid,'before_coverage':before['annotated_box_coverage'],
                            'after_coverage':metric['annotated_box_coverage'],'matched_after':metric['matched_annotated_boxes'],
                            'reference_boxes':metric['annotated_boxes_at_sampled_frames']})
    summary={'cases':records,'tracking_comparison':comparisons,
             'weights_sha256':hashlib.sha256(Path('data/yolov8s.pt').read_bytes()).hexdigest(),
             'limitations':['Selected development demos; not independent generalization accuracy.',
                            'Short-following review mode is separate from the unchanged 20-second scorer.',
                            'Annotations are used only for evaluation, never as detections or score inputs.',
                            'BEHAVE event pair is matched with documented centroid identity association; IoU coverage remains separately visible.',
                            'No fight/fall action classifier has been added.']}
    (out/'evaluation.json').write_text(json.dumps(summary,indent=2))
    write_page(summary,out)
    print(json.dumps({'demo_results':[{k:r[k] for k in ['case','passed_demo_expectation','short_following_review_candidates','analysis_windows','first_matched_emission_s','delay_from_source_event_s']} for r in records],
                      'tracking_comparison':comparisons},indent=2))
    if not all(r['passed_demo_expectation'] for r in records): raise SystemExit('Demo expectation failed; inspect evaluation.json')


def write_page(summary,out):
    cards=[]
    for r in summary['cases']:
        name=r['case'];positive=name=='following';title='Following: matched positive' if positive else 'Companions: matched negative'
        jump=r['first_matched_emission_s']-r['source_video_offset_s'] if positive and r['first_matched_emission_s'] else 8.
        details=(f"Source following interval: {r['reference']['start_s']:.2f}–{r['reference']['end_s']:.2f}s. Model emitted at {r['first_matched_emission_s']:.2f}s, delay {r['delay_from_source_event_s']:.2f}s. In this exported clip, the review appears at {jump:.2f}s." if positive and r['first_matched_emission_s'] else
                 f"Expected: no following review alert for companions meeting and splitting. Actual: {r['short_following_review_candidates']} candidates across {r['analysis_windows']} assessed windows.")
        cards.append(f'''<article><h2>{title}</h2><p>{html.escape(details)}</p><p><b>{r['short_following_review_candidates']} short-following review candidates</b> · expectation {'matched' if r['passed_demo_expectation'] else 'FAILED'}</p>
<button data-video="model-{name}" data-time="{jump:.2f}">Jump to {'review' if positive else 'companions'}</button>
<div class="players"><section><h3>Actual camera footage</h3><video controls playsinline preload="metadata" src="{name}/source.mp4"></video></section><section><h3>Model detections and short-following review</h3><video id="model-{name}" controls playsinline preload="metadata" src="{name}/overlay.mp4"></video></section></div>
<p><a href="{name}/overlay.mp4">Open model replay</a> · <a href="{name}/evaluation.json">Ground-truth comparison</a> · <a href="{name}/report.json">All model windows</a> · <a href="{name}/evidence_plots.png">Plot</a></p>
<details><summary>Reference labels and model identity association</summary><pre>{html.escape(json.dumps({'reference':r['reference'],'identity':r['identity_association'],'localization':r['iou_localization_diagnostic']},indent=2))}</pre></details></article>''')
    (out/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Nizhal · Verified development demos</title><style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:0 24px;background:#101820;color:#edf3f7}article{border:1px solid #536c7c;border-radius:14px;background:#1a2a35;padding:24px;margin:24px 0}p{line-height:1.6}a{color:#96dbff}.players{display:grid;grid-template-columns:1fr 1fr;gap:24px}video{width:100%;height:380px;background:#080d12}button{padding:10px 18px;background:#bfe7ff;color:#10212e;border:0;border-radius:8px;cursor:pointer}pre{white-space:pre-wrap}.note{color:#ffdc9b}@media(max-width:850px){.players{grid-template-columns:1fr}video{height:auto}}</style>
<h1>Nizhal · Ground-truth-checked development demos</h1><p>Two real-camera examples: a following review candidate and companions with no following candidate. Boxes in the model replay are actual YOLO + ByteTrack outputs.</p><p class="note">This is a new short-following review mode (2 seconds of motion plus persistence), separate from the existing 20-second detector. These selected development examples do not establish independent accuracy. Reference labels never generate the predictions.</p>'''+''.join(cards)+
    '<h2>Tracking improvement</h2><pre>'+html.escape(json.dumps(summary['tracking_comparison'],indent=2))+'</pre><p class="note">Matching coverage is a diagnostic against available person boxes, not overall accuracy. A fight classifier remains unavailable.</p><p><a href="evaluation.json">Complete evaluation and limitations</a></p><p>Data: University of Edinburgh BEHAVE; EC Funded CAVIAR project / IST 2001 37540.</p><script>document.querySelectorAll("button[data-video]").forEach(b=>b.onclick=()=>{let v=document.getElementById(b.dataset.video);v.currentTime=Number(b.dataset.time);v.play().catch(()=>{});});</script></html>')


def main():
    p=argparse.ArgumentParser();p.add_argument('--extract',action='store_true');p.add_argument('--out',type=Path,default=Path('out/working-demo'));args=p.parse_args()
    if args.extract: extract()
    build(args.out)


if __name__=='__main__':main()
