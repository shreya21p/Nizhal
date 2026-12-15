"""Reproducible simulation and BEHAVE evaluation using the existing pipeline."""
import argparse
import html
import json
import time
from dataclasses import asdict
from pathlib import Path
from bootstrap import bootstrap
bootstrap()
from nizhal.benchmark import cases
from nizhal.config import Cfg
from nizhal.pipeline import analyze, save_report
from nizhal.plots import plot_result


def ratio(a,b):
    return a/b if b else None


def pair_metrics(rows):
    tp=fp=fn=0
    for row in rows:
        truth=set(map(tuple,row['expected_pairs'])); pred=set(map(tuple,row['predicted_pairs']))
        tp+=len(pred&truth); fp+=len(pred-truth); fn+=len(truth-pred)
    return {'tp':tp,'fp':fp,'fn':fn,'precision':ratio(tp,tp+fp),'recall':ratio(tp,tp+fn),
            'f1':ratio(2*tp,2*tp+fp+fn),'cases':len(rows)}


def event_metrics(result, events, cfg):
    """Evaluate emission times only against explicitly labelled participant pairs.

    Untagged time/pairs remain unknown. This avoids declaring incomplete labels negative.
    An alert's first emission time is the end of its first scoring window.
    """
    positives=[]; negatives=[]
    for event in events:
        groups=event['groups']
        if event['label']=='Following' and len(groups)==2:
            for leader in groups[0]:
                for follower in groups[1]: positives.append({**event,'pair':sorted([follower,leader])})
        elif event['label'] in ('WalkTogether','InGroup','Ignore'):
            ids=sorted(set(i for group in groups for i in group))
            for f in ids:
                for l in ids:
                    if f!=l: negatives.append({**event,'pair':[f,l]})
    emissions=[{'pair':sorted([a['follower'],a['leader']]),'time':a.get('emitted_at',a['start']+cfg.window_s)}
               for a in result['alerts']]
    hits=[]
    for event in positives:
        times=[a['time'] for a in emissions if a['pair']==event['pair'] and event['start']<=a['time']<event['end']]
        hits.append({**event,'detected':bool(times),'delay_s':min(times)-event['start'] if times else None,
                     'shorter_than_window':event['end']-event['start']<cfg.window_s})
    false=[]; unknown=[]
    for alert in emissions:
        if any(a['pair']==alert['pair'] and a['start']<=alert['time']<a['end'] for a in positives): continue
        if any(a['pair']==alert['pair'] and a['start']<=alert['time']<a['end'] for a in negatives): false.append(alert)
        else: unknown.append(alert)
    # Union across all labelled-negative intervals: video minutes, not pair minutes.
    intervals=sorted((e['start'],e['end']) for e in negatives); merged=[]
    for start,end in intervals:
        if merged and start<=merged[-1][1]: merged[-1][1]=max(end,merged[-1][1])
        else: merged.append([start,end])
    minutes=sum(b-a for a,b in merged)/60
    return {'positive_events':len(hits),'detected_events':sum(e['detected'] for e in hits),
            'event_recall':ratio(sum(e['detected'] for e in hits),len(hits)),
            'false_alert_episodes_on_labelled_negatives':len(false),
            'labelled_negative_video_minutes':minutes,
            'false_alerts_per_labelled_negative_minute':ratio(len(false),minutes),
            'unscored_alert_episodes':len(unknown),'events':hits,
            'protocol':'First emission must fall inside the labelled event and match participant pairs (unordered for BEHAVE because source actor ordering is ambiguous). '
                       'Incomplete annotations: unlabelled time/pairs are unknown. '
                       'Scene and rarity heuristics use the full clip; evaluation is offline.'}


def save_case(raw, directory, cfg):
    directory.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter(); result=analyze(raw,cfg); elapsed=time.perf_counter()-started
    (directory/'tracks.json').write_text(json.dumps(raw,indent=2))
    save_report(result,directory/'report.json'); plot_result(result,directory/'evidence_plots.png')
    return result,elapsed


def write_dashboard(summary,out):
    rows=[]
    for row in summary['synthetic']['cases']:
        directory=row['directory']
        rows.append(f"<tr><td>{html.escape(row['id'])}</td><td>{html.escape(str(row['expected_pairs']))}</td>"
                    f"<td>{html.escape(str(row['predicted_pairs']))}</td><td><a href='{directory}/report.json'>Report</a> · "
                    f"<a href='{directory}/evidence_plots.png'>Plot</a>"
                    +(f" · <a href='{directory}/overlay.mp4'>Replay</a>" if (out/directory/'overlay.mp4').exists() else '')+"</td></tr>")
    real=summary.get('behave',{})
    detector=summary.get('video',{})
    document='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Nizhal prototype evaluation</title><style>body{font:16px system-ui;max-width:1100px;margin:40px auto;padding:0 24px;background:#101820;color:#eaf0f4}a{color:#8cd8ff}table{border-collapse:collapse;width:100%}td,th{padding:12px;text-align:left;border-bottom:1px solid #40505c}pre{white-space:pre-wrap;background:#1b2934;padding:18px;border-radius:8px}p{line-height:1.6}</style>
<h1>Nizhal · following-pattern review</h1><p><a href="../camera-demo/index.html">Watch the real camera scenario gallery: fight/chase, fall, companions, crossings and corridor walking</a></p><p>Offline prototype. Movement evidence requires human review. Synthetic and real results are reported separately.</p>
<h2>Constructed movement cases</h2><pre>'''+html.escape(json.dumps(summary['synthetic']['metrics'],indent=2))+'''</pre>
<table><tr><th>Case</th><th>Expected follower → leader</th><th>Detected</th><th>Evidence</th></tr>'''+''.join(rows)+'''</table>
<h2>BEHAVE real footage</h2><pre>'''+html.escape(json.dumps(real,indent=2))+'''</pre>
<p><a href="behave/report.json">Real-footage report</a> · <a href="behave/evidence_plots.png">Trajectory plot</a> · <a href="behave/overlay.mp4">Following-interval replay</a></p>
<h2>Video → detection → tracking → review</h2><pre>'''+html.escape(json.dumps(detector,indent=2))+'''</pre>
<p><a href="video/report.json">Detector-track report</a> · <a href="video/evidence_plots.png">Detector-track plot</a> · <a href="video/overlay.mp4">Detector replay</a></p>
<h2>Limits</h2><p>BEHAVE annotations are incomplete and its single following event is shorter than the default evidence window. Ground-truth-box results isolate the movement scorer; YOLO results include detection and ID errors. Simulation does not establish real-world accuracy. Full-clip scene suppression and event rarity are offline heuristics.</p></html>'''
    (out/'index.html').write_text(document)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=Path('out/evaluation'))
    p.add_argument('--seeds',type=int,nargs='+',default=[12,13,14,15,16]); p.add_argument('--behave',type=Path)
    p.add_argument('--render',action='store_true'); p.add_argument('--video-tracks',type=Path)
    a=p.parse_args(); cfg=Cfg(); out=a.out; out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in a.seeds:
        for name,raw,truth in cases(seed):
            relative=f'synthetic/{name}-{seed}'; result,elapsed=save_case(raw,out/relative,cfg)
            row={'id':f'{name}/seed-{seed}','directory':relative,'expected_pairs':truth,
                 'predicted_pairs':sorted({(x['follower'],x['leader']) for x in result['alerts']}),
                 'baseline_undirected_pairs':[x['pair'] for x in result['baseline']],
                 'analysis_s':elapsed,'diagnostics':result['diagnostics']}
            rows.append(row)
            if a.render and seed==a.seeds[0] and name in ('delayed_bends','companions','queue'):
                from render import replay
                replay(raw,result,out/relative)
    summary={'config':asdict(cfg),'synthetic':{'metrics':pair_metrics(rows),'cases':rows}}
    # Compare proximity baseline fairly as unordered pairs, separately from directed scoring.
    baseline_rows=[{**r,'expected_pairs':[sorted(pair) for pair in r['expected_pairs']],
                    'predicted_pairs':[sorted(pair) for pair in r['baseline_undirected_pairs']]} for r in rows]
    summary['synthetic']['baseline_undirected_metrics']=pair_metrics(baseline_rows)
    if a.behave:
        raw=json.loads((a.behave/'processed/tracks.json').read_text())
        events=json.loads((a.behave/'processed/events.json').read_text())
        result,elapsed=save_case(raw,out/'behave',cfg)
        summary['behave']={'source':'ground-truth boxes, not detector output','analysis_s':elapsed,
                           'diagnostics':result['diagnostics'],'metrics':event_metrics(result,events,cfg)}
        if a.render:
            from render import replay
            replay(raw,result,out/'behave',video=a.behave/'1-11200.avi',start_s=240,end_s=265)
        if a.video_tracks:
            detected=json.loads(a.video_tracks.read_text()); detected['calib']=raw['calib']
            result,elapsed=save_case(detected,out/'video',cfg)
            from tracking_eval import associate,remap_alerts
            mapping,association=associate(detected,raw)
            mapped,unmapped=remap_alerts(result,mapping)
            start=detected.get('start_frame',0)/detected['fps']; end=detected.get('end_frame',11200)/detected['fps']
            subset=[{**e,'start':max(e['start'],start),'end':min(e['end'],end)} for e in events if e['end']>start and e['start']<end]
            summary['video']={'source':str(a.video_tracks),'analysis_s':elapsed,'diagnostics':result['diagnostics'],
                              'alerts':len(result['alerts']),'association':association,'unmapped_alerts':unmapped,
                              'metrics':event_metrics(mapped,subset,cfg),'clip_seconds':[start,end],
                              'extraction':detected.get('extraction'),
                              'note':'Detector IDs mapped to annotation IDs by temporal IoU votes for evaluation only.'}
            if a.render:
                from render import replay
                replay(detected,result,out/'video',video=a.behave/'1-11200.avi',start_s=240,end_s=265)
    (out/'evaluation.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    write_dashboard(summary,out)
    print(json.dumps({k:{n:v for n,v in value.items() if n!='cases'} if isinstance(value,dict) else value
                      for k,value in summary.items() if k!='config'},indent=2))


if __name__=='__main__': main()
