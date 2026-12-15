"""Audit cached camera-demo results without rerunning the detector."""
import argparse
import json
from pathlib import Path
from collections import Counter


def add_diagnostics(record,result):
    from bootstrap import bootstrap
    bootstrap()
    from nizhal.pipeline import analysis_health
    health=analysis_health(result['windows'],result['alerts']); result['analysis']=health
    warnings=list(health['warnings'])
    coverage=record['association']['annotated_box_coverage']
    if coverage is not None and coverage<.95:
        warnings.append(f'Only {coverage:.1%} of annotated person boxes matched tracked boxes at IoU 0.3; missed people and fragmented tracking limit interpretation.')
    if record['id'] in ('fight_chase','fall'):
        warnings.append('This clip contains a dataset-labelled fight/chase or fall. The model has no classifier for those activities.')
    if record['video']['duration_s']<20:
        warnings.append('The entire clip is shorter than the 20-second following evidence window.')
    if record['calibration']=='approximate global scale':
        warnings.append('Metric distances use an approximate pixel scale for this camera.')
    record.update(analysis=health,health_warnings=warnings,health_warning_count=len(warnings),
                  following_status={'not_assessed':'NOT ASSESSED: no eligible following windows',
                                    'all_suppressed':'INCONCLUSIVE: all following windows suppressed',
                                    'review':'Following pattern requires review',
                                    'no_following_alert':'Following evaluated: no alert'}[health['status']])
    result['health_warnings']=warnings
    result['display_warnings']=['Missing person detections'] if coverage is not None and coverage<.5 else []
    if record['id'] in ('fight_chase','fall'): result['display_warnings'].append('Fight/fall model unavailable')
    return record


def comparison_image(record,raw,truth,directory):
    import cv2
    import numpy as np
    events=record['annotation_intervals']
    selected=next((e for label in ('fighting','drop down','meeting') for e in events if e['label']==label),None)
    seconds=(selected['start_s']+selected['end_s'])/2 if selected else record['video']['duration_s']/2
    frame=round(seconds*raw['fps']); frame-=frame%raw['stride']
    cap=cv2.VideoCapture(str(directory/'source.mp4')); cap.set(cv2.CAP_PROP_POS_FRAMES,frame); ok,base=cap.read(); cap.release()
    if not ok: raise ValueError(f'Cannot inspect frame {frame}')
    panels=[]; counts=[]
    for payload,title,color in [(truth,'Annotated people (reference)',(255,60,230)),(raw,'Tracked people (model)',(80,255,80))]:
        panel=base.copy(); n=0
        for tid,rows in payload['tracks'].items():
            for row in rows:
                if row[0]!=frame: continue
                n+=1; x1,y1,x2,y2=map(round,row[1:5]); cv2.rectangle(panel,(x1,y1),(x2,y2),color,1)
                cv2.putText(panel,str(tid),(x1,max(30,y1-2)),0,.4,color,1)
        cv2.rectangle(panel,(0,0),(panel.shape[1],26),(15,20,28),-1)
        cv2.putText(panel,f'{title}: {n}',(7,18),0,.45,color,1)
        panels.append(panel); counts.append(n)
    picture=cv2.resize(np.hstack(panels),None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(directory/'detection_comparison.jpg'),picture)
    record['inspection_frame']={'frame':frame,'time_s':frame/raw['fps'],
                                'annotated_people':counts[0],'tracked_people':counts[1],
                                'note':'One diagnostic frame; reference boxes are not model predictions.'}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=Path('out/camera-demo'))
    p.add_argument('--data',type=Path,default=Path('data/caviar')); p.add_argument('--render',action='store_true')
    args=p.parse_args()
    from camera_demo import read_annotations,write_gallery
    from render import replay
    summary=json.loads((args.out/'summary.json').read_text())
    rows=[]
    for record in summary['clips']:
        directory=args.out/record['id']; result=json.loads((directory/'report.json').read_text())
        raw=json.loads((directory/'tracks.json').read_text())
        truth,_=read_annotations(args.data/record['id']/record['xml'],record['video'],raw['stride'])
        add_diagnostics(record,result); comparison_image(record,raw,truth,directory)
        (directory/'report.json').write_text(json.dumps(result,indent=2))
        (directory/'inspection.json').write_text(json.dumps(record,indent=2))
        if args.render: replay(raw,result,directory,video=directory/'source.mp4',codec='avc1')
        rows.append({'clip':record['id'],'coverage':record['association']['annotated_box_coverage'],
                     'analysis':record['analysis'],'inspection_frame':record['inspection_frame']})
    write_gallery(summary['clips'],args.out)
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2))
    audit={'interpretation':'Zero following alerts does not establish absence of an anomaly.', 'clips':rows}
    (args.out/'audit.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2))


if __name__=='__main__': main()
