"""Human review workflow. No automatic accusation or external escalation is performed."""
import argparse, json, shutil
from pathlib import Path
from datetime import datetime, timezone

def main():
    p=argparse.ArgumentParser(); p.add_argument('report'); p.add_argument('--clip'); p.add_argument('--out',default=None); p.add_argument('--export-markdown',action='store_true'); p.add_argument('--archive-clip',action='store_true',help='Move the clip to out/archived_clips after review; recoverable.'); a=p.parse_args()
    report=Path(a.report); data=json.loads(report.read_text()); out=Path(a.out or report.parent); feedback=[]
    print('Nizhal human review. Alerts describe movement patterns only; they are not accusations.')
    for i,alert in enumerate(data.get('alerts',[])):
        print(f"\n[{i}] ID {alert['follower']} -> ID {alert['leader']}  {alert['start']:.1f}-{alert['end']:.1f}s  peak={alert['peak']:.2f}")
        print('Reasons:',alert.get('reasons',{})); choice=input('Decision [c]onfirm, [d]ismiss, [s]kip: ').strip().lower()[:1]
        if choice not in ('c','d'): continue
        note=input('Note (optional): ').strip(); feedback.append({'alert_index':i,'decision':'confirmed' if choice=='c' else 'dismissed','note':note,'reviewed_at':datetime.now(timezone.utc).isoformat()})
    result={'source_report':str(report),'feedback':feedback,'reviewer_action':'human_review_completed'}; (out/'feedback.json').write_text(json.dumps(result,indent=2))
    if a.export_markdown:
        lines=['# Nizhal human review','',f"Source: `{report}`",'','Pattern alerts require operator judgment.']
        for f in feedback: lines.append(f"- Alert {f['alert_index']}: **{f['decision']}** — {f['note'] or 'no note'}")
        (out/'review.md').write_text('\n'.join(lines)+'\n')
    if a.archive_clip:
        if not a.clip: raise SystemExit('--archive-clip requires --clip')
        archive=out/'archived_clips'; archive.mkdir(exist_ok=True); destination=archive/Path(a.clip).name; shutil.move(a.clip,destination); print(f'Clip moved (recoverable) to {destination}')
    print(f'Wrote {out/"feedback.json"}')
if __name__=='__main__': main()
