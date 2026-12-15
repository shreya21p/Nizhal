"""Download and adapt the University of Edinburgh BEHAVE Sequence0 sample."""
import argparse
import hashlib
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

BASE = 'https://groups.inf.ed.ac.uk/vision/DATASETS/BEHAVEDATA/INTERACTIONS/'
FILES = ('1-11200.avi', '1-11200.xgtf', 'markup.txt')
SHA256 = {'1-11200.avi':'000e23b7b2fde9e211802fd825b9f864c9d7312b20e21fa63962c3c4da67121c',
          '1-11200.xgtf':'a6e375cb88a2e540382033d1b6786fc574c6a296f5a09acc605315a01dd333c2',
          'markup.txt':'0b17bc8c1fec3f9336a2a013a9c0bb2be586bbf895f3cc4ed498eebbf801e719'}
NS = {'v': 'http://lamp.cfar.umd.edu/viper#', 'd': 'http://lamp.cfar.umd.edu/viperdata#'}
# Published reference points are in centimetres; the pipeline expects metres.
CALIB = {'image_pts': [[453,250],[416,317],[63,327],[44,155],[125,158],[259,152],[249,130],[158,113]],
         'world_pts': [[9.13,-3.58],[9.26,-4.54],[3.48,-8.76],[-1.48,-2.90],[0,-2.53],[3.46,-1.20],[2.70,0],[0,0]]}


def spans(value):
    for span in value.split():
        start,end = map(int,span.split(':'))
        if start > end: raise ValueError(f'Reversed framespan: {span}')
        yield start,end


def parse_tracks(path, stride=5, first=1, last=11200):
    if stride < 1: raise ValueError('stride must be positive')
    root = ET.parse(path).getroot(); tracks = {}
    for obj in root.findall('.//v:object',NS):
        if obj.get('name') != 'person': continue
        rows = {}
        visible = list(spans(obj.attrib['framespan']))
        for box in obj.findall("v:attribute[@name='bbox']/d:bbox",NS):
            x,y,w,h = (float(box.attrib[k]) for k in ('x','y','width','height'))
            if w<=0 or h<=0: raise ValueError('Nonpositive annotation box')
            for start,end in spans(box.attrib['framespan']):
                for frame in range(max(first,start),min(last,end)+1):
                    if (frame-first)%stride or not any(a<=frame<=b for a,b in visible): continue
                    # VIPER uses original one-based frame numbers; video indices are zero-based.
                    row = [frame-first,x,y,x+w,y+h,1.0]
                    if frame in rows and rows[frame] != row: raise ValueError('Conflicting annotation boxes')
                    rows[frame] = row
        if rows: tracks[obj.attrib['id']] = [rows[f] for f in sorted(rows)]
    if not tracks: raise ValueError('No person annotations found')
    return {'fps':25.,'width':640,'height':480,'coords':'pixel','stride':stride,
            'frame_origin':first,'source':'Edinburgh BEHAVE Sequence0 ground-truth boxes',
            'calib':CALIB,'tracks':tracks}


def parse_events(path, first=1, last=11200):
    events=[]; rejected=[]
    for line_no,line in enumerate(Path(path).read_text().splitlines(),1):
        if not line.strip() or line.startswith('ID1'): continue
        fields = line.split(';')
        try:
            groups = [[int(i) for i in g.split(',')] for g in re.findall(r'\[([^]]+)\]',fields[0])]
            start,end = int(fields[1]),int(fields[2])
            label = next(f.strip().split('//')[0].strip() for f in fields[3:] if f.strip())
            if start>end: raise ValueError('reversed interval')
            if end<first or start>last: continue
            if not groups: raise ValueError('missing participant IDs')
            events.append({'groups':groups,'start':(max(first,start)-first)/25,
                           'end':(min(last,end)-first+1)/25,'label':label,'line':line_no,
                           'original_frames':[start,end]})
        except (ValueError,IndexError,StopIteration) as exc:
            rejected.append({'line':line_no,'reason':str(exc),'text':line})
    return events,rejected


def download(directory):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    for name in FILES:
        target=directory/name
        if target.exists() and target.stat().st_size: continue
        temporary=target.with_suffix(target.suffix+'.part')
        with urllib.request.urlopen(BASE+name,timeout=120) as response, temporary.open('wb') as output:
            import shutil
            shutil.copyfileobj(response,output)
        temporary.replace(target)


def prepare(directory, stride=5):
    directory=Path(directory); out=directory/'processed'; out.mkdir(parents=True,exist_ok=True)
    raw=parse_tracks(directory/'1-11200.xgtf',stride)
    events,rejected=parse_events(directory/'markup.txt')
    import cv2
    cap=cv2.VideoCapture(str(directory/'1-11200.avi'))
    if not cap.isOpened(): raise ValueError('Cannot open BEHAVE video')
    video={'fps':cap.get(cv2.CAP_PROP_FPS),'frames':int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
           'width':int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),'height':int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    if video != {'fps':25.,'frames':11200,'width':640,'height':480}:
        raise ValueError(f'Unexpected video metadata: {video}')
    provenance={name:{'url':BASE+name,'bytes':(directory/name).stat().st_size,
                     'sha256':hashlib.sha256((directory/name).read_bytes()).hexdigest()} for name in FILES}
    for name in FILES:
        if provenance[name]['sha256']!=SHA256[name]: raise ValueError(f'Checksum mismatch: {name}; upstream data may have changed')
    inspection={'dataset':'University of Edinburgh BEHAVE (2007/2010), not MPI BEHAVE (2022)',
                'source_page':BASE+'index.html','video':video,'files':provenance,
                'tracks':{tid:{'observations':len(rows),'start_s':rows[0][0]/25,'end_s':rows[-1][0]/25}
                          for tid,rows in raw['tracks'].items()},
                'event_counts':dict(Counter(e['label'] for e in events)),
                'events':events,'rejected_markup':rejected,
                'notes':['XML FRAMERATE=1 is editor metadata; use verified video FPS=25.',
                         'Source frames are one-based and inclusive.',
                         'Annotations are incomplete; unlabelled time is unknown, not negative.',
                         'Published calibration centimetres converted to metres.',
                         'Following actor order is ambiguous in the source description. Retain groups as written and evaluate participant pairs unordered; inspect motion separately for direction.']}
    for name,payload in [('tracks.json',raw),('events.json',events),('calibration.json',CALIB),('inspection.json',inspection)]:
        (out/name).write_text(json.dumps(payload,indent=2))
    (directory/'provenance.json').write_text(json.dumps(provenance,indent=2))
    return inspection


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=Path('data/behave'))
    p.add_argument('--download',action='store_true'); p.add_argument('--stride',type=int,default=5)
    a=p.parse_args()
    if a.download: download(a.data)
    info=prepare(a.data,a.stride)
    print(json.dumps({k:info[k] for k in ('video','tracks','event_counts','rejected_markup')},indent=2))


if __name__=='__main__': main()
