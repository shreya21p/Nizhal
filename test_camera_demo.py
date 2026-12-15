"""Regression checks for CAVIAR frame counts and annotation alignment."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from camera_demo import read_annotations,video_info


class CameraDemoTests(unittest.TestCase):
    def test_unavailable_analysis_is_not_a_negative_result(self):
        from camera_audit import add_diagnostics
        record={'id':'fight_chase','association':{'annotated_box_coverage':.08},
                'video':{'duration_s':17.28},'calibration':'published lobby homography'}
        result={'windows':[],'alerts':[]}
        add_diagnostics(record,result)
        self.assertEqual(record['analysis']['status'],'not_assessed')
        self.assertGreater(record['health_warning_count'],0)
        self.assertTrue(any('no classifier' in w for w in record['health_warnings']))
        self.assertEqual(result['alerts'],[])

    def test_all_suppressed_is_inconclusive(self):
        from bootstrap import bootstrap
        bootstrap()
        from nizhal.pipeline import analysis_health
        health=analysis_health([{'decision':'suppressed','suppression_reasons':['queue_or_group_scene']}],[])
        self.assertEqual(health['status'],'all_suppressed')
        self.assertEqual(health['scored_windows'],0)
        self.assertTrue(health['warnings'])

    def test_replay_does_not_show_monitoring_without_evidence(self):
        import numpy as np
        from render import _panel
        words=[]
        def text(frame,label,*args,**kwargs): words.append(label); return frame
        with patch('render.cv2.putText',side_effect=text):
            _panel(np.zeros((288,384,3),np.uint8),{'windows':[]},10.)
        self.assertIn('NO EVIDENCE',words)
        self.assertNotIn('MONITORING',words)

    def test_extractor_does_not_seek_to_zero_for_mpeg(self):
        import cv2
        from track import extract_tracks
        class Capture:
            count=0
            def isOpened(self): return True
            def get(self,prop):
                return {cv2.CAP_PROP_FPS:25,cv2.CAP_PROP_FRAME_WIDTH:384,cv2.CAP_PROP_FRAME_HEIGHT:288}[prop]
            def set(self,*args): raise AssertionError('Seeking to zero loses MPEG opening frames')
            def read(self):
                self.count+=1
                return self.count<=3,None
            def release(self): pass
        model=SimpleNamespace(track=lambda *a,**k:[SimpleNamespace(boxes=None)])
        fake=SimpleNamespace(YOLO=lambda _:model,__version__='test')
        with patch.dict('sys.modules',{'ultralytics':fake}),patch('cv2.VideoCapture',side_effect=[Capture(),Capture()]):
            raw=extract_tracks('sample.mpg',weights='fake',stride=2)
        self.assertEqual(raw['end_frame'],3)
        self.assertEqual(raw['sampled_frames'],2)

    def test_decode_count_overrides_wrong_mpeg_metadata(self):
        class Capture:
            count=0
            def isOpened(self): return True
            def get(self,prop):
                import cv2
                return {cv2.CAP_PROP_FPS:25,cv2.CAP_PROP_FRAME_COUNT:4,
                        cv2.CAP_PROP_FRAME_WIDTH:384,cv2.CAP_PROP_FRAME_HEIGHT:288}[prop]
            def read(self):
                self.count+=1
                return self.count<=12,None
            def release(self): pass
        with patch('cv2.VideoCapture',return_value=Capture()):
            info=video_info('sample.mpg')
        self.assertEqual(info['frames'],12)
        self.assertEqual(info['duration_s'],.48)

    def test_caviar_boxes_and_source_labels_remain_separate(self):
        xml='''<dataset><frame number="0"><objectlist><object id="3"><box xc="50" yc="60" w="20" h="40"/><hypothesislist><hypothesis><context>fighting</context><movement>running</movement></hypothesis></hypothesislist></object></objectlist></frame><frame number="1"><objectlist/></frame></dataset>'''
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'labels.xml'; path.write_text(xml)
            gt,intervals=read_annotations(path,{'frames':2,'fps':25},2)
        self.assertEqual(gt['tracks']['3'][0],[0,40,40,60,80,1.])
        self.assertEqual({e['label'] for e in intervals},{'fighting','running'})
        self.assertTrue(all(e['end_s']==.04 for e in intervals))
        self.assertTrue(all('not a Nizhal prediction' in e['source'] for e in intervals))


if __name__=='__main__': unittest.main()
