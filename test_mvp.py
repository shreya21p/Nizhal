"""Regression tests for annotation alignment, missing tracks and review evidence."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
from bootstrap import bootstrap
bootstrap()
from behave import parse_tracks, parse_events
from evaluate import event_metrics, pair_metrics
from nizhal.config import Cfg
from nizhal.trajectories import make_grid, _events
from nizhal.pipeline import analyze, baseline
from nizhal.benchmark import cases
from nizhal.features import score_window
from tracking_eval import associate,remap_alerts


class MVPTests(unittest.TestCase):
    def test_detector_id_mapping_and_unmapped_alerts(self):
        boxes=[[i,0,0,20,40,.9] for i in range(10)]
        mapping,details=associate({'tracks':{'8':boxes}},{'tracks':{'1':boxes}})
        self.assertEqual(mapping,{8:1})
        self.assertEqual(details['annotated_box_coverage'],1.)
        mapped,n=remap_alerts({'alerts':[{'follower':8,'leader':9}]},mapping)
        self.assertEqual((mapped['alerts'],n),([],1))

    def test_annotation_frame_origin_and_visibility(self):
        xml='''<viper xmlns="http://lamp.cfar.umd.edu/viper#" xmlns:d="http://lamp.cfar.umd.edu/viperdata#"><data><sourcefile><object name="person" id="7" framespan="1:2 5:6"><attribute name="bbox"><d:bbox framespan="1:6" x="10" y="20" width="30" height="40"/></attribute></object></sourcefile></data></viper>'''
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'sample.xgtf'; path.write_text(xml)
            rows=parse_tracks(path,stride=1,last=6)['tracks']['7']
        self.assertEqual([r[0] for r in rows],[0,1,4,5])
        self.assertEqual(rows[0][1:5],[10,20,40,60])

    def test_markup_inclusive_end_and_malformed_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'markup.txt'
            path.write_text('ID1 ID2 Start End Label\n[1] [0];26;50;Following\n[0,1];50;25;InGroup\n')
            events,rejected=parse_events(path,last=100)
        self.assertEqual((events[0]['start'],events[0]['end']),(1.,2.))
        self.assertEqual(len(rejected),1)

    def test_long_gap_is_not_interpolated_as_evidence(self):
        rows=[[i,100+i,100,130+i,170,.9] for i in list(range(0,31))+list(range(70,101))]
        t=make_grid({1:rows},5,640,480)[1]
        self.assertFalse(t['valid'][(t['time']>6.2)&(t['time']<13.8)].any())
        self.assertFalse(any(6.2<e['time']<13.8 for e in t['events']))

    def test_calibration_reaches_pipeline(self):
        raw=next(cases(12))[1]
        raw['calib']={'image_pts':[[0,0],[100,0],[100,100],[0,100]],
                      'world_pts':[[0,0],[1,0],[1,1],[0,1]]}
        result=analyze(raw)
        np.testing.assert_allclose(result['tracks'][20]['pos'][0],[1.,3.2],atol=.01)

    def test_stop_event_uses_midpoint_time(self):
        events=_events(np.zeros((20,2)),np.zeros(20),Cfg())
        self.assertAlmostEqual(events[0]['time'],1.9)

    def test_disjoint_tracks_do_not_trigger_proximity_baseline(self):
        track={'pos':np.zeros((100,2))}
        a={**track,'valid':np.arange(100)<50}
        b={**track,'pos':np.ones((100,2)),'valid':np.arange(100)>=50}
        self.assertEqual(baseline({1:a,2:b}),[])

    def test_constructed_follower_and_hard_negatives(self):
        for name,raw,truth in list(cases(12))[:4]:
            result=analyze(raw)
            pred=sorted({(a['follower'],a['leader']) for a in result['alerts']})
            self.assertEqual(pred,list(map(tuple,truth)),name)

    def test_future_events_do_not_count_in_current_window(self):
        t=np.arange(0,30,.2); leader=np.c_[t,np.zeros(len(t))]
        def track(pos,events):
            return {'time':t,'pos':pos,'velocity':np.tile([1.,0],(len(t),1)),
                    'speed':np.ones(len(t)),'valid':np.ones(len(t),bool),'quality':1.,'events':events}
        L=track(leader,[{'kind':'turn','time':19.,'location':[19.,0]}])
        F=track(leader-[2,0],[{'kind':'turn','time':21.,'location':[19.,0]}])
        self.assertEqual(score_window(F,L,0,20,{})['echoed'],0)

    def test_suppressed_windows_never_alert(self):
        raw=next(cases(12))[1]
        result=analyze(raw,replace(Cfg(),min_trail_score=2.))
        self.assertEqual(result['alerts'],[])
        self.assertTrue(all('insufficient_path_copying' in w['suppression_reasons'] for w in result['windows']))

    def test_wrong_direction_counts_as_error(self):
        m=pair_metrics([{'expected_pairs':[[1,2]],'predicted_pairs':[[2,1]]}])
        self.assertEqual((m['tp'],m['fp'],m['fn']),(0,1,1))

    def test_event_evaluation_uses_emission_time_and_unknown_regions(self):
        events=[{'groups':[[1],[0]],'label':'Following','start':25.,'end':29.}]
        result={'alerts':[{'follower':0,'leader':1,'start':6.},
                          {'follower':8,'leader':9,'start':6.}]}
        m=event_metrics(result,events,Cfg())
        self.assertEqual(m['detected_events'],1)
        self.assertEqual(m['events'][0]['delay_s'],1.)
        self.assertEqual(m['unscored_alert_episodes'],1)
        self.assertIsNone(m['false_alerts_per_labelled_negative_minute'])


if __name__=='__main__': unittest.main()
