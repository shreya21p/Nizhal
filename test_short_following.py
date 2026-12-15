"""Independent geometry and guardrail tests for the optional short mode."""
import unittest
import numpy as np
from bootstrap import bootstrap
bootstrap()
from nizhal.short_following import analyze_short
from detection_geometry import restore_boxes,rotate_frame


def scene(side_by_side=False,sparse=False):
    n=100; x=400+12*np.arange(n); leader=np.c_[x,np.full(n,350)]
    follower=leader+[0,100] if side_by_side else leader-[216,0]
    tracks={}
    for tid,points in [(1,leader),(2,follower)]:
        tracks[tid]=[[i,float(x-15),float(y-170),float(x+15),float(y),.9]
                     for i,(x,y) in enumerate(points) if not sparse or tid==1 or i%10==0]
    return {'tracks':tracks,'fps':10,'width':1800,'height':600,
            'calib':{'image_pts':[[0,0],[100,0],[100,100],[0,100]],
                     'world_pts':[[0,0],[1,0],[1,1],[0,1]]}}


class ShortFollowingTests(unittest.TestCase):
    def test_directed_trailing_detected_without_reference_labels(self):
        result=analyze_short(scene())
        self.assertEqual({(a['follower'],a['leader']) for a in result['alerts']},{(2,1)})
        self.assertTrue(all(a['emitted_at']>=2.4 for a in result['alerts']))

    def test_side_by_side_people_do_not_alert(self):
        result=analyze_short(scene(side_by_side=True))
        self.assertGreater(len(result['windows']),0)
        self.assertEqual(result['alerts'],[])
        self.assertEqual(result['analysis']['status'],'no_following_alert')

    def test_sparse_detections_cannot_create_following_evidence(self):
        self.assertEqual(analyze_short(scene(sparse=True))['alerts'],[])

    def test_camera_rotation_restores_original_pixel_coordinates(self):
        target=np.array([[10,20,30,60]])
        np.testing.assert_allclose(restore_boxes([[20,70,60,90]],100,80,90),target)
        np.testing.assert_allclose(restore_boxes([[70,20,90,60]],100,80,180),target)
        np.testing.assert_allclose(restore_boxes([[20,10,60,30]],100,80,270),target)
        frame=np.zeros((80,100,3),np.uint8)
        self.assertEqual(rotate_frame(frame,270).shape,(100,80,3))


if __name__=='__main__': unittest.main()
