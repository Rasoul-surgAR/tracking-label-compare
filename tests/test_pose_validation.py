import copy
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import cv2
import numpy as np
from tracking_data import solve_pose

class ValidationTests(unittest.TestCase):
    def fixture(self):
        K=np.array([[100.,0,50],[0,100.,50],[0,0,1]])
        dataset=SimpleNamespace(K=K,depth=np.full((100,100),100.),valid=np.ones((100,100),bool),size=(100,100),metadata={})
        matches=[dict(id=str(i),anchor=list(p),target=list(p),deleted=False,review='unreviewed')
                 for i,p in enumerate([(10,10),(20,70),(80,20),(65,85),(40,25),(75,60),(35,90),(90,40)])]
        return dataset,matches

    def test_unique_and_conflicting_support(self):
        d,m=self.fixture()
        repeated=[dict(copy.deepcopy(m[i%3]),id=str(i)) for i in range(9)]
        before=copy.deepcopy(repeated)
        with patch('tracking_data.cv2.solvePnPRansac') as call:
            r=solve_pose(repeated,d,1)
            call.assert_not_called()
        self.assertEqual(r['eligible_count'],3)
        self.assertEqual(r['matches']['3']['reason'],'duplicate_correspondence')
        self.assertEqual(repeated,before)
        conflict=dict(m[0],id='conflict',target=[12,12])
        with patch('tracking_data.cv2.solvePnPRansac',return_value=(False,None,None,None)):
            r=solve_pose(m+[conflict],d,1)
        self.assertEqual(r['eligible_count'],7)
        self.assertEqual(r['matches']['0']['reason'],'conflicting_correspondence')
        self.assertEqual(r['matches']['conflict']['reason'],'conflicting_correspondence')

    def test_final_pose_overrides_opencv_consensus(self):
        d,m=self.fixture(); raw=np.arange(len(m)).reshape(-1,1)
        for translation in ([1000.,0,0],[0,0,-200.]):
            with patch('tracking_data.cv2.solvePnPRansac',return_value=(True,np.zeros((3,1)),np.array(translation).reshape(3,1),raw)):
                r=solve_pose(m,d,1)
            self.assertEqual(r['status'],'not_solved')
            self.assertEqual(r['opencv_inlier_count'],8)
            self.assertEqual(r['final_inlier_count'],0)
            self.assertIsNone(r['rvec'])
            self.assertIn('attempted_pose',r)
            self.assertTrue(all(e['classification']=='not_evaluated' for e in r['matches'].values()))
        # The final pose supports all points, regardless of the original consensus mask.
        with patch('tracking_data.cv2.solvePnPRansac',return_value=(True,np.zeros((3,1)),np.zeros((3,1)),raw[:4])):
            r=solve_pose(m,d,1)
        self.assertEqual(r['inlier_count'],8)
        self.assertEqual(r['opencv_inlier_count'],4)
        # Five accurate correspondences are insufficient for the default final policy.
        for i in range(5,8):m[i]['target']=[i,0]
        with patch('tracking_data.cv2.solvePnPRansac',return_value=(True,np.zeros((3,1)),np.zeros((3,1)),raw)):
            r=solve_pose(m,d,1)
        self.assertEqual(r['final_inlier_count'],5)
        self.assertEqual(r['status'],'not_solved')
