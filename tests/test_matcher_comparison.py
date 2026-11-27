import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import unittest
from unittest.mock import patch
import threading
import numpy as np
from types import SimpleNamespace
from tracking_data import match_images,AnchorFeatureCache
from matcher_comparison import ComparisonWorker

class ComparisonTests(unittest.TestCase):
    def test_adapter_dispatch_keeps_identical_sift_points(self):
        image=np.random.default_rng(1).integers(0,256,(100,120,3),dtype=np.uint8)
        cache=AnchorFeatureCache()
        match_images(image,image,anchor_cache=cache)
        expected=cache._features
        with patch('learned_matching.lightglue_matches',return_value=[]) as call:
            match_images(image,image,anchor_cache=cache,method='sift_lightglue')
            args=call.call_args.args
            self.assertIs(args[0],expected[0]);self.assertIs(args[1],expected[1])
            self.assertEqual(args[4],image.shape)
    def test_comparison_retains_baseline_on_optional_backend_failure(self):
        from PySide6.QtWidgets import QApplication
        app=QApplication.instance() or QApplication([])
        dataset=SimpleNamespace(image=lambda f:np.zeros((30,30,3),np.uint8),anchor_features=AnchorFeatureCache())
        worker=ComparisonWorker(dataset,6,3,None);results=[]
        worker.result.connect(lambda f,r:results.append((f,r)))
        with patch('matcher_comparison.match_images',side_effect=[[],RuntimeError('missing dependency'), []]),patch('matcher_comparison.solve_pose',return_value={'status':'not_solved'}):
            worker.run()
        self.assertEqual(results[0][0],6)
        self.assertEqual(results[0][1][0]['predictions'],[])
        self.assertIn('error',results[0][1][1])
        self.assertEqual(len(results[0][1]),3)
        self.assertEqual(results[0][1][2]['method'],'superpoint_lightglue')
        self.assertEqual(results[0][1][2]['predictions'],[])
        worker.cancel.set();worker.run();self.assertEqual(len(results),1)
