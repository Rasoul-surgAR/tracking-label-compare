import threading
import unittest
from unittest.mock import Mock, patch
import numpy as np
from tracking_data import AnchorFeatureCache, match_images
from learned_matching import allowed_superpoint_indices


class SuperPointTests(unittest.TestCase):
    def test_filter_before_feature_cap(self):
        points = np.array([[2, 2], [3, 3], [4, 4], [-1, 0], [float('nan'), 1], [9.9, 0]])
        scores = np.array([1., .8, .7, 2., 3., 4.])
        mask = np.zeros((10, 10), bool); mask[2, 2] = True
        self.assertEqual(allowed_superpoint_indices(points, scores, mask.shape, mask, 2).tolist(), [1, 2])
        mask[:] = True
        self.assertEqual(len(allowed_superpoint_indices(points, scores, mask.shape, mask, 2)), 0)

    def test_dispatch_does_not_extract_sift(self):
        image = np.zeros((20, 20, 3), np.uint8)
        with patch('tracking_data.sift_features', side_effect=AssertionError('SIFT called')), patch('learned_matching.superpoint_matches', return_value=[]) as call:
            self.assertEqual(match_images(image, image, method='superpoint_lightglue'), [])
            self.assertEqual(call.call_count, 1)

    def test_anchor_cache_invalidation_and_cancellation(self):
        cache = AnchorFeatureCache(); event = threading.Event()
        image = np.zeros((20, 20, 3), np.uint8); mask = np.zeros((20, 20), bool)
        extract = Mock(side_effect=lambda *args: object())
        first = cache.get_learned(image, mask, ('sp', 100), event, extract)
        self.assertIs(cache.get_learned(image.copy(), mask.copy(), ('sp', 100), event, extract), first)
        mask[0, 0] = True
        self.assertIsNot(cache.get_learned(image, mask, ('sp', 100), event, extract), first)
        image[0, 0] = 1
        cache.get_learned(image, mask, ('sp', 100), event, extract)
        cache.get_learned(image, mask, ('sp', 200), event, extract)
        self.assertEqual(extract.call_count, 4)
        event.set()
        with self.assertRaises(InterruptedError):
            cache.get_learned(image, mask, ('sp', 200), event, extract)
