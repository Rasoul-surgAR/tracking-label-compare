import unittest
from annotation_ui import solver_reason

class ReasonTests(unittest.TestCase):
    def test_legacy_and_current_reasons(self):
        self.assertEqual(solver_reason({},None),'PnP not run')
        self.assertIn('Stale',solver_reason({'reason':'invalid_anchor_depth'}, {}, True))
        self.assertIn('invalid keyframe depth',solver_reason({'reason':'invalid_anchor_depth'},{}))
        self.assertIn('representative match 4',solver_reason({'reason':'duplicate_correspondence','representative_id':'4'},{}))
        for message in ['At least 6 usable, non-rejected matches are required for this baseline.',
                        'PnP did not find a supported pose.', 'Final pose rejected: 0 distinct pairs pass checks.']:
            self.assertIn(message,solver_reason({'reason':'pose_not_solved'},{'status':'not_solved','message':message}))
        self.assertIn('no saved reason',solver_reason({}, {'status':'imported'}))
        self.assertEqual(solver_reason({'classification':'inlier'}, {'status':'solved'}),'—')
