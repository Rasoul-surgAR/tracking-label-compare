import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import unittest
from types import SimpleNamespace
from pathlib import Path
import sys
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pose_view import camera_pose, PoseData, PosePanel


class PoseTests(unittest.TestCase):
    def test_inverse_pose_and_rotation_convention(self):
        c, rotation, angles = camera_pose([0, 0, np.pi/2], [1, 0, 0])
        np.testing.assert_allclose(c, [0, 1, 0], atol=1e-10)
        np.testing.assert_allclose(angles, [0, 0, -90], atol=1e-10)
        np.testing.assert_allclose(rotation @ [1,0,0], [0,-1,0], atol=1e-10)
        _, _, singular = camera_pose([0,np.pi/2,0], [0,0,0])
        self.assertTrue(np.isfinite(singular).all())

    def test_stale_gaps_quality_and_navigation(self):
        from PySide6.QtWidgets import QApplication
        from PySide6.QtCore import Qt, QPoint
        from PySide6.QtTest import QTest
        app=QApplication.instance() or QApplication([])
        def pair(t, revision=1):
            return {'revision':revision,'solver_runs':[{'revision':1,'status':'solved',
                'rvec':[0,0,0], 'tvec':t, 'matches':{
                    '1':{'classification':'inlier','error_px':1.},
                    '2':{'classification':'outlier','error_px':9.}}, 'tool_exclusion':None}]}
        session=SimpleNamespace(dataset=SimpleNamespace(count=6,metadata={'depth_units':'mm'}),
            data={'pairs':{'1':pair([-1,0,0]), '2':pair([-2,0,0],2), '4':pair([-4,0,0])}})
        samples=PoseData().collect(session,False,10)
        self.assertEqual(samples[1]['translation_step'],1.)
        self.assertEqual(samples[1]['error'],1.)
        self.assertEqual(samples[2]['state'],'stale')
        self.assertNotIn('translation_step',samples[4])
        panel=PosePanel(); panel.resize(430,760); panel.show()
        panel.refresh(session,1,False,10); app.processEvents()
        self.assertIn('X 1.0000',panel.values.text())
        self.assertNotIn(2,panel.trajectory.visible_samples())
        self.assertEqual(panel.trajectory.path_edges(panel.trajectory.visible_samples()),[(0,1)])
        panel.stale_toggle.setChecked(True)
        self.assertIn(2,panel.trajectory.visible_samples())
        self.assertEqual(panel.trajectory.path_edges(panel.trajectory.visible_samples()),[(0,1)])
        panel.stale_toggle.setChecked(False)
        panel.path_scope.setCurrentIndex(1)
        panel.trajectory.frame=40
        self.assertEqual(panel.trajectory.visible_samples(),{})
        panel.trajectory.frame=1
        panel.path_scope.setCurrentIndex(0)
        for preset in ('Top','Front','Side','3D'):
            panel.trajectory.preset(preset)
            self.assertEqual(panel.trajectory.view_name,preset)
            self.assertEqual(panel.trajectory.zoom,1.)
        clicked=[]; panel.frame_clicked.connect(clicked.append)
        panel.trajectory.grab()
        location=next(p for f,p in panel.trajectory.hit_points if f==4)
        QTest.mouseClick(panel.trajectory,Qt.MouseButton.LeftButton,pos=location.toPoint())
        self.assertEqual(clicked[-1],4)
        rect=panel.timeline.plot_rect()
        QTest.mouseClick(panel.timeline,Qt.MouseButton.LeftButton,pos=QPoint(round(rect.left()+rect.width()*3/5),round(rect.center().y())))
        self.assertEqual(clicked[-1],3)
        panel.metric_combo.setCurrentIndex(2)
        self.assertEqual(panel.timeline.metric_key,'rotation_step')
        panel.refresh(session,2,False,10)
        self.assertIn('STALE',panel.values.text())
        panel.close()

    def test_six_dof_components_gaps_and_navigation(self):
        from PySide6.QtWidgets import QApplication
        from PySide6.QtCore import Qt, QPoint
        from PySide6.QtTest import QTest
        from pose_view import SixDofPanel
        app=QApplication.instance() or QApplication([])
        window=SixDofPanel(None)
        graph=window.graphs
        graph.count=101; graph.frame=50; graph.units='mm'
        graph.samples={f:{'state':'stale' if f==51 else 'solved',
                          'center':[f,2*f,3*f], 'angles':[10,20,30]}
                       for f in (49,50,51,53)}
        self.assertEqual([graph.series(i)[50] for i in range(6)], [50,30,100,20,150,10])
        self.assertNotIn(51,graph.series(0))
        self.assertNotIn(52,graph.series(0))
        window.show(); app.processEvents()
        clicked=[]; graph.frame_clicked.connect(clicked.append)
        rect=graph.plot_rect(5)
        QTest.mouseClick(graph,Qt.MouseButton.LeftButton,
                        pos=QPoint(round(rect.left()+rect.width()*.75),round(rect.center().y())))
        self.assertEqual(clicked[-1],75)
        window.scope.setCurrentIndex(1)
        self.assertEqual(graph.frame_range(),(20,80))
        graph.grab()  # Exercise all six rendering paths, including gaps.
        window.close()
