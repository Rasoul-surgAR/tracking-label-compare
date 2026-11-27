import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import unittest,copy,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from tracking_data import Dataset,Session
from session_comparison import load_comparison,differences
from annotation_ui import Window

class SessionComparisonTests(unittest.TestCase):
    def test_overlays_and_readonly_switch(self):
        from PySide6.QtWidgets import QApplication
        app=QApplication.instance() or QApplication([])
        folder=Path(__file__).resolve().parents[1]/'prepared_preview'
        if not folder.exists():self.skipTest('Preview dataset unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            dataset=Dataset(folder)
            paths=[Path(tmp)/'active.json',Path(tmp)/'reference.json']
            for i,path in enumerate(paths):
                session=Session(dataset,path)
                session.data['tool_exclusion']={'enabled':False,'margin_px':10}
                session.install_predictions(1,[dict(id='a',anchor=[100,100],target=[110+i,110])],{'method':str(i)})
                session.pair(1)['solver_runs'].append(dict(status='solved',revision=1,rvec=[0,0,0],tvec=[-i-1,0,0],matches={},tool_exclusion=None,validation_version=2))
                session.save()
            original=Session(dataset,paths[1]).data
            w=Window(folder,paths[0]);w.show();app.processEvents()
            with patch('annotation_ui.QFileDialog.getOpenFileName',return_value=(str(paths[1]),'')):
                w.load_comparison_session()
            self.assertIsNotNone(w.comparison_session)
            self.assertEqual(w.pose_panel.six_dof.graphs.comparison_samples[1]['center'][0],2)
            self.assertEqual(w.pose_panel.difference_position.samples[1]['position_difference'],1)
            w.match_source.setCurrentIndex(1);w.select('a')
            self.assertEqual(w.views['target'].items_by_id['a'].pos().x(),111)
            before=copy.deepcopy(w.session.data)
            w.review('rejected');w.delete_selected();w.undo(False);w.add_endpoint('anchor',[20,20])
            self.assertEqual(w.session.data,before)
            self.assertEqual(w.comparison_session.data,original)
            w.pose_panel.trajectory.grab();w.pose_panel.six_dof.graphs.grab()
            self.assertEqual(len([f for f,p in w.pose_panel.trajectory.hit_points if f==1]),2)
            w.pose_panel.frame_clicked.emit(2)
            self.assertEqual(w.frame,2)
            self.assertNotIn('2',w.comparison_session.data['pairs'])
            w.clear_comparison()
            self.assertEqual(w.pose_panel.six_dof.graphs.comparison_samples,{})
            self.assertEqual(Session(dataset,paths[1]).data,original)
            w.close()
    def test_imported_and_local_pose_overlays(self):
        from PySide6.QtWidgets import QApplication
        from pose_view import PosePanel
        app=QApplication.instance() or QApplication([])
        folder=Path(__file__).resolve().parents[1]/'prepared_preview'
        if not folder.exists():self.skipTest('Preview dataset unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            dataset=Dataset(folder)
            active=Session(dataset,Path(tmp)/'imported.json')
            other=Session(dataset,Path(tmp)/'local.json')
            active.data['pose_source']='imported'
            for session in (active,other):
                session.data['tool_exclusion']={'enabled':False,'margin_px':10}
            active.pair(1)['imported_pose']=dict(status='solved',rvec=[0,0,0],tvec=[-1,0,0])
            other.pair(1)['solver_runs'].append(dict(status='solved',revision=0,rvec=[0,0,0],tvec=[-3,0,0],matches={},tool_exclusion=None))
            before=copy.deepcopy(other.data)
            panel=PosePanel();panel.comparison_session=other
            panel.refresh(active,1,False,10)
            self.assertEqual(panel.trajectory.samples[1]['center'][0],1)
            self.assertEqual(panel.trajectory.comparison_samples[1]['center'][0],3)
            self.assertEqual(panel.difference_position.samples[1]['position_difference'],2)
            self.assertTrue(panel.pose_source.isEnabled())
            self.assertIn('[Imported]',panel.comparison_label.text())
            panel.comparison_pose_source.setCurrentIndex(1)
            self.assertEqual(panel.trajectory.comparison_samples[1]['state'],'not computed')
            self.assertEqual(other.data,before)
            # Reverse order must use the comparison's saved imported source as well.
            panel.comparison_session=active
            panel.refresh(other,1,False,10)
            self.assertEqual(panel.trajectory.samples[1]['center'][0],3)
            self.assertEqual(panel.trajectory.comparison_samples[1]['center'][0],1)
            self.assertEqual(panel.six_dof.graphs.comparison_samples[1]['center'][0],1)
            panel.close()

    def test_difference_gaps_and_rotation(self):
        a={1:{'state':'solved','center':np.zeros(3),'rotation':np.eye(3)}}
        b={1:{'state':'solved','center':np.array([3,4,0]),'rotation':np.diag([-1,-1,1])}}
        self.assertEqual(differences(a,b)[1]['position_difference'],5)
        self.assertEqual(differences(a,b)[1]['rotation_difference'],180)
        b[1]['state']='stale';self.assertEqual(differences(a,b),{})
