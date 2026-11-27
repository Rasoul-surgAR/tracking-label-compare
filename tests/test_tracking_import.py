import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from tracking_import import load_tracking,create_import_session,world_transform,TrackingImportDialog
from tracking_data import Session,session_dataset_folder
from pose_view import PoseData,PosePanel


class ImportTests(unittest.TestCase):
    def fixture(self,folder):
        content={'anchor':'10,20;30,40\n','target':'11,21;31,41\n\n','matches':'0,1;1,0\n\n',
                 'pose':'1.5707963267948966,0,0,10,22,30\n\n','keypose':'1.5707963267948966,0,0,10,20,30\n'}
        paths={}
        for name,text in content.items():
            paths[name]=folder/(name+'.txt'); paths[name].write_text(text)
        options=dict(first_frame=1,rectified=True,direction='camera_to_world',euler='ZYX',angle_units='radians',translation_scale=1.)
        dataset=SimpleNamespace(folder=folder,count=3,size=(100,100),identity={'test':1},metadata={'depth_units':'mm'})
        return dataset,paths,options

    def test_import_roundtrip_pose_source_and_gaps(self):
        from PySide6.QtWidgets import QApplication
        app=QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            dataset,paths,options=self.fixture(Path(tmp))
            payload=load_tracking(dataset,paths,options)
            path=create_import_session(dataset,payload)
            session=Session(dataset,path)
            self.assertEqual(session_dataset_folder(path),str(dataset.folder))
            pair=session.pair(1)
            self.assertEqual(pair['matches'][0]['anchor'],[30,40])
            self.assertEqual(pair['matches'][0]['target'],[11,21])
            self.assertEqual(pair['solver_runs'],[])
            samples=PoseData().collect(session,False,10,'imported')
            np.testing.assert_allclose(samples[1]['center'],[2,0,0],atol=1e-10)
            self.assertNotIn('center',samples[2])
            session.edit(1,lambda p:p['matches'][0].update(review='rejected'))
            self.assertEqual(PoseData().collect(session,True,50,'imported')[1]['state'],'solved')
            panel=PosePanel(); panel.refresh(session,1,False,10)
            self.assertIn('IMPORTED REFERENCE',panel.values.text())
            self.assertIn(1,panel.six_dof.graphs.series(0))
            panel.pose_source.setCurrentIndex(0)
            self.assertNotIn(1,panel.six_dof.graphs.series(0))
            pair['solver_runs'].append(dict(status='solved',revision=pair['revision'],rvec=[0,0,0],tvec=[-3,0,0],matches={},tool_exclusion=None))
            panel.refresh(session,1,False,10)
            self.assertEqual(panel.six_dof.graphs.series(0)[1],3)
            panel.pose_source.setCurrentIndex(1)
            self.assertAlmostEqual(panel.six_dof.graphs.series(0)[1],2)
            session.save(); self.assertEqual(Session(dataset,path).data,session.data)
            panel.close()

    def test_validation_and_conventions(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset,paths,options=self.fixture(Path(tmp))
            for field,value in [('first_frame',2),('rectified',False),('direction',''),('translation_scale',0)]:
                with self.assertRaises(ValueError):load_tracking(dataset,paths,dict(options,**{field:value}))
            paths['matches'].write_text('99,0\n\n')
            with self.assertRaisesRegex(ValueError,'index'):load_tracking(dataset,paths,options)
            a=world_transform([90,0,0,10,20,30],dict(options,angle_units='degrees',translation_scale=.001))
            b=world_transform([90,0,0,10,20,30],dict(options,angle_units='degrees',translation_scale=.001,direction='world_to_camera'))
            np.testing.assert_allclose(a@b,np.eye(4),atol=1e-10)
            np.testing.assert_allclose(a[:3,3],[.01,.02,.03])

    def test_dialog_validation_invalidates_preview(self):
        from PySide6.QtWidgets import QApplication
        app=QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            dataset,paths,options=self.fixture(Path(tmp))
            dataset.image=lambda frame:np.zeros((100,100,3),np.uint8)
            dialog=TrackingImportDialog(dataset)
            for key,path in paths.items():dialog.files[key].setText(str(path))
            dialog.direction.setCurrentIndex(1)
            from unittest.mock import patch
            from PySide6.QtWidgets import QMessageBox
            with patch('tracking_import.QMessageBox.question',return_value=QMessageBox.StandardButton.Cancel):
                dialog.validate()
            self.assertFalse(dialog.import_button.isEnabled())
            with patch('tracking_import.QMessageBox.question',return_value=QMessageBox.StandardButton.Yes):
                dialog.validate()
            self.assertTrue(dialog.confirm.isChecked())
            self.assertTrue(dialog.import_button.isEnabled())
            self.assertFalse(dialog.preview.pixmap().isNull())
            dialog.first.setValue(2)
            self.assertFalse(dialog.import_button.isEnabled())
            dialog.close()
