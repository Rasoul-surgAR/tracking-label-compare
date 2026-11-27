import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from tracking_data import Session, solve_pose, Dataset, match_images, tool_excluded


class ModelTests(unittest.TestCase):
    def test_anchor_feature_cache_equivalence_and_invalidation(self):
        from tracking_data import AnchorFeatureCache, sift_features
        image = np.random.default_rng(42).integers(0,256,(120,160,3),dtype=np.uint8)
        target = np.roll(image,2,axis=1)
        cache = AnchorFeatureCache()
        baseline = match_images(image,target)
        with patch('tracking_data.sift_features', wraps=sift_features) as extract:
            self.assertEqual(match_images(image,target,anchor_cache=cache),baseline)
            self.assertEqual(extract.call_count,2)
            self.assertEqual(match_images(image,target,anchor_cache=cache),baseline)
            self.assertEqual(extract.call_count,3)  # Only the target is extracted again.
            mask = np.zeros(image.shape[:2],bool); mask[:,:40]=True
            exclusions = {'anchor':mask,'target':mask.copy()}
            match_images(image,target,exclusions=exclusions,anchor_cache=cache)
            self.assertEqual(extract.call_count,5)
            exclusions['target'][:,:80]=True
            match_images(image,target,exclusions=exclusions,anchor_cache=cache)
            self.assertEqual(extract.call_count,6)
            exclusions['anchor'][:,:60]=True
            match_images(image,target,exclusions=exclusions,anchor_cache=cache)
            self.assertEqual(extract.call_count,8)
            image[0,0]=0
            match_images(image,target,exclusions=exclusions,anchor_cache=cache)
            self.assertEqual(extract.call_count,10)
            match_images(image,target,exclusions=exclusions,anchor_cache=cache,nfeatures=500)
            self.assertEqual(extract.call_count,12)
            match_images(image,target,anchor_cache=cache,nfeatures=500)
            self.assertEqual(extract.call_count,14)  # Turning exclusions off invalidates.
        event=threading.Event(); event.set()
        with self.assertRaises(InterruptedError):
            match_images(image,target,event=event,anchor_cache=cache)

    def test_masks_exclude_keypoints_before_matching_and_pnp(self):
        rng = np.random.default_rng(10)
        image = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
        blocked = np.zeros((240, 320), bool)
        blocked[:, :160] = True
        exclusions = {'anchor': blocked, 'target': blocked, 'provenance': {'margin_px': 10}}
        matches = match_images(image, image, exclusions=exclusions)
        self.assertGreater(len(matches), 0)
        self.assertTrue(all(not tool_excluded(m, exclusions) for m in matches))
        dataset = SimpleNamespace(K=np.eye(3), depth=np.ones((240, 320)), valid=~blocked,
                                  size=(320, 240), metadata={})
        record = dict(id='tool', anchor=[10., 10.], target=[200., 100.], deleted=False, review='accepted')
        result = solve_pose([record], dataset, 1, exclusions=exclusions)
        self.assertEqual(result['matches']['tool']['reason'], 'tool_exclusion')
        self.assertEqual(record['review'], 'accepted')
        self.assertEqual(result['eligible_count'], 0)

    def test_mask_loading_margin_missing_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Dataset.__new__(Dataset)
            dataset.tool_mask_folder = Path(tmp)
            dataset.size = (100, 100)
            dataset._mask_cache = {}
            raw = np.zeros((100, 100), np.uint8)
            raw[50, 50] = 255
            for frame in (0, 1):
                cv2.imwrite(str(Path(tmp) / f'{frame:06d}.png_mask.png'), raw)
            base = dataset.exclusions(1, 0)
            expanded = dataset.exclusions(1, 10)
            self.assertFalse(base['anchor'][50, 55])
            self.assertTrue(expanded['anchor'][50, 55])
            self.assertFalse(expanded['anchor'][50, 70])
            raw[20, 20] = 255
            cv2.imwrite(str(Path(tmp) / '000001.png_mask.png'), raw)
            self.assertNotEqual(expanded['provenance'], dataset.exclusions(1, 10)['provenance'])
            with self.assertRaises(ValueError):
                dataset.exclusions(2, 10)

    def test_pnp_recovery_invalid_depth_and_rejection(self):
        K = np.array([[300., 0, 160], [0, 300., 120], [0, 0, 1]])
        depth = np.full((240, 320), 100., np.float32)
        valid = np.ones_like(depth, bool)
        dataset = SimpleNamespace(K=K, depth=depth, valid=valid, size=(320, 240), metadata={})
        rng = np.random.default_rng(4)
        pixels = rng.integers([40, 30], [280, 210], size=(40, 2))
        zs = rng.uniform(70, 140, len(pixels))
        objects = []
        for (x, y), z in zip(pixels, zs):
            depth[y, x] = z
            objects.append(np.linalg.inv(K) @ [x, y, 1] * z)
        rvec = np.array([.02, -.03, .01])
        tvec = np.array([2., 1., 3.])
        targets = cv2.projectPoints(np.asarray(objects), rvec, tvec, K, None)[0].reshape(-1, 2)
        matches = [dict(id=str(i), anchor=p.tolist(), target=q.tolist(), deleted=False, review='unreviewed')
                   for i, (p, q) in enumerate(zip(pixels, targets))]
        matches[0]['target'] = [0., 0.]
        matches[1]['review'] = 'rejected'
        valid[pixels[2, 1], pixels[2, 0]] = False
        before = copy.deepcopy(matches)
        result = solve_pose(matches, dataset, 7)
        self.assertEqual(result['status'], 'solved')
        self.assertEqual(result['revision'], 7)
        self.assertEqual(result['matches']['0']['classification'], 'outlier')
        self.assertEqual(result['matches']['1']['reason'], 'human_rejected')
        self.assertEqual(result['matches']['2']['reason'], 'invalid_anchor_depth')
        np.testing.assert_allclose(result['tvec'], tvec, atol=.02)
        self.assertEqual(matches, before)

    def test_session_roundtrip_undo_and_originals(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = SimpleNamespace(identity={'test': 1}, folder=Path(tmp), size=(320, 240))
            path = Path(tmp) / 'session.json'
            session = Session(dataset, path)
            predictions = [dict(id='a', anchor=[10, 20], target=[30, 40])]
            session.install_predictions(1, predictions, {'method': 'test'})
            session.edit(1, lambda p: p['matches'][0].update(anchor=[11, 21], review='accepted'))
            session.save()
            loaded = Session(dataset, path)
            self.assertEqual(loaded.pair(1)['original_predictions'], predictions)
            self.assertEqual(loaded.pair(1)['matches'][0]['original'], predictions[0])
            loaded.undo(1)
            self.assertEqual(loaded.pair(1)['matches'][0]['anchor'], [10, 20])
            loaded.undo(1, redo=True)
            self.assertEqual(loaded.pair(1)['matches'][0]['review'], 'accepted')
            self.assertEqual(loaded.pair(2)['matches'], [])
            with self.assertRaises(ValueError):
                loaded.install_predictions(1, predictions, {})


    def test_incremental_save_migration_transaction_and_reset(self):
        import sqlite3
        from tracking_data import atomic_json
        with tempfile.TemporaryDirectory() as tmp:
            dataset = SimpleNamespace(identity={'test': 1}, folder=Path(tmp), size=(320,240))
            path = Path(tmp)/'session.json'
            session = Session(dataset,path)
            for frame in (1,2):
                session.install_predictions(frame,[dict(id='a',anchor=[10,20],target=[30,40])],{})
            atomic_json(path,session.data)  # Legacy full JSON remains readable.
            session = Session(dataset,path)
            original = copy.deepcopy(session.data)
            with patch('tracking_data.atomic_json',side_effect=OSError('publish failed')):
                with self.assertRaises(OSError): session.save()
            self.assertEqual(Session(dataset,path).data,original)
            session.save()
            self.assertEqual(Session(dataset,path).data,original)
            database = session._database
            with sqlite3.connect(database) as db:
                db.execute('CREATE TABLE audit (frame TEXT)')
                db.execute('CREATE TRIGGER record_write AFTER INSERT ON pairs BEGIN INSERT INTO audit VALUES (NEW.frame); END')
            session.pair(2)  # Reading another frame must not rewrite it.
            session.edit(1,lambda p:p['matches'][0].update(review='accepted'))
            session.save()
            with sqlite3.connect(database) as db:
                self.assertEqual(db.execute('SELECT frame FROM audit').fetchall(),[('1',)])
                db.execute("CREATE TRIGGER fail_write BEFORE INSERT ON pairs BEGIN SELECT RAISE(ABORT, 'disk failure'); END")
            committed = Session(dataset,path).data
            session.edit(1,lambda p:p['matches'][0].update(review='rejected'))
            session.data['current_frame']=2
            with self.assertRaises(sqlite3.IntegrityError): session.save()
            self.assertEqual(Session(dataset,path).data,committed)
            with sqlite3.connect(database) as db: db.execute('DROP TRIGGER fail_write')
            session.save()
            self.assertEqual(Session(dataset,path).data,session.data)
            session.data['pairs']={}
            session.save()
            self.assertEqual(Session(dataset,path).data['pairs'],{})
            session.pair(2)['solver_runs'].append({'status':'not_solved'})
            session.save()
            self.assertEqual(Session(dataset,path).data,session.data)
            database.unlink()
            with self.assertRaisesRegex(ValueError,'missing'): Session(dataset,path)


class QtTests(unittest.TestCase):
    def test_batch_overwrite_save_copy_cancel_and_failure(self):
        from PySide6.QtWidgets import QApplication, QMessageBox
        from annotation_ui import Window
        dataset = Path(__file__).resolve().parents[1] / 'prepared_preview'
        if not dataset.exists():
            self.skipTest('Local preview not available')
        app = QApplication.instance() or QApplication([])
        def wait(window):
            deadline = time.monotonic() + 30
            while (window.batch or window.worker) and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(.01)
            self.assertIsNone(window.batch)
            self.assertIsNone(window.worker)
        with tempfile.TemporaryDirectory() as tmp:
            path, backup = Path(tmp) / 'active.json', Path(tmp) / 'edited.json'
            window = Window(dataset, path)
            window.use_masks.setChecked(False)
            window.session.install_predictions(1, [dict(id='old', anchor=[100,100], target=[100,100])], {})
            window.session.edit(1, lambda p: p['matches'][0].update(review='accepted'))
            window.save()
            original = copy.deepcopy(window.session.data)
            with patch('annotation_ui.QMessageBox.warning', return_value=QMessageBox.StandardButton.Cancel):
                window.compute_all()
            self.assertEqual(window.session.data, original)
            with patch('annotation_ui.QFileDialog.getSaveFileName', return_value=(str(backup), '')):
                window.save_as()
            self.assertEqual(window.session.path, path)
            self.assertEqual(json.loads(backup.read_text()), original)
            window.start_batch()
            wait(window)
            for frame in (1,2):
                pair = window.session.pair(frame)
                self.assertTrue(pair['matches'])
                self.assertTrue(all(m['review']=='unreviewed' for m in pair['matches']))
                self.assertFalse(pair['undo'])
                self.assertEqual(len(pair['solver_runs']), 1)
                self.assertFalse(any(m['id']=='old' for m in pair['matches']))
            self.assertEqual(window.session.data['batch_run']['completed'], [1,2])
            self.assertEqual(json.loads(backup.read_text()), original)
            # Cancel after the first saved result, before another target starts.
            original_computed = window.computed
            def stop_after_first(*args):
                original_computed(*args)
                window.cancel_compute()
            with patch.object(window, 'computed', side_effect=stop_after_first):
                window.start_batch()
                wait(window)
            self.assertEqual(window.session.data['batch_run']['status'], 'cancelled')
            self.assertTrue(window.session.pair(1)['matches'])
            self.assertFalse(window.session.pair(2)['matches'])
            # A missing mask fails one target, but does not prevent later targets.
            def masks(frame):
                if frame == 1:
                    raise ValueError('Synthetic missing mask')
                return None
            with patch.object(window, 'pair_exclusions', side_effect=masks), patch('annotation_ui.QMessageBox.exec', return_value=0):
                window.start_batch()
                wait(window)
            self.assertIn('1', window.session.data['batch_run']['failures'])
            self.assertEqual(window.session.data['batch_run']['completed'], [2])
            self.assertTrue(window.session.pair(2)['matches'])
            window.close()

    def test_background_frame_isolation_edit_filters_and_reopen(self):
        from PySide6.QtWidgets import QApplication
        from PySide6.QtCore import QPointF
        from annotation_ui import Window
        dataset = Path(__file__).resolve().parents[1] / 'prepared_preview'
        if not dataset.exists():
            self.skipTest('Local preview not available')
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'session.json'
            window = Window(dataset, path)
            window.use_masks.setChecked(False)
            window.show()
            app.processEvents()
            window.compute(True)
            window.navigate(2)
            deadline = time.monotonic() + 30
            while window.worker is not None and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(.01)
            self.assertIsNone(window.worker)
            self.assertEqual(window.frame, 2)
            self.assertEqual(window.session.pair(2)['matches'], [])
            pair = window.session.pair(1)
            self.assertGreater(len(pair['matches']), 0)
            self.assertEqual(len(pair['solver_runs']), 1)
            window.navigate(1)
            identifier = pair['matches'][0]['id']
            window.select(identifier)
            app.processEvents()
            self.assertEqual(len(window.lines.segments()), 1)
            window.line_mode.setCurrentIndex(0)
            self.assertEqual(window.lines.segments(), [])
            window.line_mode.setCurrentIndex(2)
            self.assertGreater(len(window.lines.segments()), 1)
            coordinates = copy.deepcopy(pair['matches'][0]['anchor'])
            window.point_size.setValue(9)
            self.assertEqual(window.views['anchor'].items_by_id[identifier].rect().width(), 22)
            self.assertEqual(pair['matches'][0]['anchor'], coordinates)
            view = window.views['anchor']
            view.scale(1.5, 1.5)
            view.horizontalScrollBar().setValue(view.horizontalScrollBar().value() + 20)
            for key, endpoint, _, _, _ in window.lines.segments():
                expected = window.lines.mapFromGlobal(view.viewport().mapToGlobal(
                    view.mapFromScene(view.items_by_id[key].pos())))
                self.assertEqual(endpoint, expected)
            view.fit()
            window.line_mode.setCurrentIndex(1)
            window.review('accepted')
            count = len(pair['matches'])
            window.filter.setCurrentIndex(1)
            self.assertEqual(len(pair['matches']), count)
            self.assertEqual(window.lines.segments(), [])
            window.filter.setCurrentIndex(0)
            window.delete_selected()
            self.assertTrue(pair['matches'][0]['deleted'])
            window.undo(False)
            self.assertFalse(pair['matches'][0]['deleted'])
            window.add_endpoint('anchor', [100., 100.])
            window.add_endpoint('target', [102., 103.])
            self.assertEqual(len(pair['matches']), count + 1)
            window.views['anchor'].patch(QPointF(0, 0))
            window.grab().save('/tmp/tracking-editor-tested.png')
            window.close()
            app.processEvents()
            saved = Session(window.dataset, path)
            self.assertEqual(saved.pair(1)['matches'], pair['matches'])
            self.assertEqual(len(saved.pair(1)['original_predictions']), count)


if __name__ == '__main__':
    unittest.main()
