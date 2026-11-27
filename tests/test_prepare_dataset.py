"""Synthetic integration checks; the depth backend is a stub, not an IGEV test."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_dataset import DEFAULT_IGEV

SCRIPT = Path(__file__).resolve().parents[1] / 'prepare_dataset.py'


class PreparationTest(unittest.TestCase):
    def test_prepare_and_depth_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for side in ('left', 'right'):
                writer = cv2.VideoWriter(str(root / f'{side}.mp4'),
                                         cv2.VideoWriter_fourcc(*'mp4v'), 10, (96, 64))
                self.assertTrue(writer.isOpened())
                for i in range(3):
                    writer.write(np.full((64, 96, 3), i * 60, np.uint8))
                writer.release()
            calib = root / 'calib.txt'
            calib.write_text('100 100 48 32 0 0 0 0 0 0\n' * 2 + '0 0 0 -4 0 0\n')
            output = root / 'prepared'
            command = [sys.executable, str(SCRIPT), 'prepare', '--left', str(root / 'left.mp4'),
                       '--right', str(root / 'right.mp4'), '--calib', str(calib),
                       '--output', str(output), '--calibration-size', '96', '64', '--units', 'mm']
            subprocess.run(command, check=True, capture_output=True)
            state = json.loads((output / 'sequence.json').read_text())
            self.assertEqual(state['status'], 'complete')
            self.assertEqual(state['completed_frames'], 3)
            records = [json.loads(row) for row in (output / 'frames.jsonl').read_text().splitlines()]
            self.assertEqual([r['frame_id'] for r in records], [0, 1, 2])
            self.assertAlmostEqual(records[2]['left_timestamp_seconds'], .2)
            self.assertEqual(len(list(output.glob('original/*/*.png'))), 6)
            self.assertEqual(len(list(output.glob('rectified/*/*.png'))), 6)
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            fake = root / 'backend'
            fake.mkdir()
            (fake / 'disparity_to_pointcloud.py').write_text(
                (DEFAULT_IGEV / 'disparity_to_pointcloud.py').read_text())
            (fake / 'demo_imgs.py').write_text('''import sys
from pathlib import Path
import cv2
import numpy as np
out = Path(sys.argv[sys.argv.index('--output_directory') + 1])
np.save(out / 'left.npy', np.full((64,96), 10, np.float32))
cv2.imwrite(str(out / 'left.png'), np.zeros((64,96,3), np.uint8))
''')
            checkpoint = root / 'fake.pth'
            checkpoint.write_bytes(b'synthetic checkpoint')
            depth = [sys.executable, str(SCRIPT), 'depth', '--dataset', str(output),
                     '--frames', '0', '--checkpoint', str(checkpoint), '--igev-root', str(fake)]
            subprocess.run(depth, check=True, capture_output=True)
            z = np.load(output / 'depth/000000/depth.npy')
            mask = cv2.imread(str(output / 'depth/000000/valid_mask.png'), 0) > 0
            self.assertTrue(mask.any())
            np.testing.assert_allclose(z[mask], 40)  # fx * baseline / disparity
            self.assertTrue(np.isnan(z[~mask]).all())
            cache = output / 'depth/000000'
            for name in ('rectified_left.ply', 'original_left.ply'):
                with (cache / name).open('rb') as stream:
                    header = b''
                    while not header.endswith(b'end_header\n'):
                        line = stream.readline()
                        self.assertTrue(line)
                        header += line
                    self.assertIn(f'element vertex {mask.sum()}'.encode(), header)
                    vertices = np.frombuffer(stream.read(), dtype=[
                        ('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('rgb', 'u1', (3,))])
                np.testing.assert_allclose(vertices['z'], 40)
                self.assertEqual(len(vertices), int(mask.sum()))
            # Emulate an older depth-only cache and check CPU-only backfill.
            saved = json.loads((cache / 'inference.json').read_text())
            for name in ('rectified_left.ply', 'original_left.ply'):
                (cache / name).unlink()
                saved['outputs'].pop(name)
            saved.pop('pointclouds')
            (cache / 'inference.json').write_text(json.dumps(saved))
            reuse = subprocess.run(depth, check=True, capture_output=True, text=True)
            self.assertIn('Reusing verified', reuse.stdout)
            self.assertTrue((cache / 'rectified_left.ply').is_file())
            self.assertTrue((cache / 'original_left.ply').is_file())
            (output / 'depth/000000/depth.npy').write_bytes(b'corrupted')
            self.assertNotEqual(subprocess.run(depth, capture_output=True).returncode, 0)


if __name__ == '__main__':
    unittest.main()
