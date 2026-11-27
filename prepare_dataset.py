#!/usr/bin/env python3
"""Prepare synchronized stereo videos; cache IGEV++ depth for selected frames."""
import argparse
import glob
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

DEFAULT_IGEV = Path('/media/rasoul/830873c3-8201-4a0c-8abe-39d71bdf67d7/download/data-kidney-registration/IGEV-plusplus-main')


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def helper(root, name):
    path = root / (name + '.py')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def probe(path):
    command = ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
               '-show_streams', '-show_frames', '-show_entries',
               'stream=width,height,avg_frame_rate:frame=best_effort_timestamp_time',
               '-of', 'json', str(path)]
    data = json.loads(subprocess.check_output(command))
    stream = data['streams'][0]
    timestamps = [float(frame['best_effort_timestamp_time']) for frame in data['frames']]
    if not timestamps or not np.isfinite(timestamps).all():
        raise ValueError('Missing or invalid video timestamps')
    return stream, timestamps


def save_image(path, image):
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise IOError(f'Could not write {path}')


def prepare(args):
    left, right, calib = [p.resolve() for p in (args.left, args.right, args.calib)]
    metadata_l, times_l = probe(left)
    metadata_r, times_r = probe(right)
    size = (metadata_l['width'], metadata_l['height'])
    if size != (metadata_r['width'], metadata_r['height']):
        raise ValueError('Left/right image sizes differ')
    if len(times_l) != len(times_r):
        raise ValueError('Left/right decoded frame counts differ')
    if size != tuple(args.calibration_size):
        raise ValueError('Video size differs from the declared calibration image size')
    # Synchronization is supplied by the user. Preserve both original PTS values.
    rectifier = helper(args.igev_root, 'rectify_stereo')
    K1, D1, K2, D2, R, T = rectifier.load_calibration(calib)
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=args.alpha, newImageSize=size)
    if abs(P2[1, 3]) > abs(P2[0, 3]) or P2[0, 3] >= 0:
        raise ValueError('IGEV++ requires horizontal stereo with positive left-minus-right disparity')
    maps_l = cv2.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_32FC1)
    maps_r = cv2.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_32FC1)
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output is nonempty; choose a new output folder (existing data is never overwritten)')
    output.mkdir(parents=True, exist_ok=True)
    for folder in ['calibration', 'original/left', 'original/right',
                   'rectified/left', 'rectified/right', 'depth']:
        (output / folder).mkdir(parents=True, exist_ok=True)
    shutil.copy2(calib, output / 'calibration/original_calib.txt')
    geometry = output / 'calibration/rectification.npz'
    np.savez(geometry, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T,
             R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, roi1=roi1, roi2=roi2,
             image_size=size)
    write_json(output / 'calibration/rectified_intrinsics.json', {
        'image_size_wh': size, 'left_K': P1[:, :3].tolist(),
        'right_K': P2[:, :3].tolist(), 'distortion': [0, 0, 0, 0, 0],
        'depth_units': args.units, 'alpha': args.alpha,
        'coordinate_frame': 'rectified_left', 'depth_definition': 'camera Z',
        'pixel_coordinates': 'x right, y down, integer coordinates at pixel centers',
        'left_valid_roi_xywh': list(map(int, roi1)),
        'right_valid_roi_xywh': list(map(int, roi2))})
    count = min(len(times_l), args.limit) if args.limit else len(times_l)
    state = {'schema_version': 1, 'status': 'running', 'frame_count': count,
             'source_frame_count': len(times_l), 'completed_frames': 0,
             'left_video': str(left), 'right_video': str(right),
             'left_video_sha256': sha256(left), 'right_video_sha256': sha256(right),
             'calibration_sha256': sha256(calib), 'geometry_sha256': sha256(geometry),
             'image_size_wh': size, 'depth_units': args.units, 'alpha': args.alpha,
             'synchronization': 'user-confirmed; paired by decode index',
             'frames_manifest': 'frames.jsonl', 'opencv_version': cv2.__version__,
             'rectifier_sha256': sha256(args.igev_root / 'rectify_stereo.py')}
    write_json(output / 'sequence.json', state)
    captures = [cv2.VideoCapture(str(p)) for p in (left, right)]
    try:
        for capture in captures:
            if not capture.isOpened():
                raise IOError('Could not open input video')
            capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        with (output / 'frames.jsonl').open('w') as manifest:
            for index in range(count):
                decoded = [capture.read() for capture in captures]
                if not all(ok for ok, _ in decoded):
                    raise IOError(f'Decoding failed at frame {index}')
                images = [image for _, image in decoded]
                if any(image.shape[:2] != (size[1], size[0]) for image in images):
                    raise ValueError('Unexpected decoded image size')
                rectified = [cv2.remap(image, *maps, cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT)
                             for image, maps in zip(images, (maps_l, maps_r))]
                name = f'{index:06d}.png'
                for side, original, rect in zip(('left', 'right'), images, rectified):
                    save_image(output / 'original' / side / name, original)
                    save_image(output / 'rectified' / side / name, rect)
                manifest.write(json.dumps({'frame_id': index, 'filename': name,
                                           'left_timestamp_seconds': times_l[index],
                                           'right_timestamp_seconds': times_r[index]}) + '\n')
                if index == 0:
                    preview = np.hstack(rectified)
                    for y in range(0, size[1], 40):
                        cv2.line(preview, (0, y), (2 * size[0] - 1, y), (0, 255, 0), 1)
                    save_image(output / 'calibration/alignment.png', preview)
                state['completed_frames'] = index + 1
                if (index + 1) % 60 == 0:
                    manifest.flush()
                    write_json(output / 'sequence.json', state)
                    print(f'Prepared {index + 1}/{count} stereo pairs', flush=True)
        state['status'] = 'complete'
    except BaseException as error:
        state.update(status='failed', error=str(error))
        raise
    finally:
        for capture in captures:
            capture.release()
        write_json(output / 'sequence.json', state)
    print(f'Prepared {count} pairs in {output}')


def export_pointclouds(folder, left, geometry, converter, saved):
    """Add colored clouds to new or legacy caches without running inference."""
    names = ('rectified_left.ply', 'original_left.ply')
    if all(name in saved['outputs'] for name in names):
        return
    config = saved['config']
    disparity = np.load(folder / 'disparity.npy', allow_pickle=False)
    with np.load(geometry, allow_pickle=False) as calibration:
        rectified, original, valid = converter.reconstruct(
            disparity, calibration, config['min_disparity'], config['max_depth'])
    image = cv2.imread(str(left), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != disparity.shape:
        raise ValueError('Point-cloud colors require the matching rectified left image')
    colors = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)[valid]
    with tempfile.TemporaryDirectory(prefix='.clouds-', dir=folder) as tmp:
        for name, points in zip(names, (rectified, original)):
            path = Path(tmp) / name
            converter.write_ply(path, points, colors)
            path.replace(folder / name)
            saved['outputs'][name] = sha256(folder / name)
    saved['pointclouds'] = {
        'rectified_left.ply': 'rectified-left camera coordinates',
        'original_left.ply': 'original-left camera coordinates',
        'units': config['depth_units'], 'vertex_count': int(valid.sum()),
        'colors': 'RGB from rectified left image'}
    write_json(folder / 'inference.json', saved)


def depth(args):
    dataset = args.dataset.resolve()
    manifest = dataset / 'sequence.json'
    if not manifest.is_file():
        raise SystemExit(
            f'Prepared dataset not found: {manifest}\n'
            'Run the prepare command first, or select an existing dataset with '
            '--dataset (for example: --dataset prepared_preview).')
    sequence = json.loads(manifest.read_text())
    if sequence['status'] != 'complete':
        raise ValueError('Dataset preparation is not complete')
    geometry = dataset / 'calibration/rectification.npz'
    if sha256(geometry) != sequence['geometry_sha256']:
        raise ValueError('Saved rectification geometry changed')
    converter = helper(args.igev_root, 'disparity_to_pointcloud')
    for index in args.frames:
        if index < 0 or index >= sequence['frame_count']:
            raise ValueError(f'Frame {index} is outside the prepared sequence')
        name = f'{index:06d}'
        left = dataset / 'rectified/left' / (name + '.png')
        right = dataset / 'rectified/right' / (name + '.png')
        config = {'frame_id': index, 'left_sha256': sha256(left),
                  'right_sha256': sha256(right), 'geometry_sha256': sha256(geometry),
                  'checkpoint': str(args.checkpoint.resolve()),
                  'checkpoint_sha256': sha256(args.checkpoint),
                  'valid_iters': args.valid_iters, 'precision_dtype': args.precision_dtype,
                  'min_disparity': args.min_disparity, 'max_depth': args.max_depth,
                  'depth_units': sequence['depth_units'], 'depth_definition': 'rectified-left camera Z',
                  'python': str(Path(sys.executable).resolve()),
                  'source_hashes': {str(p.relative_to(args.igev_root)): sha256(p)
                                   for p in sorted(args.igev_root.rglob('*.py'))
                                   if p.name in ('demo_imgs.py', 'disparity_to_pointcloud.py')
                                   or 'core' in p.relative_to(args.igev_root).parts}}
        destination = dataset / 'depth' / name
        if destination.exists():
            saved = json.loads((destination / 'inference.json').read_text())
            if saved['config'] != config or not all(
                    (destination / f).is_file() and sha256(destination / f) == h
                    for f, h in saved['outputs'].items()):
                raise ValueError(f'Existing depth cache is incompatible or damaged: {destination}')
            print(f'Reusing verified depth cache: {name}', flush=True)
            export_pointclouds(destination, left, geometry, converter, saved)
            continue
        # Temporary output makes failed inference safe to retry, without a partial cache.
        with tempfile.TemporaryDirectory(prefix=f'.{name}-', dir=dataset / 'depth') as tmp:
            temporary = Path(tmp)
            subprocess.run([sys.executable, str(args.igev_root / 'demo_imgs.py'),
                            '--restore_ckpt', str(args.checkpoint.resolve()),
                            '--left_imgs', glob.escape(str(left)), '--right_imgs', glob.escape(str(right)),
                            '--save_numpy', '--output_directory', str(temporary),
                            '--valid_iters', str(args.valid_iters),
                            '--precision_dtype', args.precision_dtype], cwd=args.igev_root, check=True)
            # Upstream demo names output after the input's parent directory (left).
            disparity = np.load(temporary / 'left.npy', allow_pickle=False)
            with np.load(geometry, allow_pickle=False) as calibration:
                points, _, valid = converter.reconstruct(disparity, calibration,
                                                         args.min_disparity, args.max_depth)
            if not valid.any():
                raise ValueError('Inference produced no valid depth pixels')
            z = np.full(disparity.shape, np.nan, dtype=np.float32)
            z[valid] = points[:, 2]
            np.save(temporary / 'disparity.npy', disparity.astype(np.float32))
            np.save(temporary / 'depth.npy', z)
            save_image(temporary / 'valid_mask.png', valid.astype(np.uint8) * 255)
            (temporary / 'left.npy').unlink()
            (temporary / 'left.png').rename(temporary / 'disparity_preview.png')
            products = ['disparity.npy', 'depth.npy', 'valid_mask.png', 'disparity_preview.png']
            saved = {
                'config': config, 'valid_pixels': int(valid.sum()),
                'outputs': {f: sha256(temporary / f) for f in products}}
            export_pointclouds(temporary, left, geometry, converter, saved)
            temporary.rename(destination)
        print(f'Saved depth for frame {name}: {destination}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare', help='Extract and rectify all synchronized stereo pairs')
    prep.add_argument('--left', type=Path, default=Path('left.mp4'))
    prep.add_argument('--right', type=Path, default=Path('right.mp4'))
    prep.add_argument('--calib', type=Path, default=Path('calib.txt'))
    prep.add_argument('--output', type=Path, default=Path('prepared_sequence'))
    prep.add_argument('--calibration-size', nargs=2, type=int, required=True, metavar=('WIDTH', 'HEIGHT'),
                      help='Image size for which the supplied intrinsics were calibrated')
    prep.add_argument('--units', choices=['unspecified', 'mm', 'cm', 'm'], default='unspecified',
                      help='Calibration translation units; metadata only, no conversion')
    prep.add_argument('--alpha', type=float, default=0.0)
    prep.add_argument('--limit', type=int, help='Prepare only the first N pairs for a smoke check')
    dep = sub.add_parser('depth', help='Infer and cache depth for selected zero-based frame IDs')
    dep.add_argument('--dataset', type=Path, default=Path('prepared_sequence'))
    dep.add_argument('--frames', nargs='+', type=int, required=True)
    dep.add_argument('--checkpoint', type=Path, required=True)
    dep.add_argument('--valid-iters', type=int, default=16)
    dep.add_argument('--precision-dtype', choices=['float32', 'float16', 'bfloat16'], default='float32')
    dep.add_argument('--min-disparity', type=float, default=0.0)
    dep.add_argument('--max-depth', type=float)
    for command in (prep, dep):
        command.add_argument('--igev-root', type=Path, default=DEFAULT_IGEV)
    args = parser.parse_args()
    args.igev_root = args.igev_root.resolve()
    if args.command == 'prepare':
        if not 0 <= args.alpha <= 1 or (args.limit is not None and args.limit < 1):
            parser.error('alpha must be in [0,1] and limit must be positive')
        prepare(args)
    else:
        if args.valid_iters < 1 or not np.isfinite(args.min_disparity) or args.min_disparity < 0:
            parser.error('valid-iters must be positive and min-disparity finite and nonnegative')
        if args.max_depth is not None and (not np.isfinite(args.max_depth) or args.max_depth <= 0):
            parser.error('max-depth must be finite and positive')
        depth(args)


if __name__ == '__main__':
    main()
